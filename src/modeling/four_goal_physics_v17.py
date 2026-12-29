"""Physical checks and context correction calibrated on V13 development stations."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

import four_goal_fusion_v15 as fusion
import evaluate_weather_physics_v13 as weather
import evaluate_context_physics_v13 as context

ev=fusion.ev
ROOT=ev.ROOT
CFG=ROOT/'configs/modeling/four_goal_physics_v17.json'
OUT=ROOT/'data/interim/modeling/reports/four_goal_physics_v17'


def bindings():
    return {'script':ev.sha(Path(__file__)),'config':ev.sha(CFG),
            'point_weights':ev.sha(fusion.OUT/'frozen_weights.json'),
            'point_folds':ev.sha(fusion.OUT/'scores.json'),
            'weather':ev.sha(weather.OUT/'weather_inventory.json'),
            'context':ev.sha(context.OUT/'context_inventory.json'),
            'saturation_code':ev.sha(Path(weather.__file__))}


def prepare():
    ev.save(OUT/'plan.json',{'bindings':bindings(),'scope':'Oxygen-only context correction. '
        'Outer station holdout, with V15 weights fitted on the same training stations. '
        'Weather and discharge/stage evaluated on separate common-support cohorts.'})
    print('V17 plan frozen')


def records():
    cfg=ev.read(CFG); cohort=ROOT/ev.read(ev.forecast.CFG)['cohort']
    win={w['id']:w for w in ev.read(ev.OUT/'plan.json')['windows']}
    wp={w['id']:w for w in ev.read(weather.OUT/'weather_plan.json')['windows']}
    wi={r['window']:r for r in ev.read(weather.OUT/'weather_inventory.json')['records']}
    ci={(r['window'],r['code']):r for r in ev.read(context.OUT/'context_inventory.json')['records']}
    _,centers,scales=ev.forecast.v7.environment()
    groups=[];support=[]
    for wid,w in win.items():
        path=cohort/'windows'/(wid+'.npz');assert ev.sha(path)==w['sha256']
        with np.load(path,allow_pickle=False) as f:physical=f['values']
        weather_values=None
        if wi[wid]['status']=='available':
            assert ev.sha(weather.RAW/(wid+'.json'))==wi[wid]['sha256']
            pressure,air,rain=weather.weather(wid,datetime.fromisoformat(wp[wid]['start']))
            sat=weather.saturation(physical[:,0],pressure,physical[:,1])
            weather_values=(pressure,air,rain,sat)
        qh=[]
        for code in ('00060','00065'):
            item=ci[(wid,code)]
            if item['status']!='available':qh.append(None);continue
            path=ev.OUT/'context'/f'{wid}_{code}.npz';assert ev.sha(path)==item['sha256']
            with np.load(path,allow_pickle=False) as f:qh.append(f['values'])
        for frac in ev.read(ev.forecast.CFG)['fractions']:
            n=round(len(physical)*frac);left=(len(physical)-n)//2;ti=np.arange(left,left+n)
            outside=np.ones(len(physical),bool);outside[ti]=False
            q=context.standardized(qh[0],outside,True,cfg['feature_clip']) if qh[0] is not None else None
            h=context.standardized(qh[1],outside,False,cfg['feature_clip']) if qh[1] is not None else None
            name=f'forecasts/{wid}_{frac:.1f}_single_2.npz'
            assert ev.sha(ev.OUT/name)==ev.read(ev.OUT/'forecast_hashes.json')['files'][name]
            with np.load(ev.OUT/name,allow_pickle=False) as f:x,a,y=(f[k] for k in ('experts','anchor','target'))
            x=x[:,:,0];a=a[:,0];y=y[:,0]
            z=(physical-centers)/scales
            daily=ev.daily(z,2,ti);daily=np.where(np.isfinite(daily),daily,a)
            design=np.column_stack([a,daily,*x])
            for scope in ('weather','hydrology'):
                if scope=='weather' and weather_values is None:continue
                if scope=='hydrology' and (q is None or h is None):continue
                clip=lambda v:np.clip(v,-cfg['feature_clip'],cfg['feature_clip'])
                if scope=='weather':
                    p,air,rain,sat=weather_values
                    raw=np.column_stack([np.log1p(np.maximum(rain[ti],0)),clip((p[ti]-1013.25)/20),
                        clip((air[ti]-physical[ti,0])/10)])
                    satgap=sat[ti]
                else:
                    raw=np.column_stack([q[ti],h[ti]]);satgap=None
                valid=np.isfinite(y)&np.all(np.isfinite(raw),axis=1)
                if satgap is not None:valid &= np.isfinite(satgap)
                coverage=float(valid.mean())
                support.append({'window':wid,'fraction':frac,'scope':scope,'coverage':coverage})
                if coverage<cfg['minimum_context_coverage']:continue
                groups.append({'station':w['station'],'window':wid,'fraction':frac,'scope':scope,
                    'design':design[valid],'y':y[valid],'anchor':a[valid],'daily':daily[valid],
                    'context':raw[valid],'sat':satgap[valid] if satgap is not None else None})
    return groups,support


def features(g,base,with_context):
    common=np.column_stack([np.ones(len(base)),base-g['anchor'],g['daily']-g['anchor']])
    if not with_context:return common
    extra=g['context']
    if g['scope']=='weather':
        _,centers,scales=ev.forecast.v7.environment()
        deficit=np.clip((g['sat']-(base*scales[2]+centers[2]))/scales[2],-3,3)
        extra=np.column_stack([extra,deficit])
    return np.column_stack([common,extra])


def fit_context(groups,base_weight,with_context):
    cfg=ev.read(CFG);counts=Counter(g['station'] for g in groups);n=len(counts)
    xx=None;xy=None
    for g in groups:
        base=g['design']@base_weight; x=features(g,base,with_context);y=g['y']-base
        mass=1/(n*counts[g['station']]*len(y))
        if xx is None:xx=np.zeros((x.shape[1],x.shape[1]));xy=np.zeros(x.shape[1])
        xx+=mass*x.T@x;xy+=mass*x.T@y
    return np.linalg.solve(xx+cfg['ridge_penalty']*np.eye(len(xy)),xy)


def run():
    assert ev.read(OUT/'plan.json')['bindings']==bindings()
    groups,support=records()
    folds={(r['heldout'],r['channel'],r['scenario']):np.array(r['weights']['fit_full'])
        for r in ev.read(fusion.OUT/'scores.json')['folds']}
    stations=sorted({g['station'] for g in groups});_,centers,scales=ev.forecast.v7.environment()
    floor=-centers[2]/scales[2];rows=[];calibrations=[]
    for scope in ('weather','hydrology'):
        gs=[g for g in groups if g['scope']==scope]
        ss=sorted({g['station'] for g in gs})
        if len(ss)<3:continue
        for held in [*ss,None]:
            # For the final fit use the full development fusion, for outer folds use
            # the fusion trained with the outer held-out station excluded.
            w=folds[(held,2,'single')]
            train=[g for g in gs if g['station']!=held]
            coefs={m:fit_context(train,w,use) for m,use in [('no_context',False),('with_context',True)]}
            calibrations.append({'scope':scope,'heldout':held,'training_stations':sorted({g['station'] for g in train}),
                'base_weights':w.tolist(),'coefficients':{k:v.tolist() for k,v in coefs.items()}})
            if held is None:continue
            for g in (g for g in gs if g['station']==held):
                base=g['design']@w
                preds={'interpolation':g['anchor'],'point_fusion':base}
                for m,use in [('no_context',False),('with_context',True)]:
                    preds[m]=base+features(g,base,use)@coefs[m]
                for method,raw in preds.items():
                    pred=np.maximum(raw,floor)
                    rows.append({'station':held,'window':g['window'],'fraction':g['fraction'],
                        'scope':scope,'method':method,'nmae':float(np.abs(pred-g['y']).mean()),
                        'raw_negative_fraction':float(np.mean(raw<floor))})
    ev.save(OUT/'scores.json',{'plan_sha256':ev.sha(OUT/'plan.json'),'support':support,'rows':rows,
        'calibrations':calibrations,'summary':ev.summarize(rows,('scope','method'),('nmae','raw_negative_fraction')),
        'scope':'Exploratory outer station holdouts. Weather is reanalysis and saturation is approximate.'})
    ev.save(OUT/'frozen_context.json',{'plan_sha256':ev.sha(OUT/'plan.json'),
        'calibrations':[r for r in calibrations if r['heldout'] is None],
        'scope':'Secondary exploratory corrections. Point fusion remains the primary model.'})
    print('V17 complete',len(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run'])
    {'prepare':prepare,'run':run}[p.parse_args().stage]()
