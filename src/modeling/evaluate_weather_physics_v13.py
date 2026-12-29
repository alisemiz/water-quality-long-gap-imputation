"""Retrospective weather and saturation-feature ablation on matched oxygen gaps."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import evaluate_four_goals_v13 as ev

ROOT,OUT,SRC=ev.ROOT,ev.OUT,ev.SRC
CFG=ROOT/'configs/modeling/weather_physics_evidence_v13.json'
RAW=ROOT/'data/raw/weather_research_v13'
read,sha,save=ev.read,ev.sha,ev.save


def bindings():
    return {'script':sha(Path(__file__)),'config':sha(CFG),'weather_plan':sha(OUT/'weather_plan.json'),
            'weather_inventory':sha(OUT/'weather_inventory.json'),'source_forecasts':sha(SRC/'forecast_hashes.json'),
            'bundle':sha(ev.forecast.v7.v5.v4.v3.BUNDLE/'bundle_manifest.json')}


def prepare():
    save(OUT/'weather_analysis_plan.json',{'bindings':bindings(),
        'scope':'Retrospective station holdout; common valid weather and water-chemistry support. No independent final.'})
    print('Weather physics plan frozen',flush=True)


def saturation(t, pressure_hpa, conductance):
    """Benson–Krause, USGS OWQ 2011.03 eq. 4 and 7–11; mg/L."""
    t=np.asarray(t);p=np.asarray(pressure_hpa)/1013.25;sc=np.asarray(conductance)
    sal=5.572e-4*sc+2.02e-9*sc**2
    valid=np.isfinite(t)&np.isfinite(p)&np.isfinite(sc)&(t>=0)&(t<=40)&(p>=.5)&(p<=1.1)&(sc>=0)&(sal<=40)
    tk=np.where(valid,t+273.15,273.15)
    base=np.exp(-139.34411+1.575701e5/tk-6.642308e7/tk**2+1.243800e10/tk**3-8.621949e11/tk**4)
    fs=np.exp(-sal*(.017674-10.754/tk+2140.7/tk**2))
    theta=.000975-1.426e-5*t+6.436e-8*t**2
    u=np.exp(11.8571-3840.70/tk-216961/tk**2)
    fp=((p-u)*(1-theta*p))/((1-u)*(1-theta))
    return np.where(valid,base*fs*fp,np.nan)


def weather(wid,start):
    obj=read(RAW/(wid+'.json'));hour=obj['hourly']
    times=np.array([datetime.fromisoformat(t).replace(tzinfo=timezone.utc).timestamp() for t in hour['time']])
    grid=start.timestamp()+np.arange(2880)*900
    def linear(name):
        v=np.array([np.nan if x is None else x for x in hour[name]],dtype=float)
        valid=np.isfinite(v);out=np.full(len(grid),np.nan)
        if valid.sum()<2:return out
        inside=(grid>=times[valid][0])&(grid<=times[valid][-1])
        out[inside]=np.interp(grid[inside],times[valid],v[valid])
        # Never bridge missing hourly records.
        idx=np.searchsorted(times,grid,side='right'); prev=np.clip(idx-1,0,len(times)-1); nxt=np.clip(idx,0,len(times)-1)
        out[~valid[prev]|~valid[nxt]]=np.nan
        return out
    precip=np.array([np.nan if x is None else x for x in hour['precipitation']],dtype=float)
    idx=np.searchsorted(times,grid,side='right'); valid=idx<len(times)
    rain=np.full(len(grid),np.nan);rain[valid]=precip[idx[valid]]
    return linear('surface_pressure'),linear('temperature_2m'),rain


def run():
    assert read(OUT/'weather_analysis_plan.json')['bindings']==bindings()
    cfg=read(CFG); acfg=read(ev.forecast.CFG); plan=read(OUT/'weather_plan.json')
    inv={r['window']:r for r in read(OUT/'weather_inventory.json')['records']}
    windows={w['id']:w for w in plan['windows']}; cohort=ROOT/read(ev.forecast.CFG)['cohort']
    _,centers,scales=ev.forecast.v7.environment(); floor=-centers[2]/scales[2]
    hashes=read(SRC/'forecast_hashes.json')['files']; groups=[]; support=[]
    for w in read(OUT/'plan.json')['windows']:
        wid=w['id']; item=inv[wid]
        if item['status']!='available':support.append({'window':wid,'status':'weather_unavailable'});continue
        assert sha(RAW/(wid+'.json'))==item['sha256']
        assert sha(RAW/(wid+'.receipt.json'))==item['receipt_sha256']
        start=datetime.fromisoformat(windows[wid]['start']); pressure,air,rain=weather(wid,start)
        path=cohort/'windows'/(wid+'.npz');assert sha(path)==w['sha256']
        with np.load(path,allow_pickle=False) as f: physical=f['values']
        sat=saturation(physical[:,0],pressure,physical[:,1]); z=(physical-centers)/scales
        for frac in acfg['fractions']:
            name=f'forecasts/{wid}_{frac:.1f}_target_only.npz';assert sha(SRC/name)==hashes[name]
            with np.load(SRC/name,allow_pickle=False) as f:x,a,y,ti=(f[k] for k in ('experts','anchor','target','time'))
            eq=x.mean(axis=0); valid=(np.isfinite(sat[ti])&np.isfinite(air[ti])&np.isfinite(rain[ti])&
                (rain[ti]>=0)&np.isfinite(y));coverage=float(valid.mean())
            support.append({'window':wid,'fraction':frac,'coverage':coverage,
                            'status':'included' if coverage>=cfg['minimum_coverage'] else 'insufficient_support'})
            if coverage<cfg['minimum_coverage']:continue
            ix=ti[valid]; delta=(eq-a)[valid]; p=pressure[ix]; rainv=rain[ix]
            clip=lambda v:np.clip(v,-cfg['feature_clip'],cfg['feature_clip'])
            wet=np.log1p(rainv); press=clip((p-1013.25)/20); thermal=clip((air[ix]-physical[ix,0])/10)
            deficit=clip((sat[ix]-(eq[valid]*scales[2]+centers[2]))/scales[2])
            base=np.stack([np.ones_like(delta),delta],axis=1)
            weather_x=np.column_stack([base,wet,press,thermal])
            phys_x=np.column_stack([weather_x,deficit])
            groups.append({'station':w['station'],'window':wid,'fraction':frac,'features':{
                'no_context':base,'weather':weather_x,'weather_physics':phys_x},'equal':eq[valid],
                'anchor':a[valid],'target':y[valid],'sat':sat[ix],'rain':rainv})
    stations=sorted({g['station'] for g in groups}); rows=[]; folds=[]
    if len(stations)>=3:
        for held in stations:
            train=[s for s in stations if s!=held]; tr=[g for g in groups if g['station'] in train]
            count=Counter(g['station'] for g in tr); models={}
            for method in ('no_context','weather','weather_physics'):
                xx=np.concatenate([g['features'][method] for g in tr]); yy=np.concatenate([g['target']-g['equal'] for g in tr])
                ww=np.concatenate([np.full(len(g['target']),1/(len(train)*count[g['station']]*len(g['target']))) for g in tr])
                models[method]=np.linalg.solve(xx.T@(ww[:,None]*xx)+cfg['ridge_penalty']*np.eye(xx.shape[1]),xx.T@(ww*yy))
            folds.append({'heldout':held,'training_stations':train,'coefficients':{k:v.tolist() for k,v in models.items()}})
            for g in (g for g in groups if g['station']==held):
                predictions={'interpolation':g['anchor'],'equal_four':g['equal'],
                    **{k:g['equal']+g['features'][k]@v for k,v in models.items()}}
                for method,raw in predictions.items():
                    p=np.maximum(raw,floor); y=g['target']; sat=g['sat']; predmg=p*scales[2]+centers[2]
                    true_mg=y*scales[2]+centers[2]; wet=g['rain']>0.1
                    rows.append({'station':held,'window':g['window'],'fraction':g['fraction'],'method':method,
                        'n':len(y),'nmae':float(np.abs(p-y).mean()),'peak_error':float(abs(p.max()-y.max())),
                        'dip_error':float(abs(p.min()-y.min())),'variance_error':float(abs(p.var()-y.var())),
                        'saturation_ratio_error':float(np.mean(np.abs(predmg/sat-true_mg/sat))),
                        'raw_negative_count':int(np.sum(raw<floor)),'projected_negative_count':int(np.sum(p<floor)),
                        'wet_n':int(wet.sum()),'dry_n':int((~wet).sum()),
                        'wet_nmae':float(np.abs(p[wet]-y[wet]).mean()) if wet.any() else None,
                        'dry_nmae':float(np.abs(p[~wet]-y[~wet]).mean()) if (~wet).any() else None,
                        'observed_supersaturation_fraction':float(np.mean(true_mg>sat)),
                        'predicted_supersaturation_fraction':float(np.mean(predmg>sat))})
    fields=('nmae','peak_error','dip_error','variance_error','saturation_ratio_error','wet_nmae','dry_nmae',
            'observed_supersaturation_fraction','predicted_supersaturation_fraction')
    summary=ev.summarize(rows,('method',),fields) if rows else []
    save(OUT/'weather_physics_scores.json',{'plan_sha256':sha(OUT/'weather_analysis_plan.json'),
        'support':support,'stations':stations,'folds':folds,'rows':rows,'summary':summary,
        'scope':'ERA5 grid pressure and conductance-derived salinity are proxies. Supersaturation is allowed. '
                'Historical availability, local pressure and ionic composition remain unverified.'})
    print('Weather physics stations',len(stations),'rows',len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run'])
    {'prepare':prepare,'run':run}[p.parse_args().stage]()
