"""Evaluate the frozen V18 forecasts and corrections without fitting on final targets."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')

import argparse
import hashlib
import itertools
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

import four_goal_final_v18 as final
import four_goal_context_final_v18 as ctx
import four_goal_physics_v17 as physics
import evaluate_weather_physics_v13 as weather
import evaluate_context_physics_v13 as context
import residual_ensemble_v16b as residual
from event_detection_v13 import intervals

ev=final.ev
OUT=final.OUT
REPORTS=final.ROOT/'data/interim/modeling/reports'
FIELDS=('nmae','mae_raw','bias_raw','peak_error','dip_error','peak_time_hours',
        'dip_time_hours','high_duration_hours','low_duration_hours','variance_error',
        'variance_ratio','high_event_f1','low_event_f1')


def event_f1(p,y,threshold,high):
    valid=np.isfinite(p)&np.isfinite(y)
    pm=valid & ((p>threshold) if high else (p<threshold))
    tm=valid & ((y>threshold) if high else (y<threshold))
    pp,tt=intervals(pm),intervals(tm)
    overlaps=[];i=j=0
    while i<len(pp) and j<len(tt):
        a,b=pp[i];c,d=tt[j];overlap=max(0,min(b,d)-max(a,c))
        if overlap:
            iou=overlap/(max(b,d)-min(a,c))
            if iou>=.1:overlaps.append((iou,i,j))
        if b<=d:i+=1
        else:j+=1
    up,ut=set(),set()
    for _,i,j in sorted(overlaps,reverse=True):
        if i not in up and j not in ut:up.add(i);ut.add(j)
    return 2*len(up)/(len(pp)+len(tt)) if pp or tt else None


def read_forecast(name,hashes):
    assert ev.sha(OUT/name)==hashes[name]
    with np.load(OUT/name,allow_pickle=False) as f:return {k:f[k] for k in f.files}


def load_weights():
    def weights(folder):return ev.read(REPORTS/folder/'frozen_weights.json')['weights']
    return (weights('four_goal_fusion_v15'),weights('statistical_hybrid_v15b'),
            weights('hybrid_ablation_v15c'),weights('four_goal_events_v16'))


def contrast(rows,plan):
    groups=defaultdict(dict)
    for r in rows:
        if r['method'] not in ('four_plus_var','interpolation','daily_median','seasonal_var',*final.fusion.EXPERTS):continue
        if r['scenario'] not in ('single','all_hidden'):continue
        key=(r['scenario'],r['channel'],r['station'],r['method'])
        groups[key].setdefault((r['window'],r['fraction']),r['nmae'])
    out=[];rng=np.random.default_rng(plan['bootstrap_seed'])
    for scenario,ch in itertools.product(('single','all_hidden'),ev.CODES):
        for baseline in ('interpolation','daily_median','seasonal_var',*final.fusion.EXPERTS):
            stations=sorted({s for sc,c,s,m in groups if sc==scenario and c==ch and m==baseline})
            ds=[];bs=[]
            for s in stations:
                a=groups[(scenario,ch,s,baseline)];b=groups[(scenario,ch,s,'four_plus_var')]
                keys=sorted(a.keys()&b.keys())
                if not keys:continue
                base=np.mean([a[k] for k in keys]);new=np.mean([b[k] for k in keys])
                bs.append(base);ds.append(base-new)
            if not ds:continue
            ds=np.array(ds);bs=np.array(bs)
            ix=rng.integers(0,len(ds),size=(plan['bootstrap_replicates'],len(ds)))
            out.append({'scenario':scenario,'channel':ch,'baseline':baseline,'stations':len(ds),
                'relative_gain':float(ds.mean()/bs.mean()) if bs.mean()>0 else None,
                'station_wins':int((ds>0).sum()),'station_deltas':dict(zip(stations,ds.tolist())),
                'paired_station_bootstrap_95':np.quantile(ds[ix].mean(axis=1),[.025,.975]).tolist()})
    return out


def sensor_ablation(rows,plan):
    lookup={(r['window'],r['fraction'],r['scenario'],r['channel'],r['method']):r for r in rows}
    out=[]
    for r in rows:
        if not r['scenario'].startswith('pair_') or r['method'] not in (
                'four_plus_var','statistical_only','interpolation','equal_four'):continue
        pair=[int(v) for v in r['scenario'].split('_')[1:]]
        ch=ev.CODES.index(r['channel'])
        if ch not in pair:continue
        single=lookup.get((r['window'],r['fraction'],'single',r['channel'],r['method']))
        if single is None:continue
        other=next(c for c in pair if c!=ch)
        out.append({'station':r['station'],'window':r['window'],'channel':r['channel'],
            'removed_channel':ev.CODES[other],'method':r['method'],'single_nmae':single['nmae'],
            'pair_nmae':r['nmae'],'removal_delta':r['nmae']-single['nmae']})
    return {'rows':out,'summary':ev.summarize(out,('channel','removed_channel','method'),
        ('single_nmae','pair_nmae','removal_delta'))}


def run():
    plan=ev.read(OUT/'plan.json');assert plan['bindings']==final.bindings()
    hashes=ev.read(OUT/'forecast_hashes.json');assert hashes['plan']==ev.sha(OUT/'plan.json')
    weights,hybrid,abl,event=load_weights()
    model,centers,scales=ev.forecast.v7.environment();floor=-centers/scales
    v1={g['parameter_code']:np.array([g['weights'][k] for k in ev.KINDS])
        for g in model['fusion_rules']['groups'] if g['window_family']=='long'}
    rows=[];relations=[];physical=[]
    for w in ev.read(final.COHORT/'cohort_freeze.json')['windows']:
        path=final.COHORT/'windows'/(w['id']+'.npz');assert ev.sha(path)==w['sha256']
        with np.load(path,allow_pickle=False) as f:z=(f['values']-centers)/scales
        for frac,label,hidden,ti,channels in final.cases(w,plan):
            name=f'forecasts/{w["id"]}_{frac:.1f}_{label}.npz'
            r=read_forecast(name,hashes['files'])
            assert np.array_equal(r['time'],ti) and list(r['channels'])==list(channels)
            assert np.allclose(r['target'],z[np.ix_(ti,channels)],equal_nan=True)
            scenario='single' if label.startswith('single_') else 'all_hidden' if label=='all_hidden' else label
            fit_scenario='all_hidden' if scenario=='all_hidden' else 'single'
            projected={}
            for j,ch in enumerate(channels):
                ch=int(ch);a=r['anchor'][:,j];y=r['target'][:,j];x=r['experts'][:,:,j]
                visible=~hidden[:,ch]&np.isfinite(z[:,ch])
                lo,hi=np.quantile(z[visible,ch],[.1,.9])
                daily=ev.daily(z,ch,ti);daily=np.where(np.isfinite(daily),daily,a)
                design6=np.column_stack([a,daily,*x]);design7=np.column_stack([a,daily,r['var'][:,j],*x])
                key=f'{ch}|{fit_scenario}'
                preds={'interpolation':a,'daily_median':daily,'seasonal_var':r['var'][:,j],
                    **dict(zip(final.fusion.EXPERTS,x)),'equal_four':x.mean(axis=0),
                    'v1_long_weights':v1[ev.CODES[ch]]@x,
                    'point_fusion':design6@weights[key]['fit_full'],
                    **{k:design7@np.array(v) for k,v in hybrid[key].items()},
                    **{k:design7@np.array(v) for k,v in abl[key].items()},
                    'event_fusion':design6@event[key]}
                for method,raw in preds.items():
                    p=ev.project(raw,ch,floor);projected[(method,ch)]=p
                    met=ev.metric(p,y,lo,hi,scales[ch])
                    if met is None:continue
                    common={'station':w['station'],'window':w['id'],'fraction':frac,'scenario':scenario,
                            'channel':ev.CODES[ch],'method':method}
                    for side,threshold in [('high',hi),('low',lo)]:
                        met[side+'_event_f1']=event_f1(p,y,threshold,side=='high') if method in (
                            'interpolation','seasonal_var','equal_four','four_plus_var','event_fusion') else None
                    rows.append({**common,**met})
                    if ch in (1,2,3,4):
                        def flag(v):
                            u=v*scales[ch]+centers[ch]
                            tol=1e-6*max(1,abs(centers[ch]),abs(scales[ch]))
                            return int(np.sum(((u < -tol)|((u>14+tol) if ch==3 else False)) & np.isfinite(v)))
                        physical.append({**common,'truth_flags':flag(y),'raw_flags':flag(raw),
                                         'projected_flags':flag(p),'n':int(np.isfinite(y).sum())})
            if label=='all_hidden':
                y=r['target'];n=len(ti)
                methods=('interpolation','daily_median','seasonal_var','equal_four','four_plus_var','event_fusion')
                for c,d in itertools.combinations(range(5),2):
                    for lag in (-4,-1,0,1,4):
                        ia=np.arange(max(0,-lag),min(n,n-lag));ib=ia+lag
                        valid=np.isfinite(y[ia,c])&np.isfinite(y[ib,d]);ia=ia[valid];ib=ib[valid]
                        truth=ev.corr(y[ia,c],y[ib,d],48)
                        estimates={m:ev.corr(projected[m,c][ia],projected[m,d][ib],48) for m in methods}
                        if truth is None or any(v is None for v in estimates.values()):continue
                        for m,v in estimates.items():
                            relations.append({'station':w['station'],'window':w['id'],'fraction':frac,
                                'method':m,'pair':ev.CODES[c]+'_'+ev.CODES[d],'lag':lag,
                                'correlation_error':abs(v-truth)})
    summary=ev.summarize(rows,('scenario','channel','method'),FIELDS)
    ev.save(OUT/'scores.json',{'plan':ev.sha(OUT/'plan.json'),'forecasts':ev.sha(OUT/'forecast_hashes.json'),
        'rows':rows,'summary':summary,'by_fraction':ev.summarize(rows,('scenario','channel','fraction','method'),FIELDS),
        'contrasts':contrast(rows,plan),'scope':'Frozen final evaluation; station-balanced summaries. '
        'Nested masks and windows are not independent replicates.'})
    ev.save(OUT/'diagnostics.json',{'physical':physical,'sensor_ablation':sensor_ablation(rows,plan),
        'relations':ev.summarize(relations,('method','pair','lag'),('correlation_error',)),
        'scope':'Physical projection is reported separately. Correlations use common nonconstant support.'})
    print('V18 scored',len(rows),'rows',flush=True)


def auxiliary():
    plan=ev.read(OUT/'plan.json');assert plan['bindings']==final.bindings()
    hashes=ev.read(OUT/'forecast_hashes.json')['files']
    _,hybrid,_,_=load_weights()
    _,centers,scales=ev.forecast.v7.environment();floor=-centers/scales
    context_plan=ev.read(ctx.OUT/'plan.json')
    inventory=ev.read(ctx.OUT/'inventory.json')
    assert inventory['plan']==ev.sha(ctx.OUT/'plan.json')
    cwin={w['id']:w for w in context_plan['windows']}
    cinv={r['window']:r for r in inventory['records']}
    calibrations={r['scope']:r for r in ev.read(REPORTS/'four_goal_physics_v17/frozen_context.json')['calibrations']}
    libdir=REPORTS/'residual_ensemble_v16b'
    lm=ev.read(libdir/'library_manifest.json');assert ev.sha(libdir/'residual_library.npz')==lm['sha256']
    with np.load(libdir/'residual_library.npz',allow_pickle=False) as f:library=f['paths']
    libstations=sorted({k[0] for k in lm['keys']})
    assert not set(libstations)&set(plan['stations'])
    weather.RAW=ctx.RAW/'weather'
    cfg=ev.read(physics.CFG);rows=[];support=[];prob=[];joint=[]
    for w in ev.read(final.COHORT/'cohort_freeze.json')['windows']:
        wid=w['id'];cw=cwin[wid];ci=cinv[wid]
        path=final.COHORT/'windows'/(wid+'.npz');assert ev.sha(path)==w['sha256']
        with np.load(path,allow_pickle=False) as f:physical=f['values']
        z=(physical-centers)/scales
        weather_values=None
        if ci['weather']['status']=='available':
            assert ev.sha(weather.RAW/(wid+'.json'))==ci['weather']['sha256']
            p,air,rain=weather.weather(wid,datetime.fromisoformat(cw['start']))
            sat=weather.saturation(physical[:,0],p,physical[:,1])
            weather_values=(p,air,rain,sat)
        qh=[]
        for code in ('00060','00065'):
            if ci[code]['status']!='available':qh.append(None);continue
            hp=ctx.OUT/'hydrology'/(wid+'_'+code+'.npz')
            assert ev.sha(hp)==ci[code]['sha256']
            with np.load(hp,allow_pickle=False) as f:qh.append(f['values'])
        for frac,label,hidden,ti,channels in final.cases(w,plan):
            if label=='single_2':
                name=f'forecasts/{wid}_{frac:.1f}_{label}.npz'
                r=read_forecast(name,hashes);a=r['anchor'][:,0];y=r['target'][:,0]
                daily=ev.daily(z,2,ti);daily=np.where(np.isfinite(daily),daily,a)
                design=np.column_stack([a,daily,r['var'][:,0],*r['experts'][:,:,0]])
                base=design@np.array(hybrid['2|single']['four_plus_var'])
                outside=~hidden[:,2]
                q=context.standardized(qh[0],outside,True,cfg['feature_clip']) if qh[0] is not None else None
                h=context.standardized(qh[1],outside,False,cfg['feature_clip']) if qh[1] is not None else None
                clip=lambda v:np.clip(v,-cfg['feature_clip'],cfg['feature_clip'])
                for scope in ('weather','hydrology'):
                    raw=None;satgap=None
                    if scope=='weather' and weather_values is not None:
                        p,air,rain,sat=weather_values
                        raw=np.column_stack([np.log1p(np.maximum(rain[ti],0)),clip((p[ti]-1013.25)/20),
                                             clip((air[ti]-physical[ti,0])/10)])
                        satgap=sat[ti]
                    elif scope=='hydrology' and q is not None and h is not None:
                        raw=np.column_stack([q[ti],h[ti]])
                    valid=np.isfinite(y)
                    if raw is None:
                        support.append({'window':wid,'fraction':frac,'scope':scope,'coverage':0.0});continue
                    valid &= np.all(np.isfinite(raw),axis=1)
                    if satgap is not None:valid &= np.isfinite(satgap)
                    coverage=float(valid.mean())
                    support.append({'window':wid,'fraction':frac,'scope':scope,'coverage':coverage})
                    if coverage<cfg['minimum_context_coverage']:continue
                    cal=calibrations[scope]
                    cb=design@np.array(cal['base_weights'])
                    g={'anchor':a,'daily':daily,'context':raw,'sat':satgap,'scope':scope}
                    predictions={'interpolation':a,'point_fusion':cb}
                    for method,use in [('no_context',False),('with_context',True)]:
                        if satgap is None and use:
                            features=np.column_stack([np.ones(len(cb)),cb-a,daily-a,raw])
                        else:features=physics.features(g,cb,use)
                        predictions[method]=cb+features@np.array(cal['coefficients'][method])
                    for method,pred in predictions.items():
                        rows.append({'station':w['station'],'window':wid,'fraction':frac,'scope':scope,
                            'method':method,'nmae':float(np.abs(np.maximum(pred[valid],floor[2])-y[valid]).mean())})
            if label=='all_hidden' and frac==.5 and plan['pattern_windows'][w['station']]==wid:
                name=f'forecasts/{wid}_{frac:.1f}_{label}.npz';r=read_forecast(name,hashes)
                a=r['anchor'];y=r['target'];x=r['experts'];vp=r['var']
                center=[]
                for ch in range(5):
                    daily=ev.daily(z,ch,ti);daily=np.where(np.isfinite(daily),daily,a[:,ch])
                    design=np.column_stack([a[:,ch],daily,vp[:,ch],*x[:,:,ch]])
                    center.append(design@np.array(hybrid[f'{ch}|all_hidden']['four_plus_var']))
                center=np.column_stack(center)
                seed=int(hashlib.sha256(f'20261226|{wid}'.encode()).hexdigest()[:16],16)
                rng=np.random.default_rng(seed);samples=[]
                for _ in range(32):
                    station=libstations[rng.integers(len(libstations))]
                    options=[i for i,k in enumerate(lm['keys']) if k[0]==station]
                    idx=options[rng.integers(len(options))]
                    shift=int(rng.integers(len(center)//96))*96
                    samples.append(center+np.roll(library[idx],shift,axis=0))
                ensemble=np.stack(samples)
                point=np.repeat(center[None],32,axis=0)
                for method,samples in [('residual_paths',ensemble),('point_mass',point)]:
                    for ch in (1,2,4):samples[:,:,ch]=np.maximum(samples[:,:,ch],floor[ch])
                    local,js=residual.metrics(samples,y)
                    for r in local:prob.append({'station':w['station'],'window':wid,'method':method,**r})
                    joint.append({'station':w['station'],'window':wid,'method':method,**js})
    fields=('crps','coverage_0.5','coverage_0.8','coverage_0.95','width_0.5','width_0.8','width_0.95',
            'peak_crps','dip_crps','variance_crps')
    for r in prob:
        for field in fields:r.setdefault(field,None)
    ev.save(OUT/'auxiliary.json',{'plan':ev.sha(OUT/'plan.json'),'context_inventory':ev.sha(ctx.OUT/'inventory.json'),
        'context_rows':rows,'context_support':support,
        'context_summary':ev.summarize(rows,('scope','method'),('nmae',)),
        'probability_rows':prob,'probability_summary':ev.summarize(prob,('method','channel'),fields),
        'joint_summary':ev.summarize(joint,('method',),('energy','variogram')),
        'scope':'Context is evaluated on common support. Residual ensembles use development paths only, '
                'with whole-day shifts and 32 draws on one preselected block per station.'})
    print('V18 context and ensemble scored',len(rows),len(prob),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['run','auxiliary'])
    {'run':run,'auxiliary':auxiliary}[p.parse_args().stage]()
