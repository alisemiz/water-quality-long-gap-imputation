"""Paired and staggered sensor outages on a preselected development block per station."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')

import argparse
import itertools
from pathlib import Path

import numpy as np
import torch

import four_goal_fusion_v15 as fusion
import four_goal_events_v16 as events
import seasonal_var_baseline_v15 as var

ev=fusion.ev
OUT=ev.ROOT/'data/interim/modeling/reports/four_goal_patterns_v15'


def bindings():
    return {'script':ev.sha(Path(__file__)),'source':ev.sha(ev.OUT/'plan.json'),
            'point':ev.sha(fusion.OUT/'frozen_weights.json'),'event':ev.sha(events.OUT/'frozen_weights.json'),
            'var':ev.sha(Path(var.__file__)),'bundle':ev.sha(ev.forecast.v7.v5.v4.v3.BUNDLE/'bundle_manifest.json')}


def prepare():
    ev.save(OUT/'plan.json',{'bindings':bindings(),'windows':ev.read(ev.OUT/'plan.json')['ablation_blocks'],
        'fraction':.5,'pairs':[list(p) for p in itertools.combinations(range(5),2)],
        'scope':'One hash-selected development block per station. Pair outages and one staggered oxygen outage.'})
    print('Pattern plan frozen')


def cases(n,plan):
    length=round(n*plan['fraction']);left=(n-length)//2
    for pair in plan['pairs']:
        mask=np.zeros((n,5),bool);mask[left:left+length,pair]=True
        yield 'pair_'+ '_'.join(map(str,pair)),mask,np.arange(left,left+length),pair
    mask=np.zeros((n,5),bool)
    starts=[0,(n-length)//3,left,2*(n-length)//3,n-length]
    for ch,start in enumerate(starts):mask[start:start+length,ch]=True
    yield 'staggered_2',mask,np.arange(left,left+length),[2]


def infer():
    plan=ev.read(OUT/'plan.json');assert plan['bindings']==bindings()
    v7=ev.forecast.v7;cfg,centers,scales=v7.environment();bundle=v7.v5.v4.v3.BUNDLE
    torch.set_num_threads(2);seed=ev.read(v7.v5.CFG)['seed']
    models=v7.v5.v4.v3.runtime.load_models(torch,bundle,cfg,'cpu')
    cohort=ev.ROOT/ev.read(ev.forecast.CFG)['cohort'];hashes={}
    for w in ev.read(ev.OUT/'plan.json')['windows']:
        if plan['windows'][w['station']]!=w['id']:continue
        path=cohort/'windows'/(w['id']+'.npz');assert ev.sha(path)==w['sha256']
        with np.load(path,allow_pickle=False) as f:z=(f['values']-centers)/scales
        for label,mask,ti,channels in cases(len(z),plan):
            name=f'forecasts/{w["id"]}_{label}.npz';file=OUT/name;receipt=file.with_suffix('.receipt.json')
            if file.exists() and receipt.exists():
                r=ev.read(receipt);assert r['sha256']==ev.sha(file) and r['plan']==ev.sha(OUT/'plan.json')
                hashes[name]=r['sha256'];continue
            natural=~np.isfinite(z)&~mask;visible=~(mask|natural)
            planes=np.concatenate([np.where(visible,z,0),visible,mask,natural,np.zeros_like(mask)],axis=1)
            cond=torch.from_numpy(planes.T[None].astype('float32'));pred=[]
            with torch.inference_mode():
                for kind in v7.v5.KINDS:
                    if kind=='anchor_v':
                        draws=models[kind].sample(cond,num_samples=4,sample_chunk_size=1,
                            generator=torch.Generator().manual_seed(seed))[0].numpy().transpose(0,2,1)
                        arr=np.median(draws,axis=0)
                    else:arr=models[kind](cond)[0].numpy().T
                    pred.append(arr[np.ix_(ti,channels)])
            anchors=[]
            for ch in channels:
                obs=np.flatnonzero(visible[:,ch])
                anchors.append(np.interp(ti,obs,z[obs,ch]))
            va,info=var.predict(z,mask)
            file.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(file,experts=np.stack(pred),anchor=np.stack(anchors,axis=1),
                target=z[np.ix_(ti,channels)],time=ti,channels=np.array(channels),var=va[np.ix_(ti,channels)])
            ev.save(receipt,{'sha256':ev.sha(file),'plan':ev.sha(OUT/'plan.json'),'var':info})
            hashes[name]=ev.sha(file)
        print('Pattern forecasts',w['id'],flush=True)
    ev.save(OUT/'forecast_hashes.json',{'plan':ev.sha(OUT/'plan.json'),'files':hashes})


def run():
    plan=ev.read(OUT/'plan.json');assert plan['bindings']==bindings()
    hashes=ev.read(OUT/'forecast_hashes.json')['files']
    folds={(r['heldout'],r['channel'],r['scenario']):r['weights']['fit_full']
        for r in ev.read(fusion.OUT/'scores.json')['folds'] if r['heldout'] is not None}
    ef={(r['heldout'],r['channel'],r['scenario']):r['weights']
        for r in ev.read(events.OUT/'scores.json')['folds'] if r['heldout'] is not None}
    cohort=ev.ROOT/ev.read(ev.forecast.CFG)['cohort'];_,centers,scales=ev.forecast.v7.environment()
    floor=-centers/scales;rows=[]
    for w in ev.read(ev.OUT/'plan.json')['windows']:
        if plan['windows'][w['station']]!=w['id']:continue
        with np.load(cohort/'windows'/(w['id']+'.npz'),allow_pickle=False) as f:z=(f['values']-centers)/scales
        for label,_,_,_ in cases(len(z),plan):
            name=f'forecasts/{w["id"]}_{label}.npz';assert ev.sha(OUT/name)==hashes[name]
            with np.load(OUT/name,allow_pickle=False) as f:
                x,a,y,ti,channels,vp=(f[k] for k in ('experts','anchor','target','time','channels','var'))
            for j,ch in enumerate(channels):
                visible=np.ones(len(z),bool);visible[ti]=False
                lo,hi=np.quantile(z[visible&np.isfinite(z[:,ch]),ch],[.1,.9])
                daily=ev.daily(z,ch,ti);daily=np.where(np.isfinite(daily),daily,a[:,j])
                design=np.column_stack([a[:,j],daily,*x[:,:,j]])
                key=(w['station'],int(ch),'single')
                predictions={'interpolation':a[:,j],'daily_median':daily,'seasonal_var':vp[:,j],
                    'equal_four':x[:,:,j].mean(axis=0),'point_fusion':design@folds[key],
                    'event_fusion':design@ef[key],**dict(zip(fusion.EXPERTS,x[:,:,j]))}
                for method,raw in predictions.items():
                    met=ev.metric(ev.project(raw,ch,floor),y[:,j],lo,hi,scales[ch])
                    rows.append({'station':w['station'],'window':w['id'],'pattern':label,
                        'channel':ev.CODES[ch],'method':method,**met})
    fields=('nmae','peak_error','dip_error','peak_time_hours','dip_time_hours','high_duration_hours',
            'low_duration_hours','variance_error','variance_ratio')
    ev.save(OUT/'scores.json',{'plan_sha256':ev.sha(OUT/'plan.json'),'rows':rows,
        'summary':ev.summarize(rows,('pattern','channel','method'),fields),
        'scope':'Exploratory patterns. Frozen single-outage fusion transfers without refitting.'})
    print('Pattern scores',len(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','infer','run'])
    {'prepare':prepare,'infer':infer,'run':run}[p.parse_args().stage]()
