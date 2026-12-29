"""Joint diffusion-draw pilot and probabilistic verification on development blocks."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')

import argparse
from pathlib import Path

import numpy as np
import torch

import four_goal_events_v16 as events
import four_goal_fusion_v15 as fusion

ev=fusion.ev
ROOT=ev.ROOT
OUT=ROOT/'data/interim/modeling/reports/generative_pilot_v16'


def bindings():
    return {'script':ev.sha(Path(__file__)),'config':ev.sha(events.CFG),
            'point':ev.sha(fusion.OUT/'frozen_weights.json'),'event':ev.sha(events.OUT/'frozen_weights.json'),
            'source':ev.sha(ev.OUT/'forecast_hashes.json'),
            'bundle':ev.sha(ev.forecast.v7.v5.v4.v3.BUNDLE/'bundle_manifest.json')}


def prepare():
    plan=ev.read(ev.OUT/'plan.json')
    ev.save(OUT/'plan.json',{'bindings':bindings(),'windows':plan['ablation_blocks'],
        'fraction':.5,'scenario':'all_hidden','draws':ev.read(events.CFG)['diffusion_draws'],
        'scope':'One hash-selected development block per station. Preserve joint draws.'})
    print('Generative plan frozen')


def infer():
    plan=ev.read(OUT/'plan.json');assert plan['bindings']==bindings()
    v7=ev.forecast.v7;config,centers,scales=v7.environment()
    bundle=v7.v5.v4.v3.BUNDLE
    for name,h in ev.read(bundle/'bundle_manifest.json')['file_sha256'].items():assert ev.sha(bundle/name)==h
    torch.set_num_threads(2)
    model=v7.v5.v4.v3.runtime.load_models(torch,bundle,config,'cpu')['anchor_v']
    cfg=ev.read(ev.forecast.CFG); cohort=ROOT/cfg['cohort'];receipts=[]
    for w in ev.read(ev.OUT/'plan.json')['windows']:
        if plan['windows'][w['station']]!=w['id']:continue
        path=cohort/'windows'/(w['id']+'.npz');assert ev.sha(path)==w['sha256']
        with np.load(path,allow_pickle=False) as f:z=(f['values']-centers)/scales
        n=len(z)//2;left=(len(z)-n)//2;ti=np.arange(left,left+n)
        file=OUT/'draws'/(w['id']+'.npz');receipt=file.with_suffix('.receipt.json')
        if file.exists() and receipt.exists():
            r=ev.read(receipt);assert r['sha256']==ev.sha(file) and r['plan']==ev.sha(OUT/'plan.json')
            receipts.append(r);continue
        hidden=np.zeros_like(z,bool);hidden[ti]=True
        natural=~np.isfinite(z)&~hidden;visible=~(hidden|natural)
        planes=np.concatenate([np.where(visible,z,0),visible,hidden,natural,np.zeros_like(hidden)],axis=1)
        cond=torch.from_numpy(planes.T[None].astype('float32'))
        with torch.inference_mode():
            draws=model.sample(cond,num_samples=plan['draws'],sample_chunk_size=1,
                generator=torch.Generator().manual_seed(ev.read(events.CFG)['seed']))[0].numpy().transpose(0,2,1)
        draws=draws[:,ti,:]
        assert np.isfinite(draws).all()
        file.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(file,draws=draws,time=ti)
        r={'window':w['id'],'station':w['station'],'sha256':ev.sha(file),'plan':ev.sha(OUT/'plan.json')}
        ev.save(receipt,r);receipts.append(r)
        print('Joint draws',w['id'],flush=True)
    ev.save(OUT/'draw_hashes.json',{'plan':ev.sha(OUT/'plan.json'),'records':receipts})


def crps(samples,y):
    # Empirical ensemble CRPS for each scalar outcome.
    s=len(samples);ordered=np.sort(samples,axis=0)
    rank=(2*np.arange(1,s+1)-s-1).reshape((s,)+(1,)*(samples.ndim-1))
    return np.mean(np.abs(samples-y),axis=0)-np.sum(rank*ordered,axis=0)/(s*s)


def run():
    plan=ev.read(OUT/'plan.json');assert plan['bindings']==bindings()
    receipts=ev.read(OUT/'draw_hashes.json')['records']
    _,centers,scales=ev.forecast.v7.environment();floor=-centers/scales
    cohort=ROOT/ev.read(ev.forecast.CFG)['cohort']
    point=ev.read(fusion.OUT/'frozen_weights.json')['weights']
    event=ev.read(events.OUT/'frozen_weights.json')['weights']
    # Use held-out development weights for probabilistic evaluation.
    pf={(r['heldout'],r['channel'],r['scenario']):r['weights']['fit_full']
        for r in ev.read(fusion.OUT/'scores.json')['folds'] if r['heldout'] is not None}
    ef={(r['heldout'],r['channel'],r['scenario']):r['weights']
        for r in ev.read(events.OUT/'scores.json')['folds'] if r['heldout'] is not None}
    hashes=ev.read(ev.OUT/'forecast_hashes.json')['files'];rows=[];joint=[]
    for r in receipts:
        wid=r['window'];sid=r['station'];file=OUT/'draws'/(wid+'.npz');assert ev.sha(file)==r['sha256']
        with np.load(file,allow_pickle=False) as f:draws,ti=f['draws'],f['time']
        name=f'forecasts/{wid}_0.5_all_hidden.npz';assert ev.sha(ev.OUT/name)==hashes[name]
        with np.load(ev.OUT/name,allow_pickle=False) as f:x,a,y=(f[k] for k in ('experts','anchor','target'))
        with np.load(cohort/'windows'/(wid+'.npz'),allow_pickle=False) as f:z=(f['values']-centers)/scales
        daily=np.stack([ev.daily(z,ch,ti) for ch in range(5)],axis=1)
        daily=np.where(np.isfinite(daily),daily,a)
        base=np.stack([a,daily,*x],axis=2)
        methods={'diffusion':draws.copy(),'equal_four':np.broadcast_to(x.mean(axis=0),(len(draws),*y.shape)).copy()}
        # Replace the diffusion median with each sampled diffusion trajectory.
        methods['equal_four']+=(draws-x[1])/4
        for method,table in [('point_fusion',pf),('event_fusion',ef)]:
            weights=np.array([table[(sid,ch,'all_hidden')] for ch in range(5)])
            center=np.einsum('tck,ck->tc',base,weights)
            methods[method]=center[None,:,:]+(draws-x[1])*weights[:,3]
        for method,ensemble in methods.items():
            for ch in (1,2,4):ensemble[:,:,ch]=np.maximum(ensemble[:,:,ch],floor[ch])
            for ch in range(5):
                valid=np.isfinite(y[:,ch]);s=ensemble[:,valid,ch];truth=y[valid,ch]
                row={'station':sid,'window':wid,'channel':ev.CODES[ch],'method':method,
                     'crps':float(crps(s,truth).mean())}
                for level in ev.read(events.CFG)['interval_levels']:
                    lo,hi=np.quantile(s,[(1-level)/2,(1+level)/2],axis=0)
                    row[f'coverage_{level}']=float(np.mean((truth>=lo)&(truth<=hi)))
                    row[f'width_{level}']=float(np.mean(hi-lo))
                if ch==2:
                    for key,func in [('peak',np.max),('dip',np.min),('variance',np.var)]:
                        vals=np.array([func(samp) for samp in s])
                        row[key+'_crps']=float(crps(vals,np.array(func(truth))))
                rows.append(row)
            valid=np.all(np.isfinite(y),axis=1);s=ensemble[:,valid,:];truth=y[valid]
            first=np.linalg.norm(s-truth[None,:,:],axis=2).mean()
            second=0.
            for i in range(len(s)):
                second+=np.linalg.norm(s[i][None,:,:]-s,axis=2).mean()/len(s)
            variogram=0.;pairs=0
            for c in range(5):
                for d in range(c):
                    expected=np.mean(np.abs(s[:,:,c]-s[:,:,d])**.5,axis=0)
                    variogram+=np.mean((np.abs(truth[:,c]-truth[:,d])**.5-expected)**2);pairs+=1
            joint.append({'station':sid,'window':wid,'method':method,
                          'energy':float(first-.5*second),'variogram':float(variogram/pairs)})
    fields=['crps',*[f'{name}_{level}' for level in ev.read(events.CFG)['interval_levels'] for name in ('coverage','width')],
            'peak_crps','dip_crps','variance_crps']
    for r in rows:
        for field in fields:r.setdefault(field,None)
    ev.save(OUT/'scores.json',{'plan_sha256':ev.sha(OUT/'plan.json'),'rows':rows,'joint':joint,
        'summary':ev.summarize(rows,('channel','method'),fields),
        'joint_summary':ev.summarize(joint,('method',),('energy','variogram')),
        'scope':'Exploratory joint draws on six selected development blocks. Intervals from 32 draws have limited tail resolution.'})
    print('Generative scores',len(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','infer','run'])
    {'prepare':prepare,'infer':infer,'run':run}[p.parse_args().stage]()
