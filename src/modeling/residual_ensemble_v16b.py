"""Joint residual-path ensemble with outer station holdouts."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import hashlib
from pathlib import Path

import numpy as np

import statistical_hybrid_v15b as hybrid
from generative_pilot_v16 import crps

ev=hybrid.ev
OUT=ev.ROOT/'data/interim/modeling/reports/residual_ensemble_v16b'


def bindings():
    return {'script':ev.sha(Path(__file__)),'hybrid':ev.sha(hybrid.OUT/'frozen_weights.json'),
            'folds':ev.sha(hybrid.OUT/'scores.json'),'draws':ev.sha(
                ev.ROOT/'data/interim/modeling/reports/generative_pilot_v16/plan.json')}


def prepare():
    ev.save(OUT/'plan.json',{'bindings':bindings(),'draws':32,'seed':20261226,
        'scope':'Resample whole five-channel residual paths from development stations, shifted by whole days. '
                'Outer held-out station excluded from both fusion calibration and residual library.'})
    print('Residual ensemble plan frozen')


def paths(groups,weights):
    by={}
    for g in groups:
        if g['scenario']!='all_hidden' or g['fraction']!=.5:continue
        key=(g['station'],g['window']);ch=g['channel']
        if key not in by:by[key]={}
        by[key][ch]=g['y']-g['x']@np.array(weights[f'{ch}|all_hidden']['four_plus_var'])
    out={}
    for key,channels in by.items():
        r=np.column_stack([channels[c] for c in range(5)])
        for ch in range(5):
            valid=np.flatnonzero(np.isfinite(r[:,ch]))
            if len(valid)<.9*len(r):break
            r[:,ch]=np.interp(np.arange(len(r)),valid,r[valid,ch])
        else:out[key]=r
    return out


def metrics(ensemble,y):
    rows=[]
    for ch in range(5):
        ok=np.isfinite(y[:,ch]);s=ensemble[:,ok,ch];truth=y[ok,ch]
        row={'channel':ev.CODES[ch],'crps':float(crps(s,truth).mean())}
        for level in (.5,.8,.95):
            lo,hi=np.quantile(s,[(1-level)/2,(1+level)/2],axis=0)
            row[f'coverage_{level}']=float(np.mean((truth>=lo)&(truth<=hi)))
            row[f'width_{level}']=float(np.mean(hi-lo))
        if ch==2:
            for name,func in [('peak',np.max),('dip',np.min),('variance',np.var)]:
                row[name+'_crps']=float(crps(np.array([func(v) for v in s]),np.array(func(truth))))
        rows.append(row)
    valid=np.all(np.isfinite(y),axis=1);s=ensemble[:,valid];truth=y[valid]
    first=np.linalg.norm(s-truth[None],axis=2).mean()
    second=sum(np.linalg.norm(s[i][None]-s,axis=2).mean() for i in range(len(s)))/len(s)
    vg=[]
    for c in range(5):
        for d in range(c):
            vg.append(np.mean((np.abs(truth[:,c]-truth[:,d])**.5-
                np.mean(np.abs(s[:,:,c]-s[:,:,d])**.5,axis=0))**2))
    return rows,{'energy':float(first-.5*second),'variogram':float(np.mean(vg))}


def run():
    plan=ev.read(OUT/'plan.json');assert plan['bindings']==bindings()
    groups=hybrid.dev_groups();stations=sorted({g['station'] for g in groups})
    folds={(r['heldout'],r['channel'],r['scenario']):r['weights']
        for r in ev.read(hybrid.OUT/'scores.json')['folds']}
    choose=ev.read(ev.OUT/'plan.json')['ablation_blocks']
    _,centers,scales=ev.forecast.v7.environment();floor=-centers/scales
    rows=[];joint=[];supports=[]
    for held in stations:
        weights={f'{ch}|all_hidden':folds[(held,ch,'all_hidden')] for ch in range(5)}
        lib=paths([g for g in groups if g['station']!=held],weights)
        assert all(k[0]!=held for k in lib)
        for wid in [choose[held]]:
            gs=sorted([g for g in groups if g['window']==wid and g['fraction']==.5 and
                       g['scenario']=='all_hidden'],key=lambda g:g['channel'])
            center=np.column_stack([g['x']@np.array(weights[f'{g["channel"]}|all_hidden']['four_plus_var']) for g in gs])
            y=np.column_stack([g['y'] for g in gs])
            seed=int(hashlib.sha256(f'{plan["seed"]}|{wid}'.encode()).hexdigest()[:16],16)
            rng=np.random.default_rng(seed);keys=list(lib)
            samples=[]
            for _ in range(plan['draws']):
                station=sorted({k[0] for k in keys})[rng.integers(len({k[0] for k in keys}))]
                options=[k for k in keys if k[0]==station];key=options[rng.integers(len(options))]
                shift=int(rng.integers(len(center)//96))*96
                samples.append(center+np.roll(lib[key],shift,axis=0))
            ensemble=np.stack(samples)
            for ch in (1,2,4):ensemble[:,:,ch]=np.maximum(ensemble[:,:,ch],floor[ch])
            local,js=metrics(ensemble,y)
            for r in local:rows.append({'station':held,'window':wid,**r})
            joint.append({'station':held,'window':wid,**js})
            supports.append({'heldout':held,'library_stations':len({k[0] for k in keys}),'paths':len(keys)})
    # Freeze a development-only library for prospective use.
    full={f'{ch}|all_hidden':folds[(None,ch,'all_hidden')] for ch in range(5)}
    library=paths(groups,full);keys=sorted(library)
    file=OUT/'residual_library.npz';array=np.stack([library[k] for k in keys])
    if file.exists():
        with np.load(file,allow_pickle=False) as f:assert np.array_equal(f['paths'],array)
    else:np.savez_compressed(file,paths=array)
    ev.save(OUT/'library_manifest.json',{'sha256':ev.sha(file),'keys':[list(k) for k in keys],
        'plan':ev.sha(OUT/'plan.json'),'scope':'Development residual paths with within-channel interpolation of missing residuals.'})
    fields=('crps','coverage_0.5','coverage_0.8','coverage_0.95','width_0.5','width_0.8','width_0.95',
            'peak_crps','dip_crps','variance_crps')
    for r in rows:
        for field in fields:r.setdefault(field,None)
    ev.save(OUT/'scores.json',{'plan_sha256':ev.sha(OUT/'plan.json'),'rows':rows,'joint':joint,'support':supports,
        'summary':ev.summarize(rows,('channel',),fields),
        'joint_summary':ev.summarize(joint,(),('energy','variogram')),
        'scope':'Outer station holdout on the selected development blocks. Calibration paths are in-sample '
                'on the other stations. Circular day shifts introduce a seam.'})
    print('Residual ensemble evaluated',len(rows),'rows')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run'])
    {'prepare':prepare,'run':run}[p.parse_args().stage]()
