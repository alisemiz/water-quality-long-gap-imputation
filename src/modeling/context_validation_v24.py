"""Frozen V23 context gate validation on fresh V24 stations."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ.setdefault('OMP_NUM_THREADS','2')

import argparse
from pathlib import Path

import numpy as np

import context_expert_v23 as v23

ev=v23.ev
v22=v23.v22
v=v22.v
ROOT=v23.ROOT
CFG=ROOT/'configs/modeling/context_validation_v24.json'
OUT=ROOT/'data/interim/modeling/reports/context_validation_v24'
COHORT=ROOT/'data/interim/modeling/reports/four_goal_stations_v24c'


def bindings():
    return {'script':ev.sha(Path(__file__)),'config':ev.sha(CFG),
            'report':ev.sha(ROOT/'src/modeling/report_context_validation_v24.py'),
            'v23_script':ev.sha(Path(v23.__file__)),'v23_plan':ev.sha(v23.OUT/'plan.json'),
            'v23_gate':ev.sha(v23.OUT/'frozen_gate.json'),'v23_audit':ev.sha(v23.OUT/'verification.json'),
            'v22_scores':ev.sha(v22.OUT/'scores.json'),'v22_weights':ev.sha(v22.OUT/'frozen_weights.json'),
            'feature_script':ev.sha(Path(v.__file__)),'cohort':ev.sha(COHORT/'cohort_freeze.json'),
            'cohort_plan':ev.sha(COHORT/'candidate_freeze.json'),
            'bundle':ev.sha(ev.forecast.v7.v5.v4.v3.BUNDLE/'bundle_manifest.json')}


def freeze():
    cfg=ev.read(CFG);c=ev.read(COHORT/'cohort_freeze.json')
    audit=ev.read(COHORT/'verification.json')
    assert audit['status']=='passed' and audit['cohort']==ev.sha(COHORT/'cohort_freeze.json')
    assert ev.read(v23.OUT/'verification.json')['gate']==ev.sha(v23.OUT/'frozen_gate.json')
    dev=set(ev.read(v23.OUT/'frozen_gate.json')['stations'])
    old=set(ev.read(v22.OUT/'final_plan.json')['stations'])
    old.update(w['station'] for version in ('v14f','v20','v21_combined','v22') for w in
               ev.read(ROOT/f'data/interim/modeling/reports/four_goal_stations_{version}/cohort_freeze.json')['windows'])
    stations={w['station'] for w in c['windows']}
    assert stations and not stations&(dev|old)
    ev.save(OUT/'final_plan.json',{'bindings':bindings(),'stations':sorted(stations),
        'cohort_audit':ev.sha(COHORT/'verification.json'),
        'adequate':len(stations)>=cfg['minimum_stations'] and len(c['huc2_regions'])>=cfg['minimum_huc2'],
        'primary':'V23 context versus seasonal VAR, single oxygen nMAE. Gain >=5%, wins >=80%, CI lower >0.',
        'scope':'All V23 decisions frozen before V24 inference. Sensor visibility and expert ablations are secondary.'})
    print('V24 final plan frozen',len(stations),flush=True)


def check():
    p=ev.read(OUT/'final_plan.json');assert p['bindings']==bindings()
    assert p['cohort_audit']==ev.sha(COHORT/'verification.json')
    return p


def infer(shard):
    check();cfg=ev.read(CFG);assert 0<=shard<cfg['shards']
    models,centers,scales=v.load_models();floor=-centers/scales;files={}
    for wi,w in enumerate(ev.read(COHORT/'cohort_freeze.json')['windows']):
        if wi%cfg['shards']!=shard:continue
        source=COHORT/'windows'/(w['id']+'.npz');assert ev.sha(source)==w['sha256']
        with np.load(source,allow_pickle=False) as f:z=(f['values']-centers)/scales
        for frac,scenario,ti,mask in v22.cases(w):
            name=f"features/{w['id']}_{frac:.1f}_{scenario}.npz";path=OUT/'final'/name
            receipt=path.with_suffix('.receipt.json')
            if path.exists() and receipt.exists():
                r=ev.read(receipt);assert r['sha256']==ev.sha(path) and r['plan']==ev.sha(OUT/'final_plan.json')
                files[name]=r['sha256'];continue
            if path.exists() or receipt.exists():raise FileExistsError(path)
            experts=v.neural(models,z,mask,ti,[2])
            x,info=v.design(z,mask,ti,[2],experts);raw=x[:,0,:]
            projected=v.projected(raw,2,floor)[:,v22.COLS]
            feat=v23.context(z,mask,ti,projected)
            path.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(path,x=raw,time=ti,context=feat)
            ev.save(receipt,{'sha256':ev.sha(path),'plan':ev.sha(OUT/'final_plan.json'),'var':info})
            files[name]=ev.sha(path)
            print('V24 inference',shard,w['id'],frac,scenario,flush=True)
    ev.save(OUT/'final'/f'shard_{shard}.json',{'plan':ev.sha(OUT/'final_plan.json'),'files':files})


def collect():
    check();files={};cfg=ev.read(CFG)
    for i in range(cfg['shards']):
        part=ev.read(OUT/'final'/f'shard_{i}.json')
        assert part['plan']==ev.sha(OUT/'final_plan.json') and not set(files)&set(part['files'])
        files.update(part['files'])
    expected={f"features/{w['id']}_{frac:.1f}_{scenario}.npz" for w in
              ev.read(COHORT/'cohort_freeze.json')['windows'] for frac,scenario,_,_ in v22.cases(w)}
    assert set(files)==expected
    for name,h in files.items():assert ev.sha(OUT/'final'/name)==h
    ev.save(OUT/'final/feature_hashes.json',{'plan':ev.sha(OUT/'final_plan.json'),'files':files})
    print('V24 collected',len(files),flush=True)


def remove_expert(x,feat,gate,cfg,index):
    f=feat.copy();j=5+index-1
    if j<len(gate['mean']):f[j]=gate['mean'][j]
    w=v23.weights(f,gate,cfg);w[index]=0;w/=w.sum()
    return x@w


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','infer','collect','evaluate','report'])
    p.add_argument('--shard',type=int,default=0);a=p.parse_args()
    if a.stage in ('evaluate','report'):
        import report_context_validation_v24 as report
        {'evaluate':report.evaluate,'report':report.run}[a.stage]()
    else:{'freeze':freeze,'infer':lambda:infer(a.shard),'collect':collect}[a.stage]()
