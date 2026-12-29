"""Fresh station validation of the frozen V25 event correction."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ.setdefault('OMP_NUM_THREADS','2')

import argparse
from pathlib import Path

import numpy as np

import event_context_v25b as model

a=model.a
v24=a.v24
v23=a.v23
ev=a.ev
ROOT=a.ROOT
CFG=ROOT/'configs/modeling/event_validation_v25.json'
OUT=ROOT/'data/interim/modeling/reports/event_validation_v25'
COHORT=ROOT/'data/interim/modeling/reports/four_goal_stations_v25'


def bindings():
    return {'script':ev.sha(Path(__file__)),'config':ev.sha(CFG),
        'report':ev.sha(ROOT/'src/modeling/report_event_validation_v25.py'),
        'model':ev.sha(Path(model.__file__)),'model_plan':ev.sha(model.OUT/'plan.json'),
        'correction':ev.sha(model.OUT/'frozen_correction.json'),
        'v25a':ev.sha(a.OUT/'frozen_head.json'),'v23':ev.sha(v23.OUT/'frozen_gate.json'),
        'v24':ev.sha(v24.OUT/'scores.json'),'v22':ev.sha(v24.v22.OUT/'frozen_weights.json'),
        'cohort':ev.sha(COHORT/'cohort_freeze.json'),'cohort_plan':ev.sha(COHORT/'candidate_freeze.json'),
        'cohort_audit':ev.sha(COHORT/'verification.json'),
        'feature_script':ev.sha(Path(v24.v.__file__)),
        'bundle':ev.sha(ev.forecast.v7.v5.v4.v3.BUNDLE/'bundle_manifest.json')}


def freeze():
    cfg=ev.read(CFG);c=ev.read(COHORT/'cohort_freeze.json');audit=ev.read(COHORT/'verification.json')
    assert audit['status']=='passed' and audit['cohort']==ev.sha(COHORT/'cohort_freeze.json')
    ids={w['station'] for w in c['windows']}
    prior=set(ev.read(a.OUT/'frozen_head.json')['training_stations'])
    for version in ('v14f','v20','v21_combined','v22','v24c'):
        prior.update(w['station'] for w in ev.read(ROOT/f'data/interim/modeling/reports/four_goal_stations_{version}/cohort_freeze.json')['windows'])
    assert ids and not ids&prior
    ev.save(OUT/'final_plan.json',{'bindings':bindings(),'stations':sorted(ids),
        'adequate':len(ids)>=cfg['minimum_stations'] and len(c['huc2_regions'])>=cfg['minimum_huc2'],
        'primary':'Single oxygen nMAE versus seasonal VAR. Require >=5% gain, >=80% wins and positive bootstrap lower bound. '
                  'High and low interval F1 must also improve on common-defined blocks.',
        'scope':'V25b correction frozen on exposed data before new station predictions. No post-final selection.'})
    print('V25 final frozen',len(ids),flush=True)


def check():
    p=ev.read(OUT/'final_plan.json');assert p['bindings']==bindings();return p


def cases(w):
    for frac,scenario,ti,mask in v24.v22.cases(w):
        if scenario in a.SCENARIOS:yield frac,scenario,ti,mask


def infer(shard):
    check();cfg=ev.read(CFG);assert 0<=shard<cfg['shards']
    models,centers,scales=v24.v.load_models();floor=-centers/scales;files={}
    for wi,w in enumerate(ev.read(COHORT/'cohort_freeze.json')['windows']):
        if wi%cfg['shards']!=shard:continue
        src=COHORT/'windows'/(w['id']+'.npz');assert ev.sha(src)==w['sha256']
        with np.load(src,allow_pickle=False) as f:z=(f['values']-centers)/scales
        for frac,scenario,ti,mask in cases(w):
            name=f"features/{w['id']}_{frac:.1f}_{scenario}.npz";path=OUT/'final'/name
            receipt=path.with_suffix('.receipt.json')
            if path.exists() and receipt.exists():
                r=ev.read(receipt);assert r['sha256']==ev.sha(path) and r['plan']==ev.sha(OUT/'final_plan.json')
                files[name]=r['sha256'];continue
            if path.exists() or receipt.exists():raise FileExistsError(path)
            experts=v24.v.neural(models,z,mask,ti,[2])
            x,info=v24.v.design(z,mask,ti,[2],experts);raw=x[:,0,:]
            projected=v24.v.projected(raw,2,floor)[:,v24.v22.COLS]
            feat=v23.context(z,mask,ti,projected)
            visible=np.isfinite(z[:,2])&~mask[:,2];lo,hi=np.quantile(z[visible,2],[.1,.9])
            path.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(path,x=raw,time=ti,context=feat,bounds=np.array([lo,hi]))
            ev.save(receipt,{'sha256':ev.sha(path),'plan':ev.sha(OUT/'final_plan.json'),'var':info})
            files[name]=ev.sha(path);print('V25 inference',shard,w['id'],frac,scenario,flush=True)
    ev.save(OUT/'final'/f'shard_{shard}.json',{'plan':ev.sha(OUT/'final_plan.json'),'files':files})


def collect():
    check();files={}
    for i in range(ev.read(CFG)['shards']):
        p=ev.read(OUT/'final'/f'shard_{i}.json')
        assert p['plan']==ev.sha(OUT/'final_plan.json') and not set(files)&set(p['files'])
        files.update(p['files'])
    expected={f"features/{w['id']}_{f:.1f}_{s}.npz" for w in ev.read(COHORT/'cohort_freeze.json')['windows']
              for f,s,_,_ in cases(w)}
    assert set(files)==expected
    for name,h in files.items():assert ev.sha(OUT/'final'/name)==h
    ev.save(OUT/'final/feature_hashes.json',{'plan':ev.sha(OUT/'final_plan.json'),'files':files})
    print('V25 collected',len(files),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','infer','collect','evaluate','report'])
    p.add_argument('--shard',type=int,default=0);args=p.parse_args()
    if args.stage in ('evaluate','report'):
        import report_event_validation_v25 as report
        {'evaluate':report.evaluate,'report':report.run}[args.stage]()
    else:{'freeze':freeze,'infer':lambda:infer(args.shard),'collect':collect}[args.stage]()
