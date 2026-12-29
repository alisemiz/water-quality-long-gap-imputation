"""Sharded prospective evaluation inference with frozen V1 experts."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','2')

import argparse
import hashlib
import itertools
from pathlib import Path

import numpy as np
import torch

import four_goal_fusion_v15 as fusion
import four_goal_patterns_v15 as patterns
import seasonal_var_baseline_v15 as var

ev=fusion.ev
ROOT=ev.ROOT
OUT=ROOT/'data/interim/modeling/reports/four_goal_final_v18'
COHORT=ROOT/'data/interim/modeling/reports/four_goal_stations_v14f'
SHARDS=3


def bindings():
    files={'runner':Path(__file__),'evaluator':ROOT/'src/modeling/evaluate_four_goal_final_v18.py',
        'context_runner':ROOT/'src/modeling/four_goal_context_final_v18.py',
        'cohort':COHORT/'cohort_freeze.json','point':fusion.OUT/'frozen_weights.json',
        'hybrid':ROOT/'data/interim/modeling/reports/statistical_hybrid_v15b/frozen_weights.json',
        'ablation':ROOT/'data/interim/modeling/reports/hybrid_ablation_v15c/frozen_weights.json',
        'event':ROOT/'data/interim/modeling/reports/four_goal_events_v16/frozen_weights.json',
        'physics':ROOT/'data/interim/modeling/reports/four_goal_physics_v17/frozen_context.json',
        'residual':ROOT/'data/interim/modeling/reports/residual_ensemble_v16b/library_manifest.json',
        'var':Path(var.__file__),'patterns':Path(patterns.__file__),
        'metric_code':Path(ev.__file__),'fusion_code':Path(fusion.__file__),
        'physics_code':ROOT/'src/modeling/four_goal_physics_v17.py',
        'physics_config':ROOT/'configs/modeling/four_goal_physics_v17.json',
        'weather_code':ROOT/'src/modeling/evaluate_weather_physics_v13.py',
        'weather_config':ROOT/'configs/modeling/weather_physics_evidence_v13.json',
        'context_code':ROOT/'src/modeling/evaluate_context_physics_v13.py',
        'residual_code':ROOT/'src/modeling/residual_ensemble_v16b.py',
        'residual_library':ROOT/'data/interim/modeling/reports/residual_ensemble_v16b/residual_library.npz',
        'event_code':ROOT/'src/modeling/four_goal_events_v16.py',
        'hybrid_code':ROOT/'src/modeling/statistical_hybrid_v15b.py',
        'bundle':ev.forecast.v7.v5.v4.v3.BUNDLE/'bundle_manifest.json'}
    return {k:ev.sha(v) for k,v in files.items()}


def prepare():
    c=ev.read(COHORT/'cohort_freeze.json')
    assert c['windows'] and len(c['accepted'])>=1
    stations=sorted({w['station'] for w in c['windows']})
    assert not set(stations)&set(ev.read(fusion.OUT/'frozen_weights.json')['training_stations'])
    selected={s:min((w['id'] for w in c['windows'] if w['station']==s),
        key=lambda wid:hashlib.sha256(f'20261223|{wid}'.encode()).digest()) for s in stations}
    ev.save(OUT/'plan.json',{'bindings':bindings(),'shards':SHARDS,'pattern_windows':selected,
        'fractions':[.4,.5,.6],'primary':'four_plus_var','primary_endpoint':'oxygen single-channel nMAE',
        'primary_baseline':'interpolation','secondary_baselines':['daily_median','seasonal_var','each_single_expert'],
        'descriptive_success':{'relative_gain':.05,'station_win_fraction':.8,'bootstrap_lower_above_zero':True},
        'bootstrap_seed':20261223,'bootstrap_replicates':10000,
        'scope':'Prospective fixed evaluation. All methods and comparisons are reported. '
                'Nested masks and blocks are clustered by station. Network screening cannot certify independence.',
        'station_goal_met':c['meets_station_goal'],'stations':stations})
    print('V18 evaluation plan frozen',len(stations),'stations')


def cases(w,plan):
    n=w['days']*96
    for frac in plan['fractions']:
        length=round(n*frac);left=(n-length)//2;ti=np.arange(left,left+length)
        for ch in range(5):
            hidden=np.zeros((n,5),bool);hidden[ti,ch]=True
            yield frac,f'single_{ch}',hidden,ti,[ch]
        hidden=np.zeros((n,5),bool);hidden[ti]=True
        yield frac,'all_hidden',hidden,ti,list(range(5))
    if plan['pattern_windows'][w['station']]==w['id']:
        pp={'fraction':.5,'pairs':[list(p) for p in itertools.combinations(range(5),2)]}
        for label,mask,ti,channels in patterns.cases(n,pp):yield .5,label,mask,ti,channels


def all_cases(plan):
    for w in ev.read(COHORT/'cohort_freeze.json')['windows']:
        for frac,label,hidden,ti,channels in cases(w,plan):
            yield w,frac,label,hidden,ti,channels


def infer(shard):
    plan=ev.read(OUT/'plan.json');assert plan['bindings']==bindings()
    assert 0<=shard<plan['shards']
    v7=ev.forecast.v7;config,centers,scales=v7.environment();bundle=v7.v5.v4.v3.BUNDLE
    for name,h in ev.read(bundle/'bundle_manifest.json')['file_sha256'].items():assert ev.sha(bundle/name)==h
    torch.set_num_threads(2);seed=ev.read(v7.v5.CFG)['seed']
    models=v7.v5.v4.v3.runtime.load_models(torch,bundle,config,'cpu')
    hashes={};last=None
    for index,(w,frac,label,hidden,ti,channels) in enumerate(all_cases(plan)):
        if index%plan['shards']!=shard:continue
        name=f'forecasts/{w["id"]}_{frac:.1f}_{label}.npz';file=OUT/name
        receipt=file.with_suffix('.receipt.json')
        if file.exists() and receipt.exists():
            r=ev.read(receipt);assert r['sha256']==ev.sha(file) and r['plan']==ev.sha(OUT/'plan.json')
            hashes[name]=r['sha256'];continue
        if file.exists() or receipt.exists():raise FileExistsError(file)
        if last!=w['id']:
            path=COHORT/'windows'/(w['id']+'.npz');assert ev.sha(path)==w['sha256']
            with np.load(path,allow_pickle=False) as f:z=(f['values']-centers)/scales
            last=w['id']
        natural=~np.isfinite(z)&~hidden;visible=~(hidden|natural)
        planes=np.concatenate([np.where(visible,z,0),visible,hidden,natural,np.zeros_like(hidden)],axis=1)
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
            if not np.any(obs<ti[0]) or not np.any(obs>ti[-1]):raise ValueError('Missing interpolation boundary')
            anchors.append(np.interp(ti,obs,z[obs,ch]))
        vp,info=var.predict(z,hidden)
        file.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(file,experts=np.stack(pred),anchor=np.stack(anchors,axis=1),
            target=z[np.ix_(ti,channels)],time=ti,channels=np.array(channels),var=vp[np.ix_(ti,channels)])
        ev.save(receipt,{'sha256':ev.sha(file),'plan':ev.sha(OUT/'plan.json'),'var':info})
        hashes[name]=ev.sha(file)
        print('V18 shard',shard,w['id'],frac,label,flush=True)
    ev.save(OUT/f'shard_{shard}.json',{'plan':ev.sha(OUT/'plan.json'),'files':hashes})


def collect():
    plan=ev.read(OUT/'plan.json');assert plan['bindings']==bindings()
    files={}
    for shard in range(plan['shards']):
        part=ev.read(OUT/f'shard_{shard}.json');assert part['plan']==ev.sha(OUT/'plan.json')
        assert not set(files)&set(part['files']);files.update(part['files'])
    expected={f'forecasts/{w["id"]}_{frac:.1f}_{label}.npz' for w,frac,label,_,_,_ in all_cases(plan)}
    assert set(files)==expected
    for name,h in files.items():assert ev.sha(OUT/name)==h
    ev.save(OUT/'forecast_hashes.json',{'plan':ev.sha(OUT/'plan.json'),'files':files})
    print('V18 collected',len(files),'forecasts')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','infer','collect'])
    p.add_argument('--shard',type=int,default=0);args=p.parse_args()
    {'prepare':prepare,'infer':lambda:infer(args.shard),'collect':collect}[args.stage]()
