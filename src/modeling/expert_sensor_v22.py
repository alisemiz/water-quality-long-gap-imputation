"""Select a fixed VAR/four-expert blend and test matched sensor ablations on fresh stations."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ.setdefault('OMP_NUM_THREADS','2')

import argparse
import itertools
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

import reliability_event_hybrid_v21 as prior

ev=prior.ev
v=prior.v
ROOT=prior.ROOT
CFG=ROOT/'configs/modeling/expert_sensor_v22.json'
OUT=ROOT/'data/interim/modeling/reports/expert_sensor_v22'
COHORT=ROOT/'data/interim/modeling/reports/four_goal_stations_v22'
COMPONENTS=('seasonal_var',*v.fusion.EXPERTS)
SCENARIOS={'single':(2,), 'hide_temperature':(2,0), 'hide_conductivity':(2,1),
           'hide_ph':(2,3), 'hide_turbidity':(2,4), 'all_hidden':(0,1,2,3,4)}
COLS=(0,3,4,5,6)


def bindings():
    return {'script':ev.sha(Path(__file__)), 'config':ev.sha(CFG),
            'feature_script':ev.sha(Path(v.__file__)), 'prior_script':ev.sha(Path(prior.__file__)),
            'var':ev.sha(Path(v.var.__file__)), 'metric':ev.sha(ROOT/'src/modeling/evaluate_four_goal_final_v18.py'),
            'dev_features':ev.sha(prior.OUT/'final/feature_hashes.json'),
            'dev_scores':ev.sha(prior.OUT/'final_scores.json'),
            'dev_verification':ev.sha(prior.OUT/'verification.json'),
            'dev_cohort':ev.sha(ROOT/'data/interim/modeling/reports/four_goal_stations_v21_combined/cohort_freeze.json'),
            'report':ev.sha(ROOT/'src/modeling/report_expert_sensor_v22.py'),
            'bundle':ev.sha(ev.forecast.v7.v5.v4.v3.BUNDLE/'bundle_manifest.json')}


def prepare():
    ev.save(OUT/'dev_plan.json', {'bindings':bindings(), 'components':COMPONENTS, 'scenarios':SCENARIOS,
        'primary':'Single oxygen nMAE, selected blend versus seasonal VAR, station-balanced.',
        'sensor':'Hide each auxiliary channel over the identical oxygen gap. Positive hidden-minus-visible nMAE favors visibility.',
        'selection':'V21 exposed stations only. Fixed weights selected by station-balanced point, extrema, timing and spread loss. '
                    'Separate full-four candidate has a positive minimum weight for every neural expert.'})
    print('V22 development protocol frozen',flush=True)


def candidates(cfg):
    n=cfg['simplex_steps'];floor=cfg['full_expert_floor']
    for counts in itertools.product(range(n+1),repeat=5):
        if sum(counts)!=n:continue
        w=np.array(counts,dtype=float)/n
        yield 'sparse',w
        full=(1-4*floor)*w;full[1:]+=floor
        yield 'full_four',full


def dev_groups():
    cohort=ROOT/'data/interim/modeling/reports/four_goal_stations_v21_combined'
    hashes=ev.read(prior.OUT/'final/feature_hashes.json')['files']
    _,centers,scales=ev.forecast.v7.environment();floor=-centers/scales
    for w in ev.read(cohort/'cohort_freeze.json')['windows']:
        source=cohort/'windows'/(w['id']+'.npz');assert ev.sha(source)==w['sha256']
        with np.load(source,allow_pickle=False) as f:z=(f['values']-centers)/scales
        for frac in ev.read(CFG)['fractions']:
            for scenario in ('single','all_hidden'):
                name=f"features/{w['id']}_{frac:.1f}_{scenario}.npz"
                path=prior.OUT/'final'/name;assert ev.sha(path)==hashes[name]
                with np.load(path,allow_pickle=False) as f:
                    j=list(f['channels']).index(2);ti=f['time'];x=f['x'][:,j,:];y=f['y'][:,j]
                visible=np.isfinite(z[:,2]);visible[ti]=False
                assert np.allclose(y,z[ti,2],equal_nan=True)
                yield w['station'],scenario,frac,v.projected(x[:,COLS],2,floor),y


def losses(x,y,weights,cfg):
    ok=np.isfinite(y);a=x[ok]@weights.T;b=y[ok]
    assert len(b)>=48 and np.isfinite(a).all()
    point=np.abs(a-b[:,None]).mean(axis=0)
    extrema=(np.abs(a.max(axis=0)-b.max())+np.abs(a.min(axis=0)-b.min()))/2
    ix=np.flatnonzero(ok)
    timing=(np.abs(ix[a.argmax(axis=0)]-ix[b.argmax()])+np.abs(ix[a.argmin(axis=0)]-ix[b.argmin()]))/(2*len(y))
    spread=np.abs(a.std(axis=0)-b.std())
    return np.stack([point,point+cfg['peak_dip_weight']*extrema+cfg['timing_weight']*timing+
                     cfg['spread_weight']*spread],axis=1)


def fit():
    plan=ev.read(OUT/'dev_plan.json');assert plan['bindings']==bindings()
    cfg=ev.read(CFG);bank=list(candidates(cfg));ws=np.stack([w for _,w in bank])
    by=defaultdict(list)
    for station,scenario,frac,x,y in dev_groups():
        by[station].append(losses(x,y,ws,cfg))
    station_scores={s:np.mean(a,axis=0) for s,a in by.items()}
    def choose(keep,kind=None):
        avg=np.mean([station_scores[s][:,1] for s in keep],axis=0)
        inds=[i for i,(k,_) in enumerate(bank) if kind is None or k==kind]
        return min(inds,key=lambda i:(round(float(avg[i]),12),int(np.count_nonzero(ws[i,1:])),
                                      -float(ws[i,0]),i))
    ids=sorted(station_scores);assert len(ids)>=2
    selected={k:choose(ids,k) for k in ('sparse','full_four')}
    folds=[]
    for held in ids:
        for kind in selected:
            i=choose([s for s in ids if s!=held],kind)
            folds.append({'heldout':held,'kind':kind,'weights':ws[i].tolist(),
                          'nmae':float(station_scores[held][i,0]),'objective':float(station_scores[held][i,1])})
    result={'plan':ev.sha(OUT/'dev_plan.json'),'stations':ids,'components':COMPONENTS,
            'weights':{k:ws[i].tolist() for k,i in selected.items()},'folds':folds,
            'candidates':[{'kind':k,'weights':w.tolist(),
                'station_scores':{s:station_scores[s][i].tolist() for s in ids}}
                for i,(k,w) in enumerate(bank)]}
    ev.save(OUT/'frozen_weights.json',result)
    print('V22 weights frozen',result['weights'],flush=True)


def freeze_final():
    assert ev.read(OUT/'dev_plan.json')['bindings']==bindings()
    c=ev.read(COHORT/'cohort_freeze.json');cfg=ev.read(CFG)
    stations={w['station'] for w in c['windows']}
    dev=set(ev.read(OUT/'frozen_weights.json')['stations'])
    old=set(ev.read(prior.OUT/'final_plan.json')['stations'])
    old.update(w['station'] for version in ('v14f','v20') for w in
               ev.read(ROOT/f'data/interim/modeling/reports/four_goal_stations_{version}/cohort_freeze.json')['windows'])
    assert stations and not stations&(dev|old)
    ev.save(OUT/'final_plan.json',{'bindings':bindings(),'weights':ev.sha(OUT/'frozen_weights.json'),
        'cohort':ev.sha(COHORT/'cohort_freeze.json'),'stations':sorted(stations),'scenarios':SCENARIOS,
        'adequate':len(stations)>=cfg['minimum_stations'] and len(c['huc2_regions'])>=cfg['minimum_huc2_goal'],
        'scope':'All scenarios share the same oxygen masks and frozen weights. New station evaluation only.'})
    print('V22 final frozen',len(stations),flush=True)


def check_final():
    p=ev.read(OUT/'final_plan.json')
    assert p['bindings']==bindings() and p['weights']==ev.sha(OUT/'frozen_weights.json')
    assert p['cohort']==ev.sha(COHORT/'cohort_freeze.json')
    return p


def cases(w):
    n=w['days']*96
    for frac in ev.read(CFG)['fractions']:
        length=round(n*frac);left=(n-length)//2;ti=np.arange(left,left+length)
        for scenario,channels in SCENARIOS.items():
            mask=np.zeros((n,5),bool);mask[np.ix_(ti,channels)]=True
            yield frac,scenario,ti,mask


def infer(shard):
    plan=check_final();cfg=ev.read(CFG);assert 0<=shard<cfg['shards']
    models,centers,scales=v.load_models();files={}
    for wi,w in enumerate(ev.read(COHORT/'cohort_freeze.json')['windows']):
        if wi%cfg['shards']!=shard:continue
        source=COHORT/'windows'/(w['id']+'.npz');assert ev.sha(source)==w['sha256']
        with np.load(source,allow_pickle=False) as f:z=(f['values']-centers)/scales
        for frac,scenario,ti,mask in cases(w):
            name=f"features/{w['id']}_{frac:.1f}_{scenario}.npz";path=OUT/'final'/name
            receipt=path.with_suffix('.receipt.json')
            if path.exists() and receipt.exists():
                r=ev.read(receipt);assert r['sha256']==ev.sha(path) and r['plan']==ev.sha(OUT/'final_plan.json')
                files[name]=r['sha256'];continue
            if path.exists() or receipt.exists():raise FileExistsError(path)
            experts=v.neural(models,z,mask,ti,[2])
            x,info=v.design(z,mask,ti,[2],experts)
            path.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(path,x=x[:,0,:],time=ti)
            ev.save(receipt,{'sha256':ev.sha(path),'plan':ev.sha(OUT/'final_plan.json'),'var':info})
            files[name]=ev.sha(path)
            print('V22 inference',shard,w['id'],frac,scenario,flush=True)
    ev.save(OUT/'final'/f'shard_{shard}.json',{'plan':ev.sha(OUT/'final_plan.json'),'files':files})


def collect():
    check_final();files={};cfg=ev.read(CFG)
    for i in range(cfg['shards']):
        part=ev.read(OUT/'final'/f'shard_{i}.json')
        assert part['plan']==ev.sha(OUT/'final_plan.json') and not set(files)&set(part['files'])
        files.update(part['files'])
    expected={f"features/{w['id']}_{frac:.1f}_{scenario}.npz"
              for w in ev.read(COHORT/'cohort_freeze.json')['windows'] for frac,scenario,_,_ in cases(w)}
    assert set(files)==expected
    for name,h in files.items():assert ev.sha(OUT/'final'/name)==h
    ev.save(OUT/'final/feature_hashes.json',{'plan':ev.sha(OUT/'final_plan.json'),'files':files})
    print('V22 collected',len(files),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','fit','freeze-final','infer','collect','evaluate','report'])
    parser.add_argument('--shard',type=int,default=0)
    args=parser.parse_args()
    if args.stage in ('evaluate','report'):
        import report_expert_sensor_v22 as report
        {'evaluate':report.evaluate,'report':report.run}[args.stage]()
    else:
        {'prepare':prepare,'fit':fit,'freeze-final':freeze_final,'infer':lambda:infer(args.shard),
         'collect':collect}[args.stage]()
