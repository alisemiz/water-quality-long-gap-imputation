"""Four-expert fusion with a seasonal VAR component, trained on development only."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')

import argparse
from pathlib import Path

import numpy as np

import four_goal_fusion_v15 as fusion
import build_var_baseline_v15 as var

ev=fusion.ev
OUT=ev.ROOT/'data/interim/modeling/reports/statistical_hybrid_v15b'
COMPONENTS=('interpolation','daily_median','seasonal_var',*fusion.EXPERTS)


def bindings():
    return {'script':ev.sha(Path(__file__)),'fusion':ev.sha(Path(fusion.__file__)),
            'config':ev.sha(fusion.CFG),'var_scores':ev.sha(var.OUT/'scores.json'),
            'forecasts':ev.sha(ev.OUT/'forecast_hashes.json')}


def prepare():
    ev.save(OUT/'plan.json',{'bindings':bindings(),'components':COMPONENTS,
        'scope':'Post-development exploratory extension. Compare four-expert plus VAR with '
                'a statistical-only fusion. Both are evaluated on station holdouts.'})
    print('V15b plan frozen')


def dev_groups():
    groups=fusion.dev_groups()
    receipts={r['file']:r['sha256'] for r in ev.read(var.OUT/'scores.json')['receipts']}
    for g in groups:
        label=f'single_{g["channel"]}' if g['scenario']=='single' else 'all_hidden'
        name=f'forecasts/{g["window"]}_{g["fraction"]:.1f}_{label}.npz'
        assert ev.sha(var.OUT/name)==receipts[name]
        with np.load(var.OUT/name,allow_pickle=False) as f:p=f['prediction']
        j=0 if g['scenario']=='single' else g['channel']
        g['x']=np.column_stack([g['x'][:,:2],p[:,j],g['x'][:,2:]])
    return groups


def fit(groups,networks=True):
    cfg=ev.read(fusion.CFG);d=7 if networks else 3
    x=np.concatenate([g['x'][g['valid'],:d] for g in groups])
    y=np.concatenate([g['y'][g['valid']] for g in groups])
    counts={s:sum(g['station']==s for g in groups) for s in {g['station'] for g in groups}}
    mass=np.concatenate([np.full(int(g['valid'].sum()),1/(len(counts)*counts[g['station']]*g['valid'].sum()))
                         for g in groups])
    y=y-x[:,1];x=x-x[:,1:2]
    prior=np.full(d,1/d);lower=np.zeros(d)
    if networks:lower[3:]=cfg['minimum_expert_weight']
    w=prior.copy()
    for iteration in range(1,cfg['maximum_irls_iterations']+1):
        robust=mass/np.maximum(cfg['huber_delta'],np.abs(x@w-y))
        gram=x.T@(robust[:,None]*x)+2*cfg['ridge_penalty']*np.eye(d)
        rhs=x.T@(robust*y)+2*cfg['ridge_penalty']*prior
        new=fusion.quadratic(gram,rhs,lower);change=float(np.max(np.abs(new-w)));w=new
        if change<cfg['weight_tolerance']:break
    full=np.zeros(7);full[:d]=w
    return full,{'iterations':iteration,'last_change':change,'converged':change<cfg['weight_tolerance']}


def run():
    assert ev.read(OUT/'plan.json')['bindings']==bindings()
    groups=dev_groups();stations=sorted({g['station'] for g in groups})
    _,centers,scales=ev.forecast.v7.environment();floor=-centers/scales
    folds=[];rows=[];frozen={}
    for ch in range(5):
        for scenario in ('single','all_hidden'):
            gs=[g for g in groups if g['channel']==ch and g['scenario']==scenario]
            for held in [*stations,None]:
                train=[g for g in gs if g['station']!=held]
                fitted={k:fit(train,flag) for k,flag in [('four_plus_var',True),('statistical_only',False)]}
                weights={k:v[0] for k,v in fitted.items()}
                folds.append({'heldout':held,'channel':ch,'scenario':scenario,
                    'training_stations':sorted({g['station'] for g in train}),
                    'weights':{k:v.tolist() for k,v in weights.items()},
                    'optimization':{k:v[1] for k,v in fitted.items()}})
                if held is None:
                    frozen[f'{ch}|{scenario}']={k:v.tolist() for k,v in weights.items()};continue
                for g in (g for g in gs if g['station']==held):
                    for method,w in weights.items():
                        met=ev.metric(ev.project(g['x']@w,ch,floor),g['y'],g['lo'],g['hi'],scales[ch])
                        rows.append({'station':held,'window':g['window'],'fraction':g['fraction'],
                            'channel':ev.CODES[ch],'scenario':scenario,'method':method,**met})
            print('V15b fit',ch,scenario,flush=True)
    ev.save(OUT/'frozen_weights.json',{'plan_sha256':ev.sha(OUT/'plan.json'),
        'components':COMPONENTS,'weights':frozen,'training_stations':stations})
    ev.save(OUT/'scores.json',{'plan_sha256':ev.sha(OUT/'plan.json'),'folds':folds,'rows':rows,
        'summary':fusion.summarize(rows),'scope':'Exploratory station holdouts on V13.'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run'])
    {'prepare':prepare,'run':run}[p.parse_args().stage]()
