"""Marginal neural contribution in the VAR-augmented four-expert hybrid."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')

import argparse
from pathlib import Path

import numpy as np
import statistical_hybrid_v15b as hybrid

ev=hybrid.ev
OUT=ev.ROOT/'data/interim/modeling/reports/hybrid_ablation_v15c'


def bindings():
    return {'script':ev.sha(Path(__file__)),'hybrid_script':ev.sha(Path(hybrid.__file__)),
            'hybrid_weights':ev.sha(hybrid.OUT/'frozen_weights.json')}


def prepare():
    ev.save(OUT/'plan.json',{'bindings':bindings(),
        'scope':'Drop one neural expert at a time, refit remaining weights on the same development folds.'})
    print('Hybrid ablation plan frozen')


def fit(groups,drop):
    cfg=ev.read(hybrid.fusion.CFG);cols=[i for i in range(7) if i!=drop]
    x=np.concatenate([g['x'][g['valid']][:,cols] for g in groups])
    y=np.concatenate([g['y'][g['valid']] for g in groups])
    counts={s:sum(g['station']==s for g in groups) for s in {g['station'] for g in groups}}
    mass=np.concatenate([np.full(int(g['valid'].sum()),1/(len(counts)*counts[g['station']]*g['valid'].sum()))
                         for g in groups])
    y=y-x[:,1];x=x-x[:,1:2];d=len(cols);prior=np.full(d,1/d)
    lower=np.array([cfg['minimum_expert_weight'] if col>=3 else 0 for col in cols])
    w=prior.copy()
    for iteration in range(1,cfg['maximum_irls_iterations']+1):
        robust=mass/np.maximum(cfg['huber_delta'],np.abs(x@w-y))
        gram=x.T@(robust[:,None]*x)+2*cfg['ridge_penalty']*np.eye(d)
        rhs=x.T@(robust*y)+2*cfg['ridge_penalty']*prior
        new=hybrid.fusion.quadratic(gram,rhs,lower);change=float(np.max(np.abs(new-w)));w=new
        if change<cfg['weight_tolerance']:break
    full=np.zeros(7);full[cols]=w
    return full,{'iterations':iteration,'last_change':change,'converged':change<cfg['weight_tolerance']}


def run():
    assert ev.read(OUT/'plan.json')['bindings']==bindings()
    groups=hybrid.dev_groups();stations=sorted({g['station'] for g in groups})
    _,centers,scales=ev.forecast.v7.environment();floor=-centers/scales
    folds=[];rows=[];frozen={}
    for ch in range(5):
        for scenario in ('single','all_hidden'):
            gs=[g for g in groups if g['channel']==ch and g['scenario']==scenario]
            for held in [*stations,None]:
                train=[g for g in gs if g['station']!=held];weights={};info={}
                for drop in range(3,7):
                    w,stat=fit(train,drop);key='without_'+hybrid.COMPONENTS[drop]
                    weights[key]=w.tolist();info[key]=stat
                folds.append({'heldout':held,'training_stations':sorted({g['station'] for g in train}),
                    'channel':ch,'scenario':scenario,'weights':weights,'optimization':info})
                if held is None:frozen[f'{ch}|{scenario}']=weights;continue
                for g in (g for g in gs if g['station']==held):
                    for method,w in weights.items():
                        met=ev.metric(ev.project(g['x']@np.array(w),ch,floor),g['y'],g['lo'],g['hi'],scales[ch])
                        rows.append({'station':held,'window':g['window'],'fraction':g['fraction'],
                            'channel':ev.CODES[ch],'scenario':scenario,'method':method,**met})
            print('V15c',ch,scenario,flush=True)
    ev.save(OUT/'frozen_weights.json',{'plan_sha256':ev.sha(OUT/'plan.json'),'weights':frozen})
    ev.save(OUT/'scores.json',{'plan_sha256':ev.sha(OUT/'plan.json'),'folds':folds,'rows':rows,
        'summary':hybrid.fusion.summarize(rows)})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run'])
    {'prepare':prepare,'run':run}[p.parse_args().stage]()
