"""Select a bounded event correction using exposed stations only."""
import argparse
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np

import event_context_v25 as a
from evaluate_four_goal_final_v18 import event_f1

ev=a.ev
ROOT=a.ROOT
CFG=ROOT/'configs/modeling/event_context_v25b.json'
OUT=ROOT/'data/interim/modeling/reports/event_context_v25b'


def bindings():
    return {'script':ev.sha(Path(__file__)),'config':ev.sha(CFG),'v25a_script':ev.sha(Path(a.__file__)),
            'v25a_head':ev.sha(a.OUT/'frozen_head.json'),'v25a_plan':ev.sha(a.OUT/'plan.json'),
            'v23_gate':ev.sha(a.v23.OUT/'frozen_gate.json'),'v24_scores':ev.sha(a.v24.OUT/'scores.json'),
            'v24_features':ev.sha(a.v24.OUT/'final/feature_hashes.json')}


def options(cfg):
    yield {'tilt':0.,'scale':1.,'adaptive':0.}
    for scale in cfg['scales']:yield {'tilt':0.,'scale':scale,'adaptive':0.}
    for strength in cfg['adaptive_strength']:yield {'tilt':0.,'scale':1.,'adaptive':strength}
    for tilt,strength in itertools.product(cfg['tilts'],[0.,*cfg['adaptive_strength']]):
        yield {'tilt':tilt,'scale':1.,'adaptive':strength}


def predict(g,opt,cfg):
    x=g['x'].astype(float);w=g['base_w'].astype(float);base=x@w
    p=base.copy();lo,hi=g['lo'],g['hi']
    if opt['tilt']:
        tau=cfg['tail_temperature']
        sigmoid=lambda z:1/(1+np.exp(-np.clip(z,-40,40)))
        event=sigmoid((base-hi)/tau)-sigmoid((lo-base)/tau)
        logits=np.log(np.maximum(w,1e-12))[None,:]+opt['tilt']*event[:,None]*np.clip(x-base[:,None],-2,2)
        prob=np.exp(logits-logits.max(axis=1,keepdims=True));prob/=prob.sum(axis=1,keepdims=True)
        floor=np.array([0]+[a.GCFG['neural_floor']]*4)
        prob=floor+(1-floor.sum())*prob
        p=(x*prob).sum(axis=1)
    mid=float(np.median(p));gain=opt['scale']
    if opt['adaptive']:
        q10,q90=np.quantile(p,[.1,.9])
        ratio=np.clip((hi-lo)/max(q90-q10,1e-6),*cfg['scale_limits'])
        gain*=1+opt['adaptive']*(ratio-1)
    p=mid+gain*(p-mid)
    p=np.clip(p,base-cfg['correction_limit'],base+cfg['correction_limit'])
    return np.maximum(p,g['floor'])


def metrics(g,p):
    y=g['y'];ok=np.isfinite(y);ix=np.flatnonzero(ok);u=p[ok];v=y[ok];n=len(y)
    point=float(np.abs(u-v).mean())
    peak=(abs(u.max()-v.max())+abs(u.min()-v.min()))/2
    timing=(abs(int(ix[u.argmax()])-int(ix[v.argmax()]))+abs(int(ix[u.argmin()])-int(ix[v.argmin()])))/(2*n)
    spread=abs(u.std()-v.std())
    def longest(mask):
        edges=np.diff(np.r_[False,mask,False].astype(int))
        starts=np.flatnonzero(edges==1);ends=np.flatnonzero(edges==-1)
        return int((ends-starts).max()) if len(starts) else 0
    duration=(abs(longest(ok&(p>g['hi']))-longest(ok&(y>g['hi'])))+
              abs(longest(ok&(p<g['lo']))-longest(ok&(y<g['lo']))))/(2*n)
    f=[event_f1(p,y,g['hi'],True),event_f1(p,y,g['lo'],False)]
    event=1-np.mean([1. if z is None else z for z in f])
    return point,float(point+.05*peak+.02*timing+.02*duration+.02*spread+.1*event)


def prepare():
    ev.save(OUT/'plan.json',{'bindings':bindings(),'options':list(options(ev.read(CFG))),
        'selection':'Select bounded correction with station-balanced event composite, subject to <=2% nMAE degradation '
                    'against V23. Nested station CV on V24. V21/V22 are already used to fit the V23 gate.',
        'scope':'V25a failed its development guard. V25b is a single limited alternative before fresh evaluation.'})
    print('V25b plan frozen',flush=True)


def choose(scores,cfg):
    means=[np.mean(list(s.values()),axis=0) for s in scores]
    good=[i for i,s in enumerate(means) if s[0]<=cfg['point_guard']*means[0][0]]
    return min(good,key=lambda i:(means[i][1],i))


def train():
    plan=ev.read(OUT/'plan.json');assert plan['bindings']==bindings()
    cfg=ev.read(CFG);opts=list(options(cfg))
    gs=[g for g in a.groups() if g['version']=='v24']
    ids=sorted({g['station'] for g in gs})
    bank=[defaultdict(list) for _ in opts]
    for g in gs:
        for i,opt in enumerate(opts):
            bank[i][g['station'],g['scenario']].append(metrics(g,predict(g,opt,cfg)))
    scores=[]
    for candidate in bank:
        scores.append({s:(.75*np.mean(candidate[s,'single'],axis=0)+
                            .25*np.mean(candidate[s,'all_hidden'],axis=0)).tolist() for s in ids})
    outer=a.v23.folds(ids,cfg['outer_folds'],cfg['seed']);folds=[]
    for k,held in enumerate(outer):
        train=set(ids)-held;inner=a.v23.folds(train,cfg['inner_folds'],cfg['seed']+k+1)
        # The grid has no fitted coefficients. Inner validation pools station scores only.
        pooled=[{s:v for test in inner for s,v in sc.items() if s in test} for sc in scores]
        best=choose(pooled,cfg)
        folds.append({'held':sorted(held),'training':sorted(train),'selected':best,
                      'scores':{s:scores[best][s] for s in held}})
    best=choose(scores,cfg)
    nested={s:v for f in folds for s,v in f['scores'].items()}
    ev.save(OUT/'frozen_correction.json',{'plan':ev.sha(OUT/'plan.json'),'options':opts,'scores':scores,
        'folds':folds,'selected':best,'correction':opts[best],'nested':nested,'stations':ids,
        'scope':'No V25 station labels used. Grid selection on V24 is exploratory.'})
    print('V25b correction frozen',opts[best],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','train'])
    {'prepare':prepare,'train':train}[p.parse_args().stage]()
