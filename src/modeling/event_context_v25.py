"""Develop a bounded, event-aware four-expert correction on exposed stations."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ.setdefault('OMP_NUM_THREADS','2')

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import context_validation_v24 as v24
from evaluate_four_goal_final_v18 import event_f1

v23=v24.v23
ev=v23.ev
ROOT=v23.ROOT
CFG=ROOT/'configs/modeling/event_context_v25.json'
OUT=ROOT/'data/interim/modeling/reports/event_context_v25'
GATE=ev.read(v23.OUT/'frozen_gate.json')['gate']
GCFG=ev.read(v23.CFG)
SCENARIOS=('single','all_hidden')
LOCAL_DIM=10


def bindings():
    return {'script':ev.sha(Path(__file__)),'config':ev.sha(CFG),
        'v23':ev.sha(v23.OUT/'frozen_gate.json'),'v23_script':ev.sha(Path(v23.__file__)),
        'v24_scores':ev.sha(v24.OUT/'scores.json'),'v24_audit':ev.sha(v24.OUT/'verification.json'),
        'v24_features':ev.sha(v24.OUT/'final/feature_hashes.json'),
        'v24_cohort':ev.sha(v24.COHORT/'cohort_freeze.json'),
        'v22_features':ev.sha(v24.v22.OUT/'final/feature_hashes.json'),
        'v21_features':ev.sha(ROOT/'data/interim/modeling/reports/reliability_event_v21/final/feature_hashes.json'),
        'event_metric':ev.sha(ROOT/'src/modeling/evaluate_four_goal_final_v18.py')}


def prepare():
    ev.save(OUT/'plan.json',{'bindings':bindings(),'selection':'Nested station CV on V24 with V21/V22 always in training. '
        'Compare bounded event heads and unchanged V23. Guard nMAE at 1.02 times V23. '
        'Select by event composite on inner folds, freeze on all exposed stations.',
        'objective':'Smooth point error, extrema, soft timing, duration, spread and threshold event F1. '
                    'Full-grid interval F1 and event metrics used for validation.',
        'scope':'V25 fresh stations are reserved for final evaluation. Four frozen neural experts remain active.'})
    print('V25 development plan frozen',flush=True)


def enrich(g):
    x=g['x'].astype(np.float32);base_w=v23.weights(g['features'],GATE,GCFG).astype(np.float32)
    p=x@base_w;lo,hi=g['lo'],g['hi'];n=len(p)
    length=round(2880*g['fraction']);left=(2880-length)//2
    ti=np.arange(left,left+n);pos=np.linspace(-1,1,n,dtype=np.float32)
    local=np.column_stack([np.clip(x-p[:,None],-3,3),np.clip(p-(lo+hi)/2,-3,3),
        np.clip(np.gradient(p)*8,-3,3),np.sin(2*np.pi*ti/96),np.cos(2*np.pi*ti/96),pos]).astype(np.float32)
    dim=len(GATE['mean']);feat=np.clip((g['features'][:dim]-GATE['mean'])/GATE['std'],-5,5).astype(np.float32)
    assert local.shape==(n,LOCAL_DIM)
    return dict(g,x=x,base=p,base_w=base_w,local=local,global_features=feat,
                position=(pos+1)/2, floor=float(g['floor']))


def groups():
    _,centers,scales=ev.forecast.v7.environment();floor=-centers[2]/scales[2]
    for g in v23.groups():
        if g['scenario'] in SCENARIOS:yield enrich(dict(g,floor=floor))
    hashes=ev.read(v24.OUT/'final/feature_hashes.json')['files']
    for w in ev.read(v24.COHORT/'cohort_freeze.json')['windows']:
        path=v24.COHORT/'windows'/(w['id']+'.npz');assert ev.sha(path)==w['sha256']
        with np.load(path,allow_pickle=False) as f:z=(f['values']-centers)/scales
        for frac,scenario,ti,mask in v24.v22.cases(w):
            if scenario not in SCENARIOS:continue
            name=f"features/{w['id']}_{frac:.1f}_{scenario}.npz";path=v24.OUT/'final'/name
            assert ev.sha(path)==hashes[name]
            with np.load(path,allow_pickle=False) as f:
                assert np.array_equal(f['time'],ti);raw=f['x'];feat=f['context']
            x=v24.v.projected(raw,2,np.full(5,floor))[:,v24.v22.COLS].astype(np.float32)
            assert np.allclose(feat,v23.context(z,mask,ti,x),atol=1e-6)
            visible=np.isfinite(z[:,2])&~mask[:,2];lo,hi=np.quantile(z[visible,2],[.1,.9])
            yield enrich({'station':w['station'],'window':w['id'],'fraction':frac,'scenario':scenario,
                'x':x,'y':z[ti,2].astype(np.float32),'features':feat,'lo':float(lo),'hi':float(hi),
                'floor':floor,'version':'v24'})


def pack(gs,cfg):
    n=cfg['sample_points'];items=[]
    for g in gs:
        ok=np.flatnonzero(np.isfinite(g['y']))
        if len(ok)<48:raise ValueError('Insufficient target support')
        uniform=ok[np.linspace(0,len(ok)-1,n,dtype=int)]
        x=g['x'][ok];y=g['y'][ok]
        extra=np.r_[ok[y.argmin()],ok[y.argmax()],ok[x.argmin(axis=0)],ok[x.argmax(axis=0)]]
        ix=np.r_[uniform,extra]
        items.append((g['x'][ix],g['local'][ix],g['global_features'],g['base_w'],g['y'][uniform],
                      g['position'][uniform], [g['lo'],g['hi']], [float(y.min()),float(y.max())],g['floor']))
    return tuple(torch.tensor(np.array(a),dtype=torch.float32) for a in zip(*items))


class Head(torch.nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.global_w=torch.nn.Parameter(torch.zeros(dim,5))
        self.local_w=torch.nn.Parameter(torch.zeros(LOCAL_DIM,5))
        self.bias=torch.nn.Parameter(torch.zeros(5))
        self.tail_w=torch.nn.Parameter(torch.zeros(dim,3))
        self.tail_bias=torch.nn.Parameter(torch.zeros(3))

    def forward(self,x,local,global_f,base_w,bounds,floor,cfg):
        low=torch.tensor([0]+[GCFG['neural_floor']]*4,dtype=x.dtype,device=x.device)
        prior=((base_w-low)/(1-low.sum())).clamp_min(1e-8)
        delta=cfg['logit_limit']*torch.tanh((global_f@self.global_w+self.bias)[:,None,:]+local@self.local_w)
        w=low+(1-low.sum())*torch.softmax(prior.log()[:,None,:]+delta,dim=2)
        p=(x*w).sum(dim=2)
        mid=(x*base_w[:,None,:]).sum(dim=2).median(dim=1).values[:,None]
        a,b,c=torch.tanh(global_f@self.tail_w+self.tail_bias).unbind(dim=1)
        q=p+cfg['scale_limit']*a[:,None]*(p-mid)
        q=q+cfg['tail_limit']*b[:,None]*torch.relu(p-bounds[:,1,None])
        q=q-cfg['tail_limit']*c[:,None]*torch.relu(bounds[:,0,None]-p)
        q=torch.maximum(torch.minimum(q,p+cfg['correction_limit']),p-cfg['correction_limit'])
        return torch.maximum(q,floor[:,None])


def fit(gs,event_weight,reg,cfg):
    torch.set_num_threads(2);torch.manual_seed(cfg['seed'])
    tensors=pack(gs,cfg);x,local,glob,bw,y,pos,bounds,ext,floor=tensors
    counts=defaultdict(int)
    for g in gs:counts[g['station'],g['scenario']]+=1
    sw=torch.tensor([(.75 if g['scenario']=='single' else .25)/counts[g['station'],g['scenario']]
                     for g in gs],dtype=torch.float32);sw=sw/sw.sum()
    model=Head(glob.shape[1]);opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'])
    n=cfg['sample_points'];eps=cfg['smooth_epsilon'];tau=cfg['threshold_temperature']
    smooth=lambda z:torch.sqrt(z*z+eps*eps)-eps
    for _ in range(cfg['epochs']):
        opt.zero_grad();q=model(x,local,glob,bw,bounds,floor,cfg);p=q[:,:n]
        point=smooth(p-y).mean(dim=1)
        peak=(smooth(q.min(dim=1).values-ext[:,0])+smooth(q.max(dim=1).values-ext[:,1]))/2
        timing=0.;duration=0.;f1=0.
        for sign,bound in ((1,bounds[:,1]),(-1,bounds[:,0])):
            pp=torch.sigmoid(sign*(p-bound[:,None])/tau)
            yy=(sign*(y-bound[:,None])>0).float()
            f1=f1+(1-(2*(pp*yy).sum(dim=1)+1)/(pp.sum(dim=1)+yy.sum(dim=1)+1))/2
            duration=duration+smooth(pp.mean(dim=1)-yy.mean(dim=1))/2
            pa=torch.softmax(sign*p/cfg['time_temperature'],dim=1)
            ya=torch.softmax(sign*y/cfg['time_temperature'],dim=1)
            timing=timing+smooth(((pa-ya)*pos).sum(dim=1))/2
        spread=smooth(p.std(dim=1,unbiased=False)-y.std(dim=1,unbiased=False))
        loss=((point+.05*peak+.02*timing+.02*duration+.02*spread+event_weight*f1)*sw).sum()
        loss=loss+reg*sum((p*p).sum() for p in model.parameters())/8
        loss.backward();opt.step()
    return {k:v.detach().numpy().tolist() for k,v in model.state_dict().items()}


def predict(g,state,cfg):
    if state is None:return g['base'].astype(float)
    model=Head(len(g['global_features']))
    model.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in state.items()})
    with torch.inference_mode():
        args=[torch.tensor(a,dtype=torch.float32)[None] for a in
              (g['x'],g['local'],g['global_features'],g['base_w'],[g['lo'],g['hi']],g['floor'])]
        return model(*args,cfg)[0].numpy().astype(float)


def measure(g,p):
    y=g['y'];ok=np.isfinite(y)&np.isfinite(p);a=p[ok];b=y[ok];ix=np.flatnonzero(ok);n=len(y)
    point=float(np.abs(a-b).mean())
    peak=(abs(a.max()-b.max())+abs(a.min()-b.min()))/2
    timing=(abs(int(ix[a.argmax()])-int(ix[b.argmax()]))+abs(int(ix[a.argmin()])-int(ix[b.argmin()])))/(2*n)
    spread=abs(a.std()-b.std())
    f=[event_f1(p,y,g['hi'],True),event_f1(p,y,g['lo'],False)]
    event=1-np.mean([1. if v is None else v for v in f])
    objective=point+.05*peak+.02*timing+.02*spread+.1*event
    return point,float(objective)


def score(gs,state,cfg):
    by=defaultdict(list)
    for g in gs:by[g['station'],g['scenario']].append(measure(g,predict(g,state,cfg)))
    ids={s for s,_ in by}
    return {s:(.75*np.mean(by[s,'single'],axis=0)+.25*np.mean(by[s,'all_hidden'],axis=0)).tolist() for s in ids}


def choose(scores):
    means=[np.mean(list(x.values()),axis=0) for x in scores]
    valid=[i for i,x in enumerate(means) if x[0]<=1.02*means[0][0]]
    return min(valid,key=lambda i:(means[i][1],i))


def train():
    assert ev.read(OUT/'plan.json')['bindings']==bindings()
    cfg=ev.read(CFG);gs=list(groups())
    dev=[g for g in gs if g['version']!='v24'];val=[g for g in gs if g['version']=='v24']
    ids=sorted({g['station'] for g in val});options=[None,*cfg['options']]
    outer=v23.folds(ids,cfg['outer_folds'],cfg['seed']);results=[]
    fit_on=lambda data,opt:None if opt is None else fit(data,*opt,cfg)
    subset=lambda data,ids:[g for g in data if g['station'] in ids]
    for k,held in enumerate(outer):
        path=OUT/f'fold_{k}.json'
        if path.exists():
            r=ev.read(path);assert r['plan']==ev.sha(OUT/'plan.json');results.append(r);continue
        train_ids=set(ids)-held;inner=v23.folds(train_ids,cfg['inner_folds'],cfg['seed']+k+1)
        inner_scores=[{} for _ in options]
        for test in inner:
            tr=dev+subset(val,train_ids-test);te=subset(val,test)
            for i,opt in enumerate(options):inner_scores[i].update(score(te,fit_on(tr,opt),cfg))
        selected=choose(inner_scores);outer_scores=[]
        for opt in options:
            state=fit_on(dev+subset(val,train_ids),opt)
            outer_scores.append(score(subset(val,held),state,cfg))
        result={'plan':ev.sha(OUT/'plan.json'),'held':sorted(held),'training':sorted(train_ids),
                'inner_scores':inner_scores,'selected':selected,'outer_scores':outer_scores}
        ev.save(path,result);results.append(result);print('V25 fold',k,'selected',options[selected],flush=True)
    pooled=[{s:v for f in results for s,v in f['outer_scores'][i].items()} for i in range(len(options))]
    best=choose(pooled);state=fit_on(gs,options[best])
    nested={s:v for f in results for s,v in f['outer_scores'][f['selected']].items()}
    ev.save(OUT/'frozen_head.json',{'plan':ev.sha(OUT/'plan.json'),'option':options[best],'state':state,
        'validation_stations':ids,'training_stations':sorted({g['station'] for g in gs}),
        'pooled':pooled,'nested':nested,'folds':[ev.sha(OUT/f'fold_{k}.json') for k in range(len(outer))]})
    print('V25 head frozen',options[best],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','train'])
    {'prepare':prepare,'train':train}[p.parse_args().stage]()
