"""Develop a context-conditioned four-expert blend on exposed V21/V22 data."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ.setdefault('OMP_NUM_THREADS','2')

import argparse
import hashlib
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import expert_sensor_v22 as v22

ev=v22.ev
ROOT=v22.ROOT
CFG=ROOT/'configs/modeling/context_expert_v23.json'
OUT=ROOT/'data/interim/modeling/reports/context_expert_v23'
NAMES=('seasonal_var','anchor_tcn','anchor_v','anchor_bigru','anchor_patch_transformer')
BASIC=9
FEATURE_NAMES=('gap_fraction','oxygen_visible','oxygen_std','oxygen_flank_delta','oxygen_daily_std',
               'disagree_tcn','disagree_v','disagree_bigru','disagree_transformer',
               'visible_temperature','visible_conductivity','visible_ph','visible_turbidity',
               'corr_temperature','corr_conductivity','corr_ph','corr_turbidity',
               'shift_temperature','shift_conductivity','shift_ph','shift_turbidity')
AUX=(0,1,3,4)


def context(z,mask,ti,x):
    """Features use only visible observations, masks and model predictions."""
    visible=np.where(mask,np.nan,z)
    oxygen=visible[:,2];ok=np.isfinite(oxygen)
    if ok.sum()<48:raise ValueError('Insufficient visible oxygen')
    left=oxygen[max(0,int(ti[0])-96):int(ti[0])]
    right=oxygen[int(ti[-1])+1:int(ti[-1])+97]
    median=lambda a:float(np.nanmedian(a)) if np.isfinite(a).any() else 0.
    slots=np.arange(len(z))%96
    daily=[median(oxygen[slots==s]) for s in range(96)]
    values=[len(ti)/len(z),float(ok.mean()),float(np.nanstd(oxygen)),median(right)-median(left),
            float(np.std(daily)),*np.mean(np.abs(x[:,1:]-x[:,[0]]),axis=0).tolist()]
    availability=[];correlations=[];shifts=[]
    for ch in AUX:
        aux=visible[:,ch];gap=aux[ti];both=np.isfinite(aux)&ok
        availability.append(float(np.isfinite(gap).mean()))
        if both.sum()>=48 and min(np.std(aux[both]),np.std(oxygen[both]))>1e-8:
            correlations.append(float(np.corrcoef(aux[both],oxygen[both])[0,1]))
        else:correlations.append(0.)
        shifts.append(median(gap)-median(aux) if np.isfinite(gap).any() else 0.)
    out=np.array([*values,*availability,*correlations,*shifts],dtype=np.float32)
    assert len(out)==len(FEATURE_NAMES) and np.isfinite(out).all()
    return out


def bindings():
    return {'script':ev.sha(Path(__file__)),'config':ev.sha(CFG),
            'v22_model':ev.sha(Path(v22.__file__)),'v22_report':ev.sha(ROOT/'src/modeling/report_expert_sensor_v22.py'),
            'v21_features':ev.sha(ROOT/'data/interim/modeling/reports/reliability_event_v21/final/feature_hashes.json'),
            'v22_features':ev.sha(v22.OUT/'final/feature_hashes.json'),
            'v22_scores':ev.sha(v22.OUT/'scores.json'),'v22_audit':ev.sha(v22.OUT/'independent_audit.json'),
            'v22_weights':ev.sha(v22.OUT/'frozen_weights.json'),
            'v21_cohort':ev.sha(ROOT/'data/interim/modeling/reports/four_goal_stations_v21_combined/cohort_freeze.json'),
            'v22_cohort':ev.sha(v22.COHORT/'cohort_freeze.json'),
            'feature_script':ev.sha(Path(v22.v.__file__)),
            'bundle':ev.sha(ev.forecast.v7.v5.v4.v3.BUNDLE/'bundle_manifest.json')}


def prepare():
    ev.save(OUT/'plan.json',{'bindings':bindings(),'features':FEATURE_NAMES,'components':NAMES,
        'selection':'Nested station-grouped CV over feature sets and regularization. Fit one final gate on V21/V22. '
                    'Use fixed 128 uniform points plus expert/target extrema for the training objective. '
                    'Evaluate on full blocks. V24 is reserved for fresh validation.',
        'objective':'Station-balanced smooth MAE plus peak/dip and spread losses. All four neural experts have a floor.'})
    print('V23 plan frozen',flush=True)


def groups():
    _,centers,scales=ev.forecast.v7.environment();floor=-centers/scales
    r=ROOT/'data/interim/modeling/reports'
    sources=[('v21',r/'four_goal_stations_v21_combined',r/'reliability_event_v21'),
             ('v22',v22.COHORT,v22.OUT)]
    for version,cohort,output in sources:
        hashes=ev.read(output/'final/feature_hashes.json')['files']
        for w in ev.read(cohort/'cohort_freeze.json')['windows']:
            path=cohort/'windows'/(w['id']+'.npz');assert ev.sha(path)==w['sha256']
            with np.load(path,allow_pickle=False) as f:z=(f['values']-centers)/scales
            for frac,scenario,ti,mask in v22.cases(w):
                if version=='v21' and scenario not in ('single','all_hidden'):continue
                name=f"features/{w['id']}_{frac:.1f}_{scenario}.npz"
                path=output/'final'/name;assert ev.sha(path)==hashes[name]
                with np.load(path,allow_pickle=False) as f:
                    assert np.array_equal(f['time'],ti)
                    if version=='v21':
                        j=list(f['channels']).index(2);raw=f['x'][:,j,:]
                    else:raw=f['x']
                x=v22.v.projected(raw,2,floor)[:,v22.COLS].astype(np.float32)
                visible=np.isfinite(z[:,2])&~mask[:,2]
                lo,hi=np.quantile(z[visible,2],[.1,.9])
                yield {'station':w['station'],'window':w['id'],'fraction':frac,'scenario':scenario,
                       'x':x,'y':z[ti,2].astype(np.float32),'features':context(z,mask,ti,x),
                       'lo':float(lo),'hi':float(hi),'version':version}


def pack(gs,cfg):
    n=cfg['sample_points'];xs=[];ys=[];ext=[];spreads=[]
    for g in gs:
        ok=np.flatnonzero(np.isfinite(g['y'])&np.isfinite(g['x']).all(axis=1))
        if len(ok)<48:raise ValueError('Insufficient target support')
        uniform=ok[np.linspace(0,len(ok)-1,n,dtype=int)]
        a=g['x'][ok];b=g['y'][ok]
        extreme=np.r_[ok[b.argmin()],ok[b.argmax()],ok[a.argmin(axis=0)],ok[a.argmax(axis=0)]]
        ix=np.r_[uniform,extreme]
        xs.append(g['x'][ix]);ys.append(g['y'][uniform])
        ext.append([float(b.min()),float(b.max())]);spreads.append(float(g['y'][uniform].std()))
    return tuple(torch.tensor(np.array(a),dtype=torch.float32) for a in
                 (xs,ys,ext,spreads,[g['features'] for g in gs]))


def fit_gate(gs,kind,reg,cfg):
    torch.set_num_threads(2);torch.manual_seed(cfg['seed'])
    x,y,ext,spread,raw=pack(gs,cfg);dim=BASIC if kind=='basic' else len(FEATURE_NAMES)
    station_counts=defaultdict(int)
    for g in gs:station_counts[g['station']]+=1
    sw=np.array([1/station_counts[g['station']] for g in gs],dtype=np.float32);sw/=sw.sum()
    sw=torch.tensor(sw)
    mean=(raw[:,:dim]*sw[:,None]).sum(dim=0)
    std=(((raw[:,:dim]-mean)**2*sw[:,None]).sum(dim=0)).sqrt().clamp_min(1e-4)
    f=((raw[:,:dim]-mean)/std).clamp(-5,5)
    floor=torch.tensor([0]+[cfg['neural_floor']]*4)
    prior=(torch.tensor(cfg['prior'])-floor)/(1-floor.sum())
    logits=prior.log()
    coef=torch.zeros((dim,5),requires_grad=True);bias=torch.zeros(5,requires_grad=True)
    optimizer=torch.optim.Adam([coef,bias],lr=cfg['learning_rate'])
    eps=cfg['smooth_epsilon'];n=cfg['sample_points']
    smooth=lambda a:torch.sqrt(a*a+eps*eps)-eps
    for _ in range(cfg['epochs']):
        optimizer.zero_grad()
        w=floor+(1-floor.sum())*torch.softmax(logits+f@coef+bias,dim=1)
        pred=(x*w[:,None,:]).sum(dim=2);p=pred[:,:n]
        point=smooth(p-y).mean(dim=1)
        peak=(smooth(pred.max(dim=1).values-ext[:,1])+smooth(pred.min(dim=1).values-ext[:,0]))/2
        spread_loss=smooth(p.std(dim=1,unbiased=False)-spread)
        loss=((point+cfg['peak_dip_weight']*peak+cfg['spread_weight']*spread_loss)*sw).sum()
        loss=loss+reg*((coef**2).sum()/5+0.1*(bias**2).sum()/5)
        loss.backward();optimizer.step()
    return {'kind':kind,'reg':reg,'mean':mean.tolist(),'std':std.tolist(),
            'coef':coef.detach().tolist(),'bias':bias.detach().tolist()}


def weights(features,gate,cfg):
    dim=len(gate['mean']);f=np.clip((features[:dim]-gate['mean'])/gate['std'],-5,5)
    floor=np.array([0]+[cfg['neural_floor']]*4)
    p=(np.array(cfg['prior'])-floor)/(1-floor.sum())
    logits=np.log(p)+f@np.array(gate['coef'])+np.array(gate['bias'])
    a=np.exp(logits-logits.max());return floor+(1-floor.sum())*a/a.sum()


def evaluate_gate(gs,gate,cfg,constant=None):
    rows=[]
    for g in gs:
        w=np.array(constant) if constant is not None else weights(g['features'],gate,cfg)
        p=g['x']@w;y=g['y'];ok=np.isfinite(y)&np.isfinite(p);a=p[ok];b=y[ok]
        point=float(np.abs(a-b).mean())
        extrema=(abs(float(a.max()-b.max()))+abs(float(a.min()-b.min())))/2
        spread=abs(float(a.std()-b.std()))
        rows.append((g['station'],point,point+cfg['peak_dip_weight']*extrema+cfg['spread_weight']*spread))
    by=defaultdict(list)
    for s,p,o in rows:by[s].append((p,o))
    return {s:np.mean(v,axis=0).tolist() for s,v in sorted(by.items())}


def folds(ids,n,seed):
    ordered=sorted(ids,key=lambda s:hashlib.sha256(f'{seed}|{s}'.encode()).digest())
    return [set(ordered[i::n]) for i in range(n)]


def objective(scores):return float(np.mean([x[1] for x in scores.values()]))


def train():
    assert ev.read(OUT/'plan.json')['bindings']==bindings()
    cfg=ev.read(CFG);gs=list(groups());ids=sorted({g['station'] for g in gs})
    options=list(itertools.product(cfg['feature_sets'],cfg['regularization']))
    outer=folds(ids,cfg['outer_folds'],cfg['seed']);results=[]
    for k,held in enumerate(outer):
        receipt=OUT/f'fold_{k}.json'
        if receipt.exists():
            r=ev.read(receipt);assert r['plan']==ev.sha(OUT/'plan.json');results.append(r);continue
        train_ids=set(ids)-held;inner=folds(train_ids,cfg['inner_folds'],cfg['seed']+k+1)
        options_inner=[];outer_scores=[]
        for kind,reg in options:
            inner_scores={}
            for test in inner:
                fit=[g for g in gs if g['station'] in train_ids-test]
                val=[g for g in gs if g['station'] in test]
                gate=fit_gate(fit,kind,reg,cfg);inner_scores.update(evaluate_gate(val,gate,cfg))
            options_inner.append(objective(inner_scores))
            gate=fit_gate([g for g in gs if g['station'] in train_ids],kind,reg,cfg)
            outer_scores.append(evaluate_gate([g for g in gs if g['station'] in held],gate,cfg))
        best=min(range(len(options)),key=lambda i:(options_inner[i],-options[i][1],options[i][0]))
        result={'plan':ev.sha(OUT/'plan.json'),'held':sorted(held),'training':sorted(train_ids),
                'options':options,'inner_objectives':options_inner,'selected':best,'outer_scores':outer_scores}
        ev.save(receipt,result);results.append(result)
        print('V23 outer fold',k,'selected',options[best],flush=True)
    cv=[]
    for i,option in enumerate(options):
        scores={s:v for fold in results for s,v in fold['outer_scores'][i].items()}
        cv.append({'option':option,'objective':objective(scores),'nmae':float(np.mean([v[0] for v in scores.values()]))})
    best=min(range(len(options)),key=lambda i:(cv[i]['objective'],-options[i][1],options[i][0]))
    nested={s:v for fold in results for s,v in fold['outer_scores'][fold['selected']].items()}
    baseline={name:evaluate_gate(gs,None,cfg,constant) for name,constant in
              [('var',[1,0,0,0,0]),('fixed_four',cfg['prior'])]}
    gate=fit_gate(gs,*options[best],cfg)
    ev.save(OUT/'frozen_gate.json',{'plan':ev.sha(OUT/'plan.json'),'stations':ids,'gate':gate,
        'cv':cv,'nested_scores':nested,'baseline_scores':baseline,'folds':[ev.sha(OUT/f'fold_{k}.json') for k in range(len(outer))],
        'scope':'Nested station CV is exploratory. Final gate fitted on all exposed V21/V22 stations.'})
    print('V23 gate frozen',options[best],'stations',len(ids),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','train'])
    {'prepare':prepare,'train':train}[p.parse_args().stage]()
