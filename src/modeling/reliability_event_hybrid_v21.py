"""Station-risk and event-aware fusion of frozen experts."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','2')

import argparse
import itertools
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

import reliability_hybrid_v20a as v
from evaluate_four_goal_final_v18 import event_f1

ev=v.ev
ROOT=v.ROOT
CFG=ROOT/'configs/modeling/reliability_event_v21.json'
OUT=ROOT/'data/interim/modeling/reports/reliability_event_v21'
COHORT=ROOT/'data/interim/modeling/reports/four_goal_stations_v21'
SHARDS=3


@lru_cache(maxsize=1)
def feature_config():
    return ev.read(v.CFG)


def bindings():
    return {'script':ev.sha(Path(__file__)),'config':ev.sha(CFG),
        'feature_script':ev.sha(Path(v.__file__)),'feature_config':ev.sha(v.CFG),
        'v13_features':ev.sha(v.OUT/'dev/feature_hashes.json'),
        'v20_features':ev.sha(v.OUT/'final/feature_hashes.json'),
        'v20_gate':ev.sha(v.OUT/'frozen_gate.json'),
        'v20_scores':ev.sha(v.OUT/'final_scores.json'),
        'v20_validation':ev.sha(v.OUT/'verification.json'),
        'static':ev.sha(ROOT/'data/interim/modeling/reports/statistical_hybrid_v15b/frozen_weights.json')}


def prepare():
    ev.save(OUT/'dev_plan.json',{'bindings':bindings(),'shards':SHARDS,
        'scope':'V13 and exposed V20a stations are development data. Select a bounded reliability '
                'and amplitude rule using station-balanced event and point losses. V21 final stations remain separate.'})
    print('V21 development plan frozen')


def grid(cfg):
    for rho in cfg['var_prior']:
        for tau in ([0] if rho==1 else cfg['temperature']):
            for strength in cfg['event_strength']:
                yield (rho,tau,strength)


def weights(errors,rho,tau):
    if errors is None or rho==1:return np.array([1.,0.,0.,0.,0.,0.,0.])
    cfg=feature_config()
    ratio=np.clip(np.log((errors+cfg['epsilon'])/(errors[0]+cfg['epsilon'])),
                  -cfg['log_ratio_clip'],cfg['log_ratio_clip'])
    w=np.r_[rho,np.full(6,(1-rho)/6)]*np.exp(-tau*ratio)
    return w/w.sum()


def predict(g,param,cfg,floor,exclude=None):
    rho,tau,strength=param
    w=weights(g['errors'],rho,tau)
    if exclude is not None:
        w[exclude]=0;w/=w.sum()
    p=g['x']@w
    if strength and g['errors'] is not None:
        pp=g['px']@w;py=g['py'];ok=np.isfinite(pp)&np.isfinite(py)
        if ok.sum()>=cfg['minimum_event_points']:
            lo,hi=np.quantile(py[ok],[.1,.9]);a,b=np.quantile(pp[ok],[.1,.9])
            ratio=np.clip((hi-lo)/max(b-a,1e-6),*cfg['amplitude_ratio_limits'])
            mid=np.median(p);p=mid+(1+strength*(ratio-1))*(p-mid)
    return v.projected(p,g['ch'],floor),w


def make_groups(records,cohort):
    _,centers,scales=ev.forecast.v7.environment();floor=-centers/scales
    source_hashes={w['id']:w['sha256'] for w in ev.read(cohort/'cohort_freeze.json')['windows']}
    groups=defaultdict(list);last=None;z=None
    for station,wid,frac,scenario,d in records:
        if wid!=last:
            path=cohort/'windows'/(wid+'.npz')
            assert ev.sha(path)==source_hashes[wid]
            with np.load(path,allow_pickle=False) as f:z=(f['values']-centers)/scales
            last=wid
        for j,c in enumerate(d['channels']):
            ch=int(c);x=v.projected(d['x'][:,j,:],ch,floor)
            px=v.projected(d['pseudo_x'][:,j,:],ch,floor);py=d['pseudo_y'][:,j]
            e=v.reliability(d['pseudo_x'][:,j,:],py,ch,floor)
            visible=np.isfinite(z[:,ch]);visible[d['time']]=False
            lo,hi=np.quantile(z[visible,ch],[.1,.9])
            groups[(scenario,ch)].append({'station':station,'window':wid,'fraction':frac,'ch':ch,
                'x':x,'px':px,'py':py,'errors':e,'y':d['y'][:,j],'lo':lo,'hi':hi,
                'raw':d['x'][:,j,:]})
    return groups


def loss(g,p,cfg):
    y=g['y'];ok=np.isfinite(y)&np.isfinite(p);ix=np.flatnonzero(ok)
    if len(ix)<cfg['minimum_event_points']:return None
    a=p[ok];b=y[ok];n=len(y)
    point=float(np.abs(a-b).mean())
    extrema=(abs(a.max()-b.max())+abs(a.min()-b.min()))/2
    timing=(abs(int(ix[a.argmax()])-int(ix[b.argmax()]))+
            abs(int(ix[a.argmin()])-int(ix[b.argmin()])))/(2*n)
    spread=abs(a.std()-b.std())
    f=[event_f1(p,y,g['hi'],True),event_f1(p,y,g['lo'],False)]
    # Both empty event sets are a correct absence.
    event=1-np.mean([1. if x is None else x for x in f])
    total=point+cfg['peak_dip_weight']*extrema+cfg['timing_weight']*timing+cfg['variance_weight']*spread+cfg['event_weight']*event
    return point,float(total)


def objective(station_values,cfg):
    a=list(station_values.values())
    n=max(1,int(np.ceil(len(a)*cfg['station_tail_fraction'])))
    tail=np.mean(sorted((x[0] for x in a),reverse=True)[:n])
    return float((np.mean([x[1] for x in a])+cfg['station_tail_weight']*tail)/(1+cfg['station_tail_weight']))


def station_losses(gs,param,cfg,floor):
    by=defaultdict(list)
    for g in gs:
        p,_=predict(g,param,cfg,floor);value=loss(g,p,cfg)
        if value is not None:by[g['station']].append(value)
    return {s:np.mean(a,axis=0).tolist() for s,a in by.items()}


def choose(bank,held,cfg):
    options=[]
    for param,values in bank:
        train={s:x for s,x in values.items() if s!=held}
        options.append((objective(train,cfg),param))
    return min(options,key=lambda x:(round(x[0],12),-x[1][0],x[1][2],x[1][1]))


def fit():
    assert ev.read(OUT/'dev_plan.json')['bindings']==bindings()
    cfg=ev.read(CFG);_,centers,_=ev.forecast.v7.environment();floor=-centers/ev.forecast.v7.environment()[2]
    groups={}
    for mode,cohort in [('dev',ROOT/ev.read(ev.forecast.CFG)['cohort']),('final',v.COHORT)]:
        for key,gs in make_groups(v.read_cases(mode),cohort).items():groups.setdefault(key,[]).extend(gs)
    selected={};folds=[];rows=[];banks=[]
    for (scenario,ch),gs in sorted(groups.items()):
        bank=[(param,station_losses(gs,param,cfg,floor)) for param in grid(cfg)]
        banks.append({'scenario':scenario,'channel':ch,'candidates':[
            {'parameters':p,'station_point_and_loss':s} for p,s in bank]})
        stations=sorted({g['station'] for g in gs})
        for held in [*stations,None]:
            score,param=choose(bank,held,cfg)
            folds.append({'scenario':scenario,'channel':ch,'heldout':held,
                'training_stations':[s for s in stations if s!=held],'parameters':param,'objective':score})
            if held is None:selected[f'{scenario}|{ch}']=param;continue
            for g in (g for g in gs if g['station']==held):
                p,_=predict(g,param,cfg,floor);ok=np.isfinite(g['y'])
                rows.append({'station':held,'window':g['window'],'fraction':g['fraction'],
                    'scenario':scenario,'channel':ev.CODES[ch],'nmae':float(np.abs(p[ok]-g['y'][ok]).mean())})
        print('V21 fitted',scenario,ch,flush=True)
    ev.save(OUT/'frozen_parameters.json',{'plan':ev.sha(OUT/'dev_plan.json'),'parameters':selected,
        'folds':folds,'scope':'Selected on exposed V13 and V20a stations.'})
    ev.save(OUT/'development_scores.json',{'parameters':ev.sha(OUT/'frozen_parameters.json'),
        'candidate_banks':banks,'outer_rows':rows,
        'summary':ev.summarize(rows,('scenario','channel'),('nmae',)),
        'scope':'Outer station holdouts are exploratory because the method was designed after V20a.'})
    print('V21 parameters frozen',selected,flush=True)


def final_bindings():
    return {'development':bindings(),'parameters':ev.sha(OUT/'frozen_parameters.json'),
        'cohort':ev.sha(COHORT/'cohort_freeze.json'),'cohort_plan':ev.sha(COHORT/'plan.json')}


def freeze_final():
    cohort=ev.read(COHORT/'cohort_freeze.json');assert cohort['windows']
    stations={w['station'] for w in cohort['windows']}
    dev=set(ev.read(v.OUT/'final_plan.json')['stations'])
    dev.update(ev.read(ROOT/'data/interim/modeling/reports/statistical_hybrid_v15b/frozen_weights.json')['training_stations'])
    old={r['station'] for r in ev.read(ROOT/'data/interim/modeling/reports/four_goal_stations_v14f/cohort_freeze.json')['accepted']}
    assert not stations&(dev|old)
    ev.save(OUT/'final_plan.json',{'bindings':final_bindings(),'stations':sorted(stations),
        'station_goal_met':cohort['meets_station_goal'],'primary':'single oxygen nMAE versus seasonal VAR',
        'success':{'gain':.05,'station_fraction':.8,'bootstrap_lower_above_zero':True},
        'scope':'New availability-selected stations. V13 and V20a are development; V18 is excluded.'})
    print('V21 final frozen',len(stations),'stations')


def infer(shard):
    plan=ev.read(OUT/'final_plan.json');assert plan['bindings']==final_bindings()
    models,centers,scales=v.load_models();hashes={};index=0;last=None
    for w in ev.read(COHORT/'cohort_freeze.json')['windows']:
        for frac,scenario,channels,ti,mask in v.cases(w):
            index+=1
            if (index-1)%SHARDS!=shard:continue
            name=f'features/{w["id"]}_{frac:.1f}_{scenario}.npz';path=OUT/'final'/name
            receipt=path.with_suffix('.receipt.json')
            if path.exists() and receipt.exists():
                r=ev.read(receipt);assert r['sha256']==ev.sha(path) and r['plan']==ev.sha(OUT/'final_plan.json')
                hashes[name]=r['sha256'];continue
            if path.exists() or receipt.exists():raise FileExistsError(path)
            if last!=w['id']:
                source=COHORT/'windows'/(w['id']+'.npz');assert ev.sha(source)==w['sha256']
                with np.load(source,allow_pickle=False) as f:z=(f['values']-centers)/scales
                last=w['id']
            data,info=v.make_case(models,z,mask,ti,channels)
            path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**data)
            ev.save(receipt,{'sha256':ev.sha(path),'plan':ev.sha(OUT/'final_plan.json'),'var':info})
            hashes[name]=ev.sha(path);print('V21 final',shard,w['id'],frac,scenario,flush=True)
    ev.save(OUT/'final'/f'shard_{shard}.json',{'plan':ev.sha(OUT/'final_plan.json'),'files':hashes})


def collect():
    files={}
    for shard in range(SHARDS):
        part=ev.read(OUT/'final'/f'shard_{shard}.json')
        assert part['plan']==ev.sha(OUT/'final_plan.json') and not set(files)&set(part['files'])
        files.update(part['files'])
    expected={f'features/{w["id"]}_{f:.1f}_{s}.npz' for w in ev.read(COHORT/'cohort_freeze.json')['windows']
              for f,s,_,_,_ in v.cases(w)}
    assert set(files)==expected
    for name,h in files.items():assert ev.sha(OUT/'final'/name)==h
    ev.save(OUT/'final/feature_hashes.json',{'plan':ev.sha(OUT/'final_plan.json'),'files':files})
    print('V21 collected',len(files))


def final_records():
    hashes=ev.read(OUT/'final/feature_hashes.json')['files'];rows=[]
    for w in ev.read(COHORT/'cohort_freeze.json')['windows']:
        for frac,scenario,channels,ti,_ in v.cases(w):
            name=f'features/{w["id"]}_{frac:.1f}_{scenario}.npz';path=OUT/'final'/name
            assert ev.sha(path)==hashes[name]
            with np.load(path,allow_pickle=False) as f:d={k:f[k] for k in f.files}
            assert np.array_equal(d['time'],ti) and list(d['channels'])==channels
            rows.append((w['station'],w['id'],frac,scenario,d))
    return rows


def paired(rows,cfg):
    out=[];rng=np.random.default_rng(cfg['seed'])
    for scenario,ch in sorted({(r['scenario'],r['channel']) for r in rows}):
        subset=[r for r in rows if r['scenario']==scenario and r['channel']==ch]
        for baseline in ('seasonal_var','interpolation','v20a','fixed_v15b','equal_four'):
            by=defaultdict(lambda:defaultdict(list))
            for r in subset:
                if r['method'] in ('reliable_event',baseline):
                    by[r['station']][r['method']].append(r['nmae'])
            ids=sorted(s for s,x in by.items() if baseline in x and 'reliable_event' in x)
            if not ids:continue
            base=np.array([np.mean(by[s][baseline]) for s in ids])
            delta=base-np.array([np.mean(by[s]['reliable_event']) for s in ids])
            ix=rng.integers(0,len(ids),size=(cfg['bootstrap_replicates'],len(ids)))
            out.append({'scenario':scenario,'channel':ch,'baseline':baseline,'stations':len(ids),
                'wins':int((delta>0).sum()),'relative_gain':float(delta.mean()/base.mean()) if base.mean()>0 else None,
                'difference_95':np.quantile(delta[ix].mean(axis=1),[.025,.975]).tolist(),
                'station_deltas':dict(zip(ids,delta.tolist()))})
    return out


def evaluate():
    plan=ev.read(OUT/'final_plan.json');assert plan['bindings']==final_bindings()
    cfg=ev.read(CFG);_,centers,scales=ev.forecast.v7.environment();floor=-centers/scales
    groups=make_groups(final_records(),COHORT)
    params=ev.read(OUT/'frozen_parameters.json')['parameters']
    previous=ev.read(v.OUT/'frozen_gate.json')['parameters']
    static=ev.read(ROOT/'data/interim/modeling/reports/statistical_hybrid_v15b/frozen_weights.json')['weights']
    rows=[];gates=[];ab=[];physical=[];allpred=defaultdict(dict);truth={}
    for (scenario,ch),gs in sorted(groups.items()):
        for g in gs:
            key=f'{scenario}|{ch}';param=params[key]
            p,w=predict(g,param,cfg,floor)
            hp=previous[key];oldw=weights(g['errors'],hp['rho'],hp['tau'])
            sw=np.array(static[f'{ch}|{scenario}']['four_plus_var'])[[2,0,1,3,4,5,6]]
            raw=g['raw']
            preds={'reliable_event':p,'seasonal_var':g['x'][:,0],'interpolation':g['x'][:,1],
                'daily_median':g['x'][:,2],'v20a':g['x']@oldw,
                'fixed_v15b':v.projected(raw@sw,ch,floor),
                'equal_four':v.projected(raw[:,3:].mean(axis=1),ch,floor)}
            preds.update({m:g['x'][:,i] for i,m in enumerate(v.fusion.EXPERTS,3)})
            common={'station':g['station'],'window':g['window'],'fraction':g['fraction'],
                    'scenario':scenario,'channel':ev.CODES[ch]}
            gates.append({**common,'parameters':param,'weights':w.tolist(),'fallback':g['errors'] is None})
            y=g['y'];ok=np.isfinite(y)
            for method,pred in preds.items():
                met=ev.metric(pred,y,g['lo'],g['hi'],scales[ch])
                if met is None:continue
                met['high_event_f1']=event_f1(pred,y,g['hi'],True)
                met['low_event_f1']=event_f1(pred,y,g['lo'],False)
                rows.append({**common,'method':method,**met})
                if scenario=='all_hidden' and method in ('reliable_event','seasonal_var','interpolation','v20a'):
                    allpred[(g['station'],g['window'],g['fraction'],method)][ch]=pred
            if scenario=='all_hidden':truth[(g['window'],g['fraction'],ch)]=y
            for j in range(3,7):
                reduced,_=predict(g,param,cfg,floor,j)
                ab.append({**common,'removed':v.COMPONENTS[j],
                    'delta':float(np.abs(reduced[ok]-y[ok]).mean()-np.abs(p[ok]-y[ok]).mean())})
            if ch in (1,2,3,4):
                u=p*scales[ch]+centers[ch];tol=1e-6*max(1,abs(centers[ch]),abs(scales[ch]))
                flags=int(np.sum(ok&((u < -tol)|((u>14+tol) if ch==3 else False))))
                physical.append({**common,'flags':flags,'n':int(ok.sum())})
    rel=[]
    methods=('reliable_event','seasonal_var','interpolation','v20a')
    for station,wid,frac,method in allpred:
        if method!='reliable_event':continue
        for a,b in itertools.combinations(range(5),2):
            for lag in (-4,-1,0,1,4):
                ya=truth[(wid,frac,a)];yb=truth[(wid,frac,b)];n=len(ya)
                ia=np.arange(max(0,-lag),min(n,n-lag));ib=ia+lag
                ok=np.isfinite(ya[ia])&np.isfinite(yb[ib]);ia=ia[ok];ib=ib[ok]
                true=ev.corr(ya[ia],yb[ib],48)
                estimates={m:ev.corr(allpred[(station,wid,frac,m)][a][ia],
                                     allpred[(station,wid,frac,m)][b][ib],48) for m in methods}
                if true is None or any(t is None for t in estimates.values()):continue
                for m,t in estimates.items():
                    rel.append({'station':station,'window':wid,'fraction':frac,'method':m,'error':abs(t-true)})
    fields=('nmae','mae_raw','bias_raw','peak_error','dip_error','peak_time_hours','dip_time_hours',
            'high_duration_hours','low_duration_hours','variance_error','variance_ratio','high_event_f1','low_event_f1')
    contrasts=paired(rows,cfg)
    primary=next(r for r in contrasts if r['scenario']=='single' and r['channel']=='00300' and r['baseline']=='seasonal_var')
    success=(primary['relative_gain'] is not None and primary['relative_gain']>=cfg['success_gain'] and
        primary['wins']/primary['stations']>=cfg['success_station_fraction'] and primary['difference_95'][0]>0)
    ev.save(OUT/'final_scores.json',{'plan':ev.sha(OUT/'final_plan.json'),
        'features':ev.sha(OUT/'final/feature_hashes.json'),'primary_success':success,
        'rows':rows,'summary':ev.summarize(rows,('scenario','channel','method'),fields),
        'by_fraction':ev.summarize(rows,('scenario','channel','fraction','method'),fields),
        'contrasts':contrasts,'gates':gates,'physical':physical,
        'ablation':ev.summarize(ab,('scenario','channel','removed'),('delta',)),
        'correlations':ev.summarize(rel,('method',),('error',)),
        'scope':'Common-support correlations. Station-balanced metrics and descriptive paired bootstrap. '
                'Physical flags repeat across nested masks. Expert ablation renormalizes without refitting.'})
    print('V21 scored',len(rows),'primary success',success,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['prepare','fit','freeze-final','infer','collect','evaluate'])
    p.add_argument('--shard',type=int,default=0);args=p.parse_args()
    {'prepare':prepare,'fit':fit,'freeze-final':freeze_final,'infer':lambda:infer(args.shard),
     'collect':collect,'evaluate':evaluate}[args.stage]()
