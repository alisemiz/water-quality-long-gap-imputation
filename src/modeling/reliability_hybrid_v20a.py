"""Visible-only reliability gating for frozen V1 experts and seasonal VAR."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','2')

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import four_goal_fusion_v15 as fusion
import seasonal_var_baseline_v15 as var
from evaluate_four_goal_final_v18 import event_f1

ev=fusion.ev
ROOT=ev.ROOT
CFG=ROOT/'configs/modeling/reliability_hybrid_v20.json'
OUT=ROOT/'data/interim/modeling/reports/reliability_hybrid_v20a'
COHORT=ROOT/'data/interim/modeling/reports/four_goal_stations_v20'
COMPONENTS=('seasonal_var','interpolation','daily_median',*fusion.EXPERTS)
SHARDS=3


def bindings():
    bundle=ev.forecast.v7.v5.v4.v3.BUNDLE
    return {'script':ev.sha(Path(__file__)),'config':ev.sha(CFG),'var':ev.sha(Path(var.__file__)),
        'superseded_v20':ev.sha(ROOT/'src/modeling/reliability_hybrid_v20.py'),
        'failed_plan':ev.sha(ROOT/'data/interim/modeling/reports/reliability_hybrid_v20/dev_plan.json'),
        'metrics':ev.sha(Path(ev.__file__)),'fusion':ev.sha(Path(fusion.__file__)),
        'event_metric':ev.sha(ROOT/'src/modeling/evaluate_four_goal_final_v18.py'),
        'dev_plan':ev.sha(ev.OUT/'plan.json'),'dev_forecasts':ev.sha(ev.OUT/'forecast_hashes.json'),
        'dev_cohort':ev.sha(ROOT/ev.read(ev.forecast.CFG)['cohort']/'cohort_freeze.json'),
        'static_weights':ev.sha(ROOT/'data/interim/modeling/reports/statistical_hybrid_v15b/frozen_weights.json'),
        'static_folds':ev.sha(ROOT/'data/interim/modeling/reports/statistical_hybrid_v15b/scores.json'),
        'bundle':ev.sha(bundle/'bundle_manifest.json')}


def prepare():
    ev.save(OUT/'dev_plan.json',{'bindings':bindings(),'shards':SHARDS,'components':COMPONENTS,
        'scope':'V13 development only. Two two-day pseudo gaps are evaluated separately with the main gap hidden. '
                'V20 failed before saving predictions because the frozen anchor requires contiguous artificial masks. '
                'No V18 targets or scores enter selection. Outer station holdout evaluates grid selection.'})
    print('V20 development plan frozen')


def cases(w):
    n=w['days']*96
    for frac in ev.read(CFG)['fractions']:
        length=round(n*frac);left=(n-length)//2;ti=np.arange(left,left+length)
        for scenario,channels in [('single',[2]),('all_hidden',list(range(5)))]:
            mask=np.zeros((n,5),bool);mask[np.ix_(ti,channels)]=True
            yield frac,scenario,channels,ti,mask


def pseudo_mask(main):
    n=len(main);ix=np.flatnonzero(main.any(axis=1));left=int(ix[0]);right=int(ix[-1])+1
    length=ev.read(CFG)['pseudo_days']*96
    starts=[(left-length)//2,right+(n-right-length)//2]
    if min(starts)<1 or starts[-1]+length>=n:raise ValueError('Insufficient visible support')
    ti=np.concatenate([np.arange(s,s+length) for s in starts])
    channels=np.flatnonzero(main.any(axis=0))
    mask=main.copy();mask[np.ix_(ti,channels)]=True
    assert not np.any(main[ti])
    return mask,ti


def load_models():
    v7=ev.forecast.v7;config,centers,scales=v7.environment();bundle=v7.v5.v4.v3.BUNDLE
    for name,h in ev.read(bundle/'bundle_manifest.json')['file_sha256'].items():assert ev.sha(bundle/name)==h
    torch.set_num_threads(2)
    return v7.v5.v4.v3.runtime.load_models(torch,bundle,config,'cpu'),centers,scales


def neural(models,z,mask,ti,channels,hidden=None):
    if hidden is None:hidden=mask
    natural=(~np.isfinite(z)|hidden)&~mask;visible=~(mask|natural)
    planes=np.concatenate([np.where(visible,z,0),visible,mask,natural,np.zeros_like(mask)],axis=1)
    cond=torch.from_numpy(planes.T[None].astype('float32'));pred=[]
    seed=ev.read(ev.forecast.v7.v5.CFG)['seed']
    with torch.inference_mode():
        for kind in ev.KINDS:
            if kind=='anchor_v':
                draws=models[kind].sample(cond,num_samples=ev.read(CFG)['draws'],sample_chunk_size=1,
                    generator=torch.Generator().manual_seed(seed))[0].numpy().transpose(0,2,1)
                arr=np.median(draws,axis=0)
            else:arr=models[kind](cond)[0].numpy().T
            pred.append(arr[np.ix_(ti,channels)])
    return np.stack(pred)


def design(z,mask,ti,channels,experts):
    visible=np.where(mask,np.nan,z);vp,info=var.predict(z,mask)
    anchors=[];daily=[]
    for ch in channels:
        obs=np.flatnonzero(np.isfinite(visible[:,ch]))
        if len(obs)<2 or obs[0]>=ti[0] or obs[-1]<=ti[-1]:raise ValueError('Missing visible boundaries')
        a=np.interp(ti,obs,visible[obs,ch]);d=ev.daily(visible,ch,ti)
        anchors.append(a);daily.append(np.where(np.isfinite(d),d,a))
    x=np.stack([vp[np.ix_(ti,channels)],np.stack(anchors,axis=1),np.stack(daily,axis=1),*experts],axis=-1)
    assert np.isfinite(x).all()
    return x,info


def projected(x,ch,floor):
    return np.maximum(x,floor[ch]) if ch in (1,2,4) else x


def reliability(px,py,channel,floor):
    cfg=ev.read(CFG);length=cfg['pseudo_days']*96;errors=[]
    for start in (0,length):
        x=projected(px[start:start+length],channel,floor);y=py[start:start+length]
        valid=np.isfinite(y)&np.isfinite(x).all(axis=1)
        if valid.sum()<cfg['minimum_pseudo_points_per_gap']:return None
        errors.append(np.abs(x[valid]-y[valid,None]).mean(axis=0))
    return np.median(np.stack(errors),axis=0)


def gate(errors,rho,tau):
    if errors is None or rho==1:return np.array([1.,0.,0.,0.,0.,0.,0.])
    cfg=ev.read(CFG);prior=np.r_[rho,np.full(6,(1-rho)/6)]
    logratio=np.clip(np.log((errors+cfg['epsilon'])/(errors[0]+cfg['epsilon'])),
                     -cfg['log_ratio_clip'],cfg['log_ratio_clip'])
    w=prior*np.exp(-tau*logratio)
    return w/w.sum()


def feature_file(directory,w,frac,scenario):
    return directory/'features'/f'{w["id"]}_{frac:.1f}_{scenario}.npz'


def make_case(models,z,mask,ti,channels,main_experts=None):
    pm,pti=pseudo_mask(mask)
    assert np.all(pm[mask])
    xs=[];pinfo=[]
    for pt in np.split(pti,2):
        artificial=np.zeros_like(mask);artificial[np.ix_(pt,channels)]=True
        hidden=mask|artificial
        pe=neural(models,z,artificial,pt,channels,hidden)
        px,info=design(z,hidden,pt,channels,pe)
        xs.append(px);pinfo.append(info)
    px=np.concatenate(xs,axis=0)
    if main_experts is None:main_experts=neural(models,z,mask,ti,channels)
    mx,minfo=design(z,mask,ti,channels,main_experts)
    return {'x':mx,'y':z[np.ix_(ti,channels)],'time':ti,'channels':np.array(channels),
            'pseudo_x':px,'pseudo_y':z[np.ix_(pti,channels)],'pseudo_time':pti}, {'main_var':minfo,'pseudo_var':pinfo}


def infer(mode,shard):
    assert 0<=shard<SHARDS
    if mode=='dev':
        plan=ev.read(OUT/'dev_plan.json');assert plan['bindings']==bindings()
        windows=ev.read(ev.OUT/'plan.json')['windows']
        cohort=ROOT/ev.read(ev.forecast.CFG)['cohort'];dest=OUT/'dev'
        planfile=OUT/'dev_plan.json';sourcehash=ev.read(ev.OUT/'forecast_hashes.json')['files']
    else:
        plan=ev.read(OUT/'final_plan.json');assert plan['bindings']==final_bindings()
        windows=ev.read(COHORT/'cohort_freeze.json')['windows'];cohort=COHORT;dest=OUT/'final'
        planfile=OUT/'final_plan.json'
    models,centers,scales=load_models();hashes={};index=0;last=None
    for w in windows:
        for frac,scenario,channels,ti,mask in cases(w):
            index+=1
            if (index-1)%SHARDS!=shard:continue
            path=feature_file(dest,w,frac,scenario);receipt=path.with_suffix('.receipt.json')
            name=str(path.relative_to(dest)).replace('\\','/')
            if path.exists() and receipt.exists():
                r=ev.read(receipt);assert r['sha256']==ev.sha(path) and r['plan']==ev.sha(planfile)
                hashes[name]=r['sha256'];continue
            if path.exists() or receipt.exists():raise FileExistsError(path)
            if last!=w['id']:
                source=cohort/'windows'/(w['id']+'.npz');assert ev.sha(source)==w['sha256']
                with np.load(source,allow_pickle=False) as f:z=(f['values']-centers)/scales
                last=w['id']
            main=None
            if mode=='dev':
                label='single_2' if scenario=='single' else 'all_hidden'
                source=f'forecasts/{w["id"]}_{frac:.1f}_{label}.npz'
                assert ev.sha(ev.OUT/source)==sourcehash[source]
                with np.load(ev.OUT/source,allow_pickle=False) as f:
                    assert np.array_equal(f['time'],ti) and list(f['channels'])==channels
                    main=f['experts']
            data,info=make_case(models,z,mask,ti,channels,main)
            path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**data)
            ev.save(receipt,{'sha256':ev.sha(path),'plan':ev.sha(planfile),'var':info})
            hashes[name]=ev.sha(path);print('V20',mode,shard,w['id'],frac,scenario,flush=True)
    ev.save(dest/f'shard_{shard}.json',{'plan':ev.sha(planfile),'files':hashes})


def collect(mode):
    dest=OUT/mode;planfile=OUT/('dev_plan.json' if mode=='dev' else 'final_plan.json')
    files={}
    for shard in range(SHARDS):
        part=ev.read(dest/f'shard_{shard}.json');assert part['plan']==ev.sha(planfile)
        assert not set(files)&set(part['files']);files.update(part['files'])
    windows=ev.read(ev.OUT/'plan.json')['windows'] if mode=='dev' else ev.read(COHORT/'cohort_freeze.json')['windows']
    expected={str(feature_file(dest,w,f,s).relative_to(dest)).replace('\\','/')
              for w in windows for f,s,_,_,_ in cases(w)}
    assert set(files)==expected
    for name,h in files.items():assert ev.sha(dest/name)==h
    ev.save(dest/'feature_hashes.json',{'plan':ev.sha(planfile),'files':files})
    print('V20 collected',mode,len(files))


def read_cases(mode):
    dest=OUT/mode;hashes=ev.read(dest/'feature_hashes.json')['files']
    windows=ev.read(ev.OUT/'plan.json')['windows'] if mode=='dev' else ev.read(COHORT/'cohort_freeze.json')['windows']
    result=[]
    for w in windows:
        for frac,scenario,channels,ti,_ in cases(w):
            path=feature_file(dest,w,frac,scenario);name=str(path.relative_to(dest)).replace('\\','/')
            assert ev.sha(path)==hashes[name]
            with np.load(path,allow_pickle=False) as f:data={k:f[k] for k in f.files}
            assert np.array_equal(data['time'],ti) and list(data['channels'])==channels
            result.append((w['station'],w['id'],frac,scenario,data))
    return result


def prepared(cases_,floor):
    groups=defaultdict(list)
    for station,wid,frac,scenario,d in cases_:
        for j,ch0 in enumerate(d['channels']):
            ch=int(ch0)
            e=reliability(d['pseudo_x'][:,j,:],d['pseudo_y'][:,j],ch,floor)
            groups[(scenario,ch)].append({'station':station,'window':wid,'fraction':frac,
                'x':projected(d['x'][:,j,:],ch,floor),'raw':d['x'][:,j,:],
                'y':d['y'][:,j],'time':d['time'],'errors':e})
    return groups


def station_mean(rows):
    by=defaultdict(list)
    for r in rows:by[r['station']].append(r['loss'])
    return float(np.mean([np.mean(v) for v in by.values()]))


def choose(groups):
    cfg=ev.read(CFG);best=None
    for rho in cfg['var_prior']:
        for tau in ([0] if rho==1 else cfg['temperature']):
            rows=[]
            for g in groups:
                w=gate(g['errors'],rho,tau);p=g['x']@w;ok=np.isfinite(g['y'])
                if ok.any():rows.append({'station':g['station'],'loss':float(np.abs(p[ok]-g['y'][ok]).mean())})
            score=station_mean(rows)
            # Prefer more VAR and less adaptation for numerical ties.
            key=(round(score,12),-rho,tau)
            if best is None or key<best[0]:best=(key,{'rho':rho,'tau':tau,'nmae':score})
    return best[1]


def static_weights():
    path=ROOT/'data/interim/modeling/reports/statistical_hybrid_v15b'
    return ev.read(path/'frozen_weights.json')['weights'],ev.read(path/'scores.json')['folds']


def predictions(g,ch,scenario,hp,static,floor):
    w=gate(g['errors'],hp['rho'],hp['tau'])
    order=np.array([2,0,1,3,4,5,6])
    raw=g['raw'];sp=projected(raw@np.array(static)[order],ch,floor)
    p={'reliable_hybrid':g['x']@w,'seasonal_var':g['x'][:,0],
       'interpolation':g['x'][:,1],'daily_median':g['x'][:,2],
       'equal_four':projected(raw[:,3:].mean(axis=1),ch,floor),'fixed_v15b':sp}
    p.update({name:g['x'][:,i] for i,name in enumerate(fusion.EXPERTS,3)})
    return p,w


def score_group(g,ch,scenario,hp,static,floor,scale):
    p,w=predictions(g,ch,scenario,hp,static,floor)
    y=g['y'];ok=np.isfinite(y)
    if not ok.any():return [],w
    # Thresholds must come from visible data; event thresholds are supplied separately.
    return p,w


def fit():
    assert ev.read(OUT/'dev_plan.json')['bindings']==bindings()
    _,centers,scales=ev.forecast.v7.environment();floor=-centers/scales
    groups=prepared(read_cases('dev'),floor)
    static,folds=static_weights()
    foldweights={(r['heldout'],r['channel'],r['scenario']):r['weights']['four_plus_var'] for r in folds}
    frozen={};rows=[];selection=[]
    for (scenario,ch),gs in sorted(groups.items()):
        stations=sorted({g['station'] for g in gs})
        for held in [*stations,None]:
            train=[g for g in gs if g['station']!=held];hp=choose(train)
            selection.append({'scenario':scenario,'channel':ch,'heldout':held,
                'training_stations':sorted({g['station'] for g in train}),**hp})
            if held is None:
                frozen[f'{scenario}|{ch}']=hp;continue
            staticw=foldweights[(held,ch,scenario)]
            for g in (g for g in gs if g['station']==held):
                preds,w=predictions(g,ch,scenario,hp,staticw,floor)
                ok=np.isfinite(g['y'])
                for method,p in preds.items():
                    rows.append({'station':held,'window':g['window'],'fraction':g['fraction'],
                        'scenario':scenario,'channel':ev.CODES[ch],'method':method,
                        'nmae':float(np.abs(p[ok]-g['y'][ok]).mean()),
                        'weights':w.tolist() if method=='reliable_hybrid' else None})
    ev.save(OUT/'frozen_gate.json',{'dev_plan':ev.sha(OUT/'dev_plan.json'),
        'features':ev.sha(OUT/'dev/feature_hashes.json'),'components':COMPONENTS,
        'parameters':frozen,'selection':selection,'scope':'V13 station holdouts only.'})
    ev.save(OUT/'dev_scores.json',{'gate':ev.sha(OUT/'frozen_gate.json'),'rows':rows,
        'summary':ev.summarize(rows,('scenario','channel','method'),('nmae',)),
        'scope':'Outer station holdouts for selection; static V15b is also held out.'})
    print('V20 gate frozen',frozen,flush=True)


def final_bindings():
    return {'code':bindings(),'gate':ev.sha(OUT/'frozen_gate.json'),
        'dev_features':ev.sha(OUT/'dev/feature_hashes.json'),
        'cohort':ev.sha(COHORT/'cohort_freeze.json'),
        'cohort_plan':ev.sha(COHORT/'plan.json')}


def freeze_final():
    cohort=ev.read(COHORT/'cohort_freeze.json');assert cohort['windows']
    stations={w['station'] for w in cohort['windows']}
    prior=set(ev.read(ROOT/'data/interim/modeling/reports/four_goal_stations_v14f/cohort_freeze.json')['accepted'][i]['station']
              for i in range(len(ev.read(ROOT/'data/interim/modeling/reports/four_goal_stations_v14f/cohort_freeze.json')['accepted'])))
    dev=set(ev.read(ROOT/'data/interim/modeling/reports/statistical_hybrid_v15b/frozen_weights.json')['training_stations'])
    assert not stations&(prior|dev)
    ev.save(OUT/'final_plan.json',{'bindings':final_bindings(),'stations':sorted(stations),
        'station_goal_met':cohort['meets_station_goal'],'primary':'single oxygen nMAE versus seasonal VAR',
        'success':{'relative_gain':.05,'station_win_fraction':.8,'bootstrap_lower_above_zero':True},
        'scope':'Fresh availability-selected cohort. No final target is used to select gate parameters. '
                'V18 is exposed and excluded. Station independence is not certified.'})
    print('V20 final plan frozen',len(stations),'stations')


def contrasts(rows):
    cfg=ev.read(CFG);rng=np.random.default_rng(cfg['seed']);out=[]
    for scenario,ch in sorted({(r['scenario'],r['channel']) for r in rows}):
        subset=[r for r in rows if r['scenario']==scenario and r['channel']==ch]
        for base in ('seasonal_var','interpolation','fixed_v15b','equal_four',*fusion.EXPERTS):
            by=defaultdict(dict)
            for r in subset:
                if r['method'] in ('reliable_hybrid',base):
                    by[r['station']].setdefault(r['method'],[]).append(r['nmae'])
            ds=[];bs=[];ids=[]
            for s,v in sorted(by.items()):
                if base not in v or 'reliable_hybrid' not in v:continue
                b=np.mean(v[base]);ids.append(s);bs.append(b);ds.append(b-np.mean(v['reliable_hybrid']))
            if not ds:continue
            d=np.array(ds);b=np.array(bs)
            ix=rng.integers(0,len(d),size=(cfg['bootstrap_replicates'],len(d)))
            out.append({'scenario':scenario,'channel':ch,'baseline':base,'stations':len(d),
                'wins':int((d>0).sum()),'relative_gain':float(d.mean()/b.mean()) if b.mean()>0 else None,
                'difference_95':np.quantile(d[ix].mean(axis=1),[.025,.975]).tolist(),
                'station_deltas':dict(zip(ids,d.tolist()))})
    return out


def evaluate_final():
    plan=ev.read(OUT/'final_plan.json');assert plan['bindings']==final_bindings()
    _,centers,scales=ev.forecast.v7.environment();floor=-centers/scales
    groups=prepared(read_cases('final'),floor)
    frozen=ev.read(OUT/'frozen_gate.json')['parameters'];static,_=static_weights()
    cohort={w['id']:w for w in ev.read(COHORT/'cohort_freeze.json')['windows']}
    rows=[];gates=[];relations=[]
    allpred=defaultdict(dict);truths={}
    for (scenario,ch),gs in sorted(groups.items()):
        for g in gs:
            wid=g['window'];w=cohort[wid];frac=g['fraction']
            hp=frozen[f'{scenario}|{ch}']
            preds,weights=predictions(g,ch,scenario,hp,static[f'{ch}|{scenario}']['four_plus_var'],floor)
            # The visible-only event thresholds are recovered from the source window.
            path=COHORT/'windows'/(wid+'.npz')
            with np.load(path,allow_pickle=False) as f:z=(f['values']-centers)/scales
            ti=g['time'];outside=np.ones(len(z),bool);outside[ti]=False
            lo,hi=np.quantile(z[outside&np.isfinite(z[:,ch]),ch],[.1,.9])
            common={'station':g['station'],'window':wid,'fraction':frac,'scenario':scenario,'channel':ev.CODES[ch]}
            gates.append({**common,'weights':weights.tolist(),'pseudo_errors':None if g['errors'] is None else g['errors'].tolist(),
                          'fallback':g['errors'] is None})
            for method,p in preds.items():
                met=ev.metric(p,g['y'],lo,hi,scales[ch])
                if met is None:continue
                for side,th in [('high',hi),('low',lo)]:
                    met[side+'_event_f1']=event_f1(p,g['y'],th,side=='high')
                rows.append({**common,'method':method,**met})
                if scenario=='all_hidden' and method in ('reliable_hybrid','seasonal_var','interpolation','fixed_v15b','equal_four'):
                    allpred[(wid,frac,method)][ch]=p
            if scenario=='all_hidden':truths[(wid,frac,ch)]=g['y']
    for (wid,frac,method),channels in allpred.items():
        station=cohort[wid]['station']
        for a in range(5):
            for b in range(a):
                for lag in (-4,-1,0,1,4):
                    n=len(channels[a]);ia=np.arange(max(0,-lag),min(n,n-lag));ib=ia+lag
                    ya=truths[(wid,frac,a)][ia];yb=truths[(wid,frac,b)][ib]
                    ok=np.isfinite(ya)&np.isfinite(yb);ia=ia[ok];ib=ib[ok]
                    true=ev.corr(ya[ok],yb[ok],48);est=ev.corr(channels[a][ia],channels[b][ib],48)
                    if true is not None and est is not None:
                        relations.append({'station':station,'window':wid,'fraction':frac,'method':method,
                            'pair':ev.CODES[b]+'_'+ev.CODES[a],'lag':lag,'error':abs(true-est)})
    fields=('nmae','mae_raw','bias_raw','peak_error','dip_error','peak_time_hours','dip_time_hours',
            'high_duration_hours','low_duration_hours','variance_error','variance_ratio','high_event_f1','low_event_f1')
    cs=contrasts(rows)
    primary=next(r for r in cs if r['scenario']=='single' and r['channel']=='00300' and r['baseline']=='seasonal_var')
    cfg=ev.read(CFG)
    success=(primary['relative_gain'] is not None and primary['relative_gain']>=cfg['success_gain'] and
             primary['wins']/primary['stations']>=cfg['success_station_fraction'] and primary['difference_95'][0]>0)
    ev.save(OUT/'final_scores.json',{'plan':ev.sha(OUT/'final_plan.json'),'features':ev.sha(OUT/'final/feature_hashes.json'),
        'rows':rows,'summary':ev.summarize(rows,('scenario','channel','method'),fields),
        'by_fraction':ev.summarize(rows,('scenario','channel','fraction','method'),fields),
        'contrasts':cs,'primary_success':success,'gates':gates,
        'relations':ev.summarize(relations,('method','pair','lag'),('error',)),
        'scope':'Station-balanced results. Bootstrap differences are baseline minus hybrid, clustered by station. '
                'Correlation support may differ by method. Context uses retrospective visible data.'})
    print('V20 final scored',len(rows),'primary success',success,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['prepare','infer','collect','fit','freeze-final','evaluate'])
    p.add_argument('--mode',choices=['dev','final'],default='dev');p.add_argument('--shard',type=int,default=0)
    a=p.parse_args()
    {'prepare':prepare,'infer':lambda:infer(a.mode,a.shard),'collect':lambda:collect(a.mode),
     'fit':fit,'freeze-final':freeze_final,'evaluate':evaluate_final}[a.stage]()
