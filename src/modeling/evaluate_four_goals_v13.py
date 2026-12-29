"""Four-goal exploratory evaluation on matched V13 forecasts."""
import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import four_goal_forecasts_v13 as forecast

ROOT, OUT, SRC = forecast.ROOT, forecast.OUT, forecast.SRC
CFG = ROOT/'configs/modeling/four_goal_analysis_v13.json'
read, sha = forecast.read, forecast.sha
CODES = ['00010','00095','00300','00400','63680']
KINDS = ['anchor_tcn','anchor_v','anchor_bigru','anchor_patch_transformer']


def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    b=(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
    if p.exists() and p.read_bytes()!=b: raise FileExistsError(p)
    if not p.exists(): p.write_bytes(b)


def bindings():
    return {'config':sha(CFG),'script':sha(Path(__file__)),
            'forecast_script':sha(ROOT/'src/modeling/four_goal_forecasts_v13.py'),
            'forecast_manifest':sha(OUT/'forecast_manifest.json'),'plan':sha(OUT/'plan.json'),
            'context_inventory':sha(OUT/'context_inventory.json'),
            'bundle':sha(forecast.v7.v5.v4.v3.BUNDLE/'bundle_manifest.json')}


def prepare():
    save(OUT/'analysis_plan.json',{'bindings':bindings(),'scope':'Exploratory, previously scored stations.'})
    print('Analysis plan frozen',flush=True)


def longest(mask):
    return max((sum(1 for _ in seq) for key,seq in itertools.groupby(mask) if key),default=0)


def daily(z,ch,ti):
    visible=np.isfinite(z[:,ch]); visible[ti]=False
    vals=z[:,ch]; out=np.empty(len(ti))
    for slot in np.unique(ti%96):
        sample=vals[visible & (np.arange(len(z))%96==slot)]
        out[ti%96==slot]=np.median(sample) if len(sample) else np.nan
    return out


def project(x,ch,floor):
    return np.maximum(x,floor[ch]) if ch in (1,2,4) else x


def metric(p,y,lo,hi,scale):
    valid=np.isfinite(y)&np.isfinite(p); ids=np.flatnonzero(valid)
    if not len(ids): return None
    a,b=p[valid],y[valid]; n=len(y)
    # Duration uses the original grid; missing truth interrupts an event.
    highp=valid&(p>hi); highy=valid&(y>hi); lowp=valid&(p<lo); lowy=valid&(y<lo)
    return {'n':len(ids),'nmae':float(np.abs(a-b).mean()),'mae_raw':float(np.abs(a-b).mean()*scale),
        'bias_raw':float((a-b).mean()*scale),'peak_error':float(abs(a.max()-b.max())),
        'dip_error':float(abs(a.min()-b.min())),
        'peak_time_hours':float(abs(int(ids[a.argmax()])-int(ids[b.argmax()]))/4),
        'dip_time_hours':float(abs(int(ids[a.argmin()])-int(ids[b.argmin()]))/4),
        'high_duration_hours':float(abs(longest(highp)-longest(highy))/4),
        'low_duration_hours':float(abs(longest(lowp)-longest(lowy))/4),
        'variance_error':float(abs(a.var()-b.var())),
        'variance_ratio':float(a.var()/b.var()) if b.var()>1e-12 else None}


def corr(a,b,minimum):
    if len(a)<minimum or min(np.std(a),np.std(b))<1e-9: return None
    return float(np.corrcoef(a,b)[0,1])


def summarize(rows,keys,fields):
    groups=defaultdict(list)
    for r in rows: groups[tuple(r[k] for k in keys)].append(r)
    out=[]
    for key,rs in sorted(groups.items()):
        stations=defaultdict(list)
        for r in rs: stations[r['station']].append(r)
        result=dict(zip(keys,key)); result['stations']=len(stations)
        for field in fields:
            values=[[r[field] for r in rr if r[field] is not None] for rr in stations.values()]
            result[field]=float(np.mean([np.mean(v) for v in values if v])) if any(values) else None
        out.append(result)
    return out


def run():
    assert read(OUT/'analysis_plan.json')['bindings']==bindings()
    cfg=read(CFG); fc=read(forecast.CFG); plan=read(OUT/'plan.json')
    hashes=read(OUT/'forecast_hashes.json'); assert hashes['manifest_sha256']==sha(OUT/'forecast_manifest.json')
    config,centers,scales=forecast.v7.environment(); floor=-centers/scales
    weights={g['parameter_code']:np.array([g['weights'][k] for k in KINDS])
             for g in config['fusion_rules']['groups'] if g['window_family']=='long'}
    cohort=ROOT/fc['cohort']; rows=[]; physical=[]; relations=[]; ablation=[]
    fields=('nmae','mae_raw','bias_raw','peak_error','dip_error','peak_time_hours','dip_time_hours',
            'high_duration_hours','low_duration_hours','variance_error','variance_ratio')
    def load(w,frac,label):
        name=f'forecasts/{w["id"]}_{frac:.1f}_{label}.npz'
        assert sha(OUT/name)==hashes['files'][name]
        with np.load(OUT/name,allow_pickle=False) as f: return {k:f[k] for k in f.files}
    for w in plan['windows']:
        path=cohort/'windows'/(w['id']+'.npz'); assert sha(path)==w['sha256']
        with np.load(path,allow_pickle=False) as f: z=(f['values']-centers)/scales
        for frac in fc['fractions']:
            n=round(len(z)*frac); left=(len(z)-n)//2; ti=np.arange(left,left+n)
            cases=[(f'single_{ch}',[ch]) for ch in range(5)]+[('all_hidden',list(range(5)))]
            if plan['ablation_blocks'][w['station']]==w['id']:
                cases += [(f'do_without_{ch}',[2]) for ch in (0,1,3,4)]
            all_predictions={}
            for label,channels in cases:
                r=load(w,frac,label); assert np.array_equal(r['time'],ti) and list(r['channels'])==channels
                assert np.allclose(r['target'],z[np.ix_(ti,channels)],equal_nan=True)
                per_method={}
                for j,ch in enumerate(channels):
                    x=r['experts'][:,:,j]; a=r['anchor'][:,j]; y=r['target'][:,j]
                    outside=np.ones(len(z),dtype=bool); outside[ti]=False
                    observed=z[outside&np.isfinite(z[:,ch]),ch]
                    lo,hi=np.quantile(observed,[.1,.9])
                    climatology=daily(z,ch,ti); climatology=np.where(np.isfinite(climatology),climatology,a)
                    raw={'interpolation':a,'daily_median':climatology,**dict(zip(KINDS,x)),
                         'equal_four':x.mean(axis=0),'v1_long_weights':weights[CODES[ch]]@x}
                    for method,rawp in raw.items():
                        p=project(rawp,ch,floor); per_method.setdefault(method,{})[ch]=p
                        met=metric(p,y,lo,hi,scales[ch])
                        if met is None: continue
                        common={'station':w['station'],'window':w['id'],'fraction':frac,'scenario':label,
                                'channel':CODES[ch],'method':method}
                        rows.append({**common,**met})
                        # pH range is a screening flag, not a universal physical bound.
                        def violations(v):
                            u=v*scales[ch]+centers[ch]
                            if ch in (1,2,4): return int(np.sum(u<0))
                            if ch==3: return int(np.sum((u<0)|(u>14)))
                            return 0
                        valid=np.isfinite(y)
                        physical.append({**common,'applicable':ch in (1,2,3,4),'n':int(valid.sum()),
                            'truth_flags':violations(y[valid]),'raw_flags':violations(rawp[valid]),
                            'projected_flags':violations(p[valid])})
                if label=='all_hidden':
                    all_predictions=per_method
                    truth=r['target']
                    for method in ('interpolation','daily_median','equal_four','v1_long_weights'):
                        pred=np.stack([per_method[method][ch] for ch in range(5)],axis=1)
                        for c,d in itertools.combinations(range(5),2):
                            for lag in read(CFG)['lags_steps']:
                                ia=np.arange(max(0,-lag),min(n,n-lag)); ib=ia+lag
                                valid=np.isfinite(truth[ia,c])&np.isfinite(truth[ib,d])
                                ia,ib=ia[valid],ib[valid]; minimum=read(CFG)['minimum_pair_points']
                                true=corr(truth[ia,c],truth[ib,d],minimum)
                                estimated=corr(pred[ia,c],pred[ib,d],minimum)
                                if true is not None and estimated is not None:
                                    relations.append({'station':w['station'],'window':w['id'],'fraction':frac,
                                        'method':method,'pair':CODES[c]+'_'+CODES[d],'lag':lag,
                                        'n':len(ia),'correlation_error':abs(estimated-true)})
            if plan['ablation_blocks'][w['station']]==w['id']:
                for method in ('interpolation','equal_four','v1_long_weights'):
                    base=next(r for r in rows if r['window']==w['id'] and r['fraction']==frac
                              and r['scenario']=='single_2' and r['method']==method)
                    for ch in (0,1,3,4):
                        alt=next(r for r in rows if r['window']==w['id'] and r['fraction']==frac
                                 and r['scenario']==f'do_without_{ch}' and r['method']==method)
                        ablation.append({'station':w['station'],'window':w['id'],'fraction':frac,'method':method,
                            'removed_channel':CODES[ch],'full_context_nmae':base['nmae'],
                            'removed_nmae':alt['nmae'],'removal_delta':alt['nmae']-base['nmae']})
    summary=summarize(rows,('scenario','channel','method'),fields)
    by_fraction=summarize(rows,('scenario','channel','fraction','method'),fields)
    rel_summary=summarize(relations,('method','pair','lag'),('correlation_error',))
    ab_summary=summarize(ablation,('method','removed_channel'),('full_context_nmae','removed_nmae','removal_delta'))
    phys_summary=[]
    pg=defaultdict(list)
    for r in physical: pg[(r['scenario'],r['channel'],r['method'])].append(r)
    for key,rs in sorted(pg.items()):
        phys_summary.append({**dict(zip(('scenario','channel','method'),key)),
            **{k:sum(r[k] for r in rs) for k in ('n','truth_flags','raw_flags','projected_flags')},
            'applicable':rs[0]['applicable']})
    contrasts=[]; rng=np.random.default_rng(read(CFG)['seed'])
    for ch in CODES:
        for method in ('equal_four','v1_long_weights'):
            stations=sorted({r['station'] for r in rows}); delta=[]; baseline=[]
            for s in stations:
                def avg(m): return np.mean([r['nmae'] for r in rows if r['station']==s and
                    r['scenario']=='single_'+str(CODES.index(ch)) and r['channel']==ch and r['method']==m])
                a,b=avg('interpolation'),avg(method); baseline.append(a);delta.append(a-b)
            delta=np.array(delta); baseline=np.array(baseline)
            ix=rng.integers(0,len(delta),size=(read(CFG)['bootstrap_replicates'],len(delta)))
            contrasts.append({'channel':ch,'method':method,'relative_gain':float(delta.mean()/baseline.mean()),
                'station_wins':int(np.sum(delta>0)),'stations':len(delta),
                'paired_station_bootstrap_95':np.quantile(delta[ix].mean(axis=1),[.025,.975]).tolist()})
    save(OUT/'scores.json',{'analysis_plan_sha256':sha(OUT/'analysis_plan.json'),
        'forecast_hashes_sha256':sha(OUT/'forecast_hashes.json'),'rows':rows,'summary':summary,
        'by_fraction':by_fraction,'point_contrasts':contrasts,'physical_summary':phys_summary,
        'relation_summary':rel_summary,'ablation_summary':ab_summary,
        'scope':'Retrospective exploratory; station bootstrap is descriptive. No fresh independent final.'})
    save(OUT/'relations_and_ablation.json',{'relations':relations,'ablation':ablation,'physical':physical})
    print('Scored',len(rows),'rows;',len(relations),'correlation checks',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run'])
    {'prepare':prepare,'run':run}[p.parse_args().stage]()
