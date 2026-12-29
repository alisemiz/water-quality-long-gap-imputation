"""Station-held-out discharge/stage residual pilot and physical applicability audit."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import evaluate_four_goals_v13 as ev

ROOT, OUT, SRC = ev.ROOT, ev.OUT, ev.SRC
read, sha, save = ev.read, ev.sha, ev.save


def bindings():
    return {'script':sha(Path(__file__)),'config':sha(ev.CFG),'plan':sha(OUT/'plan.json'),
            'context_inventory':sha(OUT/'context_inventory.json'),
            'source_forecasts':sha(SRC/'forecast_hashes.json'),
            'bundle':sha(ev.forecast.v7.v5.v4.v3.BUNDLE/'bundle_manifest.json')}


def prepare():
    save(OUT/'context_analysis_plan.json',{'bindings':bindings(),
         'scope':'Retrospective common-support oxygen-only LOSO. Context values are observed historical discharge and stage.'})
    print('Context analysis plan frozen',flush=True)


def standardized(x, outside, nonnegative, clip):
    good=np.isfinite(x)&outside
    if nonnegative: good &= x>=0
    if good.sum()<48: return None
    transformed=np.full_like(x,np.nan,dtype=float)
    valid=np.isfinite(x)&((x>=0) if nonnegative else True)
    transformed[valid]=np.log1p(x[valid]) if nonnegative else x[valid]
    median=np.median(transformed[good]); mad=np.median(np.abs(transformed[good]-median))*1.4826
    return np.clip((transformed-median)/max(mad,.1),-clip,clip)


def run():
    assert read(OUT/'context_analysis_plan.json')['bindings']==bindings()
    cfg=read(ev.CFG); plan=read(OUT/'plan.json'); inv=read(OUT/'context_inventory.json')
    _,centers,scales=ev.forecast.v7.environment(); floor=-centers[2]/scales[2]
    by={(r['window'],r['code']):r for r in inv['records']}
    src_hash=read(SRC/'forecast_hashes.json')['files']; groups=[]; support=[]
    for w in plan['windows']:
        contexts=[]
        for code in ('00060','00065'):
            r=by[(w['id'],code)]
            if r['status']!='available': contexts.append(None); continue
            path=OUT/'context'/f'{w["id"]}_{code}.npz'; assert sha(path)==r['sha256']
            with np.load(path,allow_pickle=False) as f: contexts.append(f['values'])
        for frac in read(ev.forecast.CFG)['fractions']:
            name=f'forecasts/{w["id"]}_{frac:.1f}_target_only.npz'; assert sha(SRC/name)==src_hash[name]
            with np.load(SRC/name,allow_pickle=False) as f:
                x,a,y,ti=(f[k] for k in ('experts','anchor','target','time'))
            outside=np.ones(2880,dtype=bool);outside[ti]=False
            if any(c is None for c in contexts):
                support.append({'window':w['id'],'fraction':frac,'status':'missing_context'});continue
            q=standardized(contexts[0],outside,True,cfg['context_feature_clip'])
            h=standardized(contexts[1],outside,False,cfg['context_feature_clip'])
            if q is None or h is None:
                support.append({'window':w['id'],'fraction':frac,'status':'insufficient_visible_context'});continue
            valid=np.isfinite(q[ti])&np.isfinite(h[ti])&np.isfinite(y)
            coverage=float(valid.mean())
            support.append({'window':w['id'],'fraction':frac,'status':'included' if coverage>=cfg['context_minimum_coverage']
                            else 'insufficient_gap_context','coverage':coverage})
            if coverage<cfg['context_minimum_coverage']:continue
            eq=x.mean(axis=0); delta=eq-a; q=q[ti][valid]; h=h[ti][valid]; delta=delta[valid]
            features={'no_context':np.stack([np.ones_like(q),delta],axis=1),
                      'discharge':np.stack([np.ones_like(q),delta,q,q*delta],axis=1),
                      'discharge_stage':np.stack([np.ones_like(q),delta,q,q*delta,h,h*delta],axis=1)}
            groups.append({'station':w['station'],'window':w['id'],'fraction':frac,'features':features,
                           'equal':eq[valid],'anchor':a[valid],'target':y[valid]})
    stations=sorted({g['station'] for g in groups}); rows=[]; folds=[]
    if len(stations)>=3:
        for held in stations:
            train=[s for s in stations if s!=held]; tr=[g for g in groups if g['station'] in train]
            count=Counter(g['station'] for g in tr); models={}
            for method in ('no_context','discharge','discharge_stage'):
                d=tr[0]['features'][method].shape[1]; xx=np.zeros((d,d)); xy=np.zeros(d)
                for g in tr:
                    x=g['features'][method]; y=g['target']-g['equal']; weight=1/(len(train)*count[g['station']]*len(y))
                    xx+=weight*(x.T@x);xy+=weight*(x.T@y)
                models[method]=np.linalg.solve(xx+cfg['context_ridge_penalty']*np.eye(d),xy)
            folds.append({'heldout':held,'training_stations':train,'coefficients':{k:v.tolist() for k,v in models.items()}})
            for g in (g for g in groups if g['station']==held):
                predictions={'interpolation':g['anchor'],'equal_four':g['equal'],
                    **{k:g['equal']+g['features'][k]@v for k,v in models.items()}}
                for method,p in predictions.items():
                    for project in (False,True):
                        pred=np.maximum(p,floor) if project else p
                        rows.append({'station':held,'window':g['window'],'fraction':g['fraction'],
                            'method':method,'nonnegative_projection':project,'n':len(pred),
                            'nmae':float(np.abs(pred-g['target']).mean()),
                            'negative_count':int(np.sum(pred<floor))})
    summary=ev.summarize(rows,('method','nonnegative_projection'),('nmae','negative_count')) if rows else []
    save(OUT/'context_physics_scores.json',{'plan_sha256':sha(OUT/'context_analysis_plan.json'),
        'support':support,'stations':stations,'folds':folds,'rows':rows,'summary':summary,
        'saturation_applicable':False,'saturation_reason':'No matched pressure and salinity series found in metadata.',
        'historical_availability_verified':False,'sublocation_equivalence_verified':False,
        'scope':'Retrospective common-support pilot; three stations at most, no independent final. Nonnegative projection is a basic constraint.'})
    print('Context stations',len(stations),'rows',len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run'])
    {'prepare':prepare,'run':run}[p.parse_args().stage]()
