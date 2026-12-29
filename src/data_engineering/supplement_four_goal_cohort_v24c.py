"""Supplement failed V24b quality windows with older approved periods before scoring."""
import argparse
import hashlib
import shutil
from datetime import timedelta
from pathlib import Path

import numpy as np
import four_goal_discovery_v24b as previous

d=previous.d
ROOT=d.ROOT
SOURCE=previous.OUT
OUT=d.R/'four_goal_stations_v24c'
RAW=ROOT/'data/raw/four_goal_stations_v24c'
CFG=ROOT/'configs/data_engineering/four_goal_discovery_v24c.json'
read,sha,save=d.read,d.sha,d.save


def bindings():
    return {'script':sha(Path(__file__)),'config':sha(CFG),
            'source_cohort':sha(SOURCE/'cohort_freeze.json'),
            'source_candidates':sha(SOURCE/'candidate_freeze.json'),
            'source_discovery':sha(Path(previous.__file__)),'quality':sha(Path(d.quality.__file__)),
            'fetch':sha(Path(d.base.__file__))}


def prepare():
    source=read(SOURCE/'cohort_freeze.json')
    save(OUT/'plan.json',{'bindings':bindings(),
        'scope':'Keep accepted V24b stations. Retry failed or unattempted network-screened candidates on older '
                'calendar windows. Use coverage, cadence and approval only. No model scores or target statistics.'})
    print('V24c quality supplement frozen',flush=True)


def dates(selection,cfg,attempted):
    a,b=d.base.dt(selection['start']),d.base.dt(selection['end'])
    opts=[]
    for year in range(cfg['latest_supplement_year'],cfg['earliest_supplement_year']-1,-1):
        for month in (1,4,7,10):
            t=d.base.dt(f'{year}-{month:02d}-15T00:00:00Z')
            if a<=t and t+timedelta(days=cfg['window_days'])<=b and t.isoformat() not in attempted:
                opts.append(t)
    rank=lambda t:hashlib.sha256(f"{cfg['seed']}|{t.isoformat()}".encode()).digest()
    opts.sort(key=lambda t:(-t.year,rank(t)))
    return opts[:cfg['maximum_new_periods']]


def run():
    plan=read(OUT/'plan.json');assert plan['bindings']==bindings()
    cfg=read(CFG);source=read(SOURCE/'cohort_freeze.json')
    frozen=read(SOURCE/'candidate_freeze.json')
    accepted=[];windows=[];audit=[]
    source_accepted={r['station'] for r in source['accepted']}
    source_audit={r['station']:r for r in source['quality_audit']}
    original_fetch=d.base.fetch
    d.quality.CFG=CFG
    for row in sorted(frozen['candidates'],key=lambda r:r['station_id'] not in source_accepted):
        sid=row['station_id'];receipt=OUT/'station_quality'/(sid+'.json')
        if receipt.exists():
            result=read(receipt);assert result['plan']==sha(OUT/'plan.json')
        elif sid in source_accepted:
            ww=[w for w in source['windows'] if w['station']==sid]
            result={'plan':sha(OUT/'plan.json'),'station':sid,'accepted':True,'windows':ww,
                    'source':'v24b','source_receipt':sha(SOURCE/'station_quality'/(sid+'.json'))}
            for w in ww:
                p=SOURCE/'windows'/(w['id']+'.npz');assert sha(p)==w['sha256']
                dest=OUT/'windows'/p.name;dest.parent.mkdir(parents=True,exist_ok=True)
                if dest.exists():assert sha(dest)==w['sha256']
                else:shutil.copyfile(p,dest)
            save(receipt,result)
        else:
            old=read(SOURCE/'station_quality'/(sid+'.json')) if sid in source_audit else {'attempts':[]}
            attempted={a['start'] for a in old['attempts']};options=[];attempts=[]
            # Recover already approved blocks from the immutable V24b cache.
            def cached(url,stem):
                p=previous.RAW/(stem+'.json.gz');r=previous.RAW/(stem+'.receipt.json')
                if not p.exists() or not r.exists():raise FileNotFoundError(p)
                d.base.RAW=previous.RAW
                return original_fetch(url,stem)
            for a in old['attempts']:
                if not a.get('eligible'):continue
                t=d.base.dt(a['start'])
                if any(abs((t-u).total_seconds())<(cfg['window_days']+cfg['embargo_days'])*86400 for u,_,_ in options):continue
                d.base.fetch=cached
                try:
                    x,receipts,cadence=d.quality.period(sid,row['selection'],t,cfg['window_days'])
                    assert np.all(np.isfinite(x).mean(axis=0)>=cfg['minimum_channel_coverage'])
                    options.append((t,x,receipts))
                finally:d.base.fetch=original_fetch
                if len(options)==2:break
            d.base.RAW=RAW
            for t in dates(row['selection'],cfg,attempted):
                if len(options)==2:break
                if any(abs((t-u).total_seconds())<(cfg['window_days']+cfg['embargo_days'])*86400 for u,_,_ in options):continue
                try:
                    x,receipts,cadence=d.quality.period(sid,row['selection'],t,cfg['window_days'])
                    coverage=np.isfinite(x).mean(axis=0)
                    ok=bool(np.all(coverage>=cfg['minimum_channel_coverage']) and
                            all(v is not None and v>=60 and 900%v==0 for v in cadence.values()))
                    attempts.append({'start':t.isoformat(),'coverage':coverage.tolist(),'cadence':cadence,
                                     'receipts':receipts,'eligible':ok})
                    if ok:options.append((t,x,receipts))
                except (ValueError,OSError,RuntimeError) as exc:
                    attempts.append({'start':t.isoformat(),'error':str(exc),'eligible':False})
            ww=[]
            if len(options)==2:
                for i,(t,x,receipts) in enumerate(options):
                    wid=f'{sid}_{i}';p=OUT/'windows'/(wid+'.npz');p.parent.mkdir(parents=True,exist_ok=True)
                    if p.exists():
                        with np.load(p,allow_pickle=False) as f:assert np.array_equal(f['values'],x,equal_nan=True)
                    else:np.savez_compressed(p,values=x)
                    ww.append({'id':wid,'station':sid,'huc8':row['huc12'][:8],'huc2':row['huc12'][:2],
                               'start_utc':t.isoformat(),'days':cfg['window_days'],'sha256':sha(p),
                               'source_receipts':receipts})
            result={'plan':sha(OUT/'plan.json'),'station':sid,'accepted':len(ww)==2,'windows':ww,
                    'previous_attempts':old['attempts'],'new_attempts':attempts}
            save(receipt,result)
        audit.append({'station':sid,'sha256':sha(receipt),'accepted':result['accepted']})
        if result['accepted']:
            accepted.append({'station':sid,'huc12':row['huc12']});windows.extend(result['windows'])
        print('V24c quality',sid,result['accepted'],flush=True)
        if len(accepted)>=cfg['preferred_stations']:break
    regions=sorted({a['huc12'][:2] for a in accepted})
    save(OUT/'candidate_freeze.json',{'plan_sha256':sha(OUT/'plan.json'),
        'source_candidates':sha(SOURCE/'candidate_freeze.json'),'candidates':frozen['candidates'],
        'excluded_huc8':frozen['excluded_huc8']})
    save(OUT/'cohort_freeze.json',{'plan':sha(OUT/'candidate_freeze.json'),'accepted':accepted,'windows':windows,
        'quality_audit':audit,'huc2_regions':regions,'target_statistics_used':False,'independence_certified':False,
        'meets_station_goal':len(accepted)>=cfg['minimum_stations_goal'] and len(regions)>=cfg['minimum_huc2_goal']})
    print('V24c cohort',len(accepted),'stations',len(regions),'regions',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','acquire'])
    {'prepare':prepare,'acquire':run}[p.parse_args().stage]()
