"""Acquire a fresh, availability-only V20 validation cohort."""
import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import four_goal_quality_v14d as q

base=q.base
ROOT=q.ROOT
REPORTS=ROOT/'data/interim/modeling/reports'
OUT=REPORTS/'four_goal_stations_v20'
RAW=ROOT/'data/raw/four_goal_stations_v20'
CFG=ROOT/'configs/data_engineering/four_goal_discovery_v20.json'
SOURCES=[REPORTS/('four_goal_stations_'+v) for v in ('v14e','v20b_discovery')]
read,sha,save=base.read,base.sha,base.write


def bindings():
    return {'script':sha(Path(__file__)),'quality':sha(Path(q.__file__)),
        'fetch':sha(Path(base.__file__)),'config':sha(CFG),
        'prior':sha(REPORTS/'four_goal_stations_v14f/cohort_freeze.json'),
        'sources':[sha(p/'candidate_freeze.json') for p in SOURCES]}


def prepare():
    prior=read(REPORTS/'four_goal_stations_v14f/cohort_freeze.json')
    excluded={r['station'] for r in prior['quality_audit']}|{r['station'] for r in prior['accepted']}
    # V14d quality audits are carried through V14f only for its own additions.
    excluded.update(r['station'] for r in read(REPORTS/'four_goal_stations_v14d/cohort_freeze.json')['quality_audit'])
    excluded.update(read(REPORTS/'four_goal_stations_v14/plan.json')['excluded_stations'])
    hucs={w['huc8'] for w in prior['windows']}
    options=[r for p in SOURCES for r in read(p/'candidate_freeze.json')['candidates']
             if r['station_id'] not in excluded and r['huc12'][:8] not in hucs]
    rank=lambda r:hashlib.sha256(('20270120|'+r['station_id']).encode()).digest()
    regions=defaultdict(list)
    for r in sorted(options,key=rank):regions[r['huc12'][:2]].append(r)
    chosen=[];ids=set();used=set()
    while any(regions.values()):
        for region in sorted(regions):
            while regions[region]:
                r=regions[region].pop(0);sid=r['station_id'];h=r['huc12'][:8]
                if h in used or set(r['links'])&ids or any(sid in a['links'] for a in chosen):continue
                chosen.append(r);ids.add(sid);used.add(h);break
    save(OUT/'plan.json',{'bindings':bindings(),'candidates':chosen,'excluded_stations':sorted(excluded),
        'scope':'Availability-only selection. One HUC8 per station, bounded network screening. '
                'No model scores or target statistics used.'})
    print('V20 fresh candidates',len(chosen),flush=True)


def acquire():
    plan=read(OUT/'plan.json');assert plan['bindings']==bindings()
    q.CFG=CFG;base.RAW=RAW
    cfg=read(CFG);accepted=[];windows=[];audit=[]
    for row in plan['candidates']:
        sid=row['station_id'];receipt=OUT/'station_quality'/(sid+'.json')
        if receipt.exists():
            result=read(receipt);assert result['plan']==sha(OUT/'plan.json')
        else:
            options=[];attempts=[]
            for start in q.starts(row['selection']):
                if any(abs((start-t).total_seconds())<(cfg['window_days']+cfg['embargo_days'])*86400 for t,_,_ in options):continue
                try:
                    x,receipts,cadence=q.period(sid,row['selection'],start,cfg['window_days'])
                    coverage=np.isfinite(x).mean(axis=0)
                    ok=bool(np.all(coverage>=cfg['minimum_channel_coverage']) and
                            all(v is not None and v>=60 and 900%v==0 for v in cadence.values()))
                    attempts.append({'start':start.isoformat(),'coverage':coverage.tolist(),
                        'cadence':cadence,'receipts':receipts,'eligible':ok})
                    if ok:options.append((start,x,receipts))
                except (ValueError,OSError,RuntimeError) as exc:
                    attempts.append({'start':start.isoformat(),'error':str(exc),'eligible':False})
                if len(options)==2:break
            ww=[]
            if len(options)==2:
                for i,(start,x,receipts) in enumerate(options):
                    wid=f'{sid}_{i}';path=OUT/'windows'/(wid+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
                    if path.exists():
                        with np.load(path,allow_pickle=False) as f:assert np.array_equal(f['values'],x,equal_nan=True)
                    else:np.savez_compressed(path,values=x)
                    ww.append({'id':wid,'station':sid,'huc8':row['huc12'][:8],'huc2':row['huc12'][:2],
                        'start_utc':start.isoformat(),'days':cfg['window_days'],'sha256':sha(path),
                        'source_receipts':receipts})
            result={'plan':sha(OUT/'plan.json'),'station':sid,'huc12':row['huc12'],
                    'accepted':len(ww)==2,'windows':ww,'attempts':attempts}
            save(receipt,result)
        audit.append({'station':sid,'sha256':sha(receipt),'accepted':result['accepted']})
        if result['accepted']:
            accepted.append({'station':sid,'huc12':row['huc12']});windows.extend(result['windows'])
        print('V20 quality',sid,result['accepted'],flush=True)
        if len(accepted)>=cfg['preferred_stations']:break
    regions=sorted({r['huc12'][:2] for r in accepted})
    save(OUT/'cohort_freeze.json',{'plan_sha256':sha(OUT/'plan.json'),'quality_audit':audit,
        'accepted':accepted,'windows':windows,'huc2_regions':regions,'target_statistics_used':False,
        'independence_certified':False,'meets_station_goal':len(accepted)>=cfg['minimum_stations_goal']
          and len(regions)>=cfg['minimum_huc2_goal']})
    print('V20 validation cohort',len(accepted),len(regions),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','acquire'])
    {'prepare':prepare,'acquire':acquire}[p.parse_args().stage]()
