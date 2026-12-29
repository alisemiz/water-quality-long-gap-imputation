"""Quality-only calendar-aware acquisition for the national V14c candidates."""
import argparse
import hashlib
import urllib.parse
from datetime import timedelta
from pathlib import Path

import numpy as np

import independent_basins_v10c as base

ROOT=base.ROOT
CFG=ROOT/'configs/data_engineering/four_goal_quality_v14d.json'
OUT=ROOT/'data/interim/modeling/reports/four_goal_stations_v14d'
SOURCE=ROOT/'data/interim/modeling/reports/four_goal_stations_v14c'
ORIGINAL=ROOT/'data/interim/modeling/reports/four_goal_stations_v14'
base.RAW=ROOT/'data/raw/four_goal_stations_v14d'
read,sha,save=base.read,base.sha,base.write


def bindings():
    return {'script':sha(Path(__file__)),'config':sha(CFG),
            'national_candidates':sha(SOURCE/'candidate_freeze.json'),
            'original_cohort':sha(ORIGINAL/'cohort_freeze.json'),
            'fetch_script':sha(Path(base.__file__))}


def prepare():
    save(OUT/'plan.json',{'bindings':bindings(),'scope':'No target statistics or model scores. '
        'Calendar starts cover up to three recent years, with two nonoverlapping blocks per station.'})
    print('V14d quality plan frozen')


def starts(selection):
    cfg=read(CFG);a,b=base.dt(selection['start']),base.dt(selection['end'])
    latest=b.year
    opts=[]
    for year in range(latest, max(a.year-1,latest-4),-1):
        for month in (1,4,7,10):
            t=base.dt(f'{year}-{month:02d}-15T00:00:00Z')
            if a<=t and t+timedelta(days=35)<=b:opts.append(t)
    if not opts and a+timedelta(days=35)<=b:
        opts=[a.replace(hour=0,minute=0,second=0,microsecond=0)+timedelta(days=1)]
    # Rotate seasons within each year using a fixed hash.
    opts.sort(key=lambda t:(-t.year,hashlib.sha256(f'{cfg["seed"]}|{t.isoformat()}'.encode()).hexdigest()))
    return opts[:cfg['maximum_periods_per_station']]


def period(sid,selected,start,days):
    end=start+timedelta(days=days);n=days*96;x=np.full((n,5),np.nan);receipts=[];cadence={}
    for ci,code in enumerate(base.CODES):
        series=selected['series'][code]['id']
        params={'monitoring_location_id':sid,'parameter_code':code,'time_series_id':series,
            'datetime':start.isoformat().replace('+00:00','Z')+'/'+end.isoformat().replace('+00:00','Z'),
            'limit':10000,'f':'json','skipGeometry':'true',
            'properties':'time,value,unit_of_measure,approval_status,qualifier,time_series_id'}
        url=base.CONT+'?'+urllib.parse.urlencode(params);times=[];seen=set();duplicates=set();values={}
        for page in range(8):
            if not url:break
            data,r=base.fetch(url,f'observations/{sid}/{start:%Y%m%d}/{code}/page_{page:02d}')
            receipts.append(r['sha256'])
            for feature in data.get('features',[]):
                p=feature['properties'];off=(base.dt(p['time'])-start).total_seconds()
                if not 0<=off<n*900:continue
                if p.get('time_series_id')!=series or p.get('unit_of_measure') not in base.UNITS[code]:
                    raise ValueError('Series or unit mismatch')
                times.append(off)
                if off in seen:duplicates.add(off)
                seen.add(off)
                if off%900 or p.get('approval_status')!='Approved' or p.get('qualifier') not in (None,'',[]):continue
                try:v=float(p['value'])
                except (ValueError,TypeError):continue
                if np.isfinite(v):values[int(off//900)]=v
            url=next((l['href'] for l in data.get('links',[]) if l.get('rel')=='next'),None)
        if url:raise ValueError('Continuous page limit exceeded')
        from collections import Counter
        mode=Counter(np.diff(sorted(seen))).most_common(1)
        step=int(mode[0][0]) if mode else None;cadence[code]=step
        if step is None or step<60 or 900%step:continue
        for i,v in values.items():
            if i*900 not in duplicates:x[i,ci]=v
    return x,receipts,cadence


def acquire():
    assert read(OUT/'plan.json')['bindings']==bindings()
    cfg=read(CFG);source=read(SOURCE/'candidate_freeze.json')
    accepted=[];windows=[];audit=[]
    original=read(ORIGINAL/'cohort_freeze.json')
    used={r['station'] for r in original['accepted']}
    hucs={r['huc12'][:8] for r in original['accepted']}
    for row in source['candidates']:
        sid=row['station_id'];receipt=OUT/'station_quality'/(sid+'.json')
        if receipt.exists():
            result=read(receipt);assert result['plan']==sha(OUT/'plan.json')
        else:
            options=[];attempts=[]
            for start in starts(row['selection']):
                if any(abs((start-t).total_seconds())<(cfg['window_days']+cfg['embargo_days'])*86400 for t,_,_ in options):continue
                try:
                    x,receipts,cadence=period(sid,row['selection'],start,cfg['window_days'])
                    coverage=np.isfinite(x).mean(axis=0)
                    ok=bool(np.all(coverage>=cfg['minimum_channel_coverage']) and
                            all(v is not None and v>=60 and 900%v==0 for v in cadence.values()))
                    attempts.append({'start':start.isoformat(),'coverage':coverage.tolist(),'cadence':cadence,
                                     'receipts':receipts,'eligible':ok})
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
        if result['accepted'] and sid not in used and result['huc12'][:8] not in hucs:
            accepted.append({'station':sid,'huc12':result['huc12']});windows.extend(result['windows'])
            used.add(sid);hucs.add(result['huc12'][:8])
        print('V14d quality',sid,result['accepted'],flush=True)
        if len(accepted)>=cfg['preferred_stations']:break
    for s in original['accepted']:accepted.append(s)
    windows.extend(dict(w,days=cfg['window_days']) for w in original['windows'])
    regions=sorted({s['huc12'][:2] for s in accepted})
    save(OUT/'cohort_freeze.json',{'plan_sha256':sha(OUT/'plan.json'),'quality_audit':audit,
        'accepted':accepted,'windows':windows,'huc2_regions':regions,
        'meets_station_goal':len(accepted)>=read(ROOT/'configs/data_engineering/four_goal_station_discovery_v14c.json')['minimum_stations_goal'] and len(regions)>=3,
        'target_statistics_used':False,'independence_certified':False})
    print('V14d frozen',len(accepted),'stations',len(regions),'HUC2',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','acquire'])
    {'prepare':prepare,'acquire':acquire}[p.parse_args().stage]()
