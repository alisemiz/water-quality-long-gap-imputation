"""Acquire public environmental context for the frozen V18 cohort."""
import argparse
import gzip
import hashlib
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

import four_goal_final_v18 as final
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'data_engineering'))
import independent_basins_v10c as base

ev=final.ev
OUT=final.OUT/'context'
RAW=final.ROOT/'data/raw/four_goal_context_v18'
SOURCES=[final.ROOT/('data/interim/modeling/reports/four_goal_stations_'+v) for v in ('v14','v14c','v14e')]
RAW_SOURCES=[final.ROOT/('data/raw/four_goal_stations_'+v) for v in ('v14','v14c','v14e')]


def station_metadata():
    result={}
    for out,raw in zip(SOURCES,RAW_SOURCES):
        for r in ev.read(out/'network_screen.json')['candidates']:
            sid=r.get('station_id');receipts=r.get('receipts',{})
            if r.get('status')!='candidate' or not sid:continue
            feature=raw/'network'/(sid+'_feature.json.gz')
            meta=raw/'network'/(sid+'_metadata.json.gz')
            if not feature.exists() or not meta.exists():continue
            assert ev.sha(feature)==receipts['feature'] and ev.sha(meta)==receipts['metadata']
            feat=json.loads(gzip.decompress(feature.read_bytes()))['features'][0]
            metadata=json.loads(gzip.decompress(meta.read_bytes()))['features']
            result[sid]={'coordinates':feat['geometry']['coordinates'][:2],
                'metadata': [f['properties'] for f in metadata], 'selection':r['selection'],
                'feature_sha256':ev.sha(feature),'metadata_sha256':ev.sha(meta)}
    return result


def prepare():
    plan=ev.read(final.OUT/'plan.json');assert plan['bindings']==final.bindings()
    meta=station_metadata();windows=[]
    for w in ev.read(final.COHORT/'cohort_freeze.json')['windows']:
        sid=w['station'];m=meta[sid];start=base.dt(w['start_utc']);end=start+timedelta(days=w['days'])
        hydro={}
        for code in ('00060','00065'):
            opts=[p for p in m['metadata'] if p.get('parameter_code')==code
                and p.get('computation_identifier')=='Instantaneous'
                and p.get('computation_period_identifier')=='Points' and p.get('begin') and p.get('end')
                and base.dt(p['begin'])<=start and base.dt(p['end'])>=end
                and (p.get('sublocation_identifier') or 'MAIN')==m['selection']['sublocation']]
            chosen=min(opts,key=lambda p:p['id']) if opts else None
            hydro[code]={'id':chosen['id'],'unit':chosen.get('unit_of_measure')} if chosen else None
        windows.append({'id':w['id'],'station':sid,'coordinates':m['coordinates'],'start':start.isoformat(),
            'end':end.isoformat(),'hydrology_series':hydro,'feature_sha256':m['feature_sha256'],
            'metadata_sha256':m['metadata_sha256']})
    ev.save(OUT/'plan.json',{'final_plan':ev.sha(final.OUT/'plan.json'),'script':ev.sha(Path(__file__)),
        'windows':windows,'scope':'Public ERA5 reanalysis and same-sublocation USGS hydrology. '
                                 'Context availability cannot alter cohort membership.'})
    print('V18 context plan frozen',len(windows))


def weather_fetch(w):
    cfg=ev.read(final.ROOT/'configs/modeling/weather_physics_evidence_v13.json')
    start=base.dt(w['start']);end=base.dt(w['end']);lon,lat=w['coordinates']
    params={'latitude':lat,'longitude':lon,'start_date':(start-timedelta(days=1)).date().isoformat(),
        'end_date':end.date().isoformat(),'hourly':','.join(cfg['hourly']),'models':'era5','timezone':'GMT'}
    url=cfg['source']+'?'+urllib.parse.urlencode(params)
    path=RAW/'weather'/(w['id']+'.json');receipt=path.with_suffix('.receipt.json')
    if path.exists() and receipt.exists():
        r=ev.read(receipt);assert r['url']==url and r['sha256']==ev.sha(path)
        return r
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'CEVRE-PRO-research/18'}),timeout=90) as response:
                body=response.read()
            break
        except urllib.error.HTTPError as exc:
            if exc.code not in (429,500,502,503,504) or attempt==3:raise
            delay=float(exc.headers.get('Retry-After',2**attempt))
            if delay>60:raise RuntimeError('Weather service cooldown')
            time.sleep(delay)
        except urllib.error.URLError:
            if attempt==3:raise
            time.sleep(2**attempt)
    obj=json.loads(body);units=obj['hourly_units']
    if units['surface_pressure']!='hPa' or units['temperature_2m']!='°C' or units['precipitation']!='mm':
        raise ValueError('Weather unit mismatch')
    path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(body)
    r={'url':url,'sha256':ev.sha(path),'model':'era5','retrieved_utc':datetime.now(timezone.utc).isoformat()}
    ev.save(receipt,r);return r


def hydro_fetch(w,code):
    selected=w['hydrology_series'][code]
    if not selected or not selected['unit']:return None
    series=selected['id']
    start=base.dt(w['start']);end=base.dt(w['end']);n=int((end-start).total_seconds()/900)
    params={'monitoring_location_id':w['station'],'parameter_code':code,'time_series_id':series,
        'datetime':start.isoformat().replace('+00:00','Z')+'/'+end.isoformat().replace('+00:00','Z'),
        'limit':10000,'f':'json','skipGeometry':'true',
        'properties':'time,value,unit_of_measure,approval_status,qualifier,time_series_id'}
    url=base.CONT+'?'+urllib.parse.urlencode(params);x=np.full(n,np.nan);seen=set();dup=set();hashes=[]
    for page in range(8):
        if not url:break
        data,r=base.fetch(url,f'hydrology/{w["id"]}/{code}/page_{page:02d}');hashes.append(r['sha256'])
        for feature in data.get('features',[]):
            p=feature['properties'];off=(base.dt(p['time'])-start).total_seconds()
            if not 0<=off<n*900 or off%900:continue
            i=int(off//900)
            if p.get('time_series_id')!=series or p.get('unit_of_measure')!=selected['unit']:
                raise ValueError('Hydrology series or unit mismatch')
            if i in seen:dup.add(i)
            seen.add(i)
            if p.get('approval_status')!='Approved' or p.get('qualifier') not in (None,'',[]):continue
            try:v=float(p['value'])
            except (ValueError,TypeError):continue
            if np.isfinite(v):x[i]=v
        url=next((l['href'] for l in data.get('links',[]) if l.get('rel')=='next'),None)
    if url:raise ValueError('Hydrology page limit')
    if dup:x[list(dup)]=np.nan
    return x,hashes


def acquire():
    plan=ev.read(OUT/'plan.json');assert plan['script']==ev.sha(Path(__file__))
    assert plan['final_plan']==ev.sha(final.OUT/'plan.json')
    base.RAW=RAW/'usgs';records=[]
    for w in plan['windows']:
        r={'window':w['id']}
        try:
            receipt=weather_fetch(w);r['weather']={'status':'available','sha256':receipt['sha256']}
        except (OSError,ValueError,RuntimeError) as exc:r['weather']={'status':'unresolved','error':str(exc)}
        for code in ('00060','00065'):
            try:
                result=hydro_fetch(w,code)
                if result is None:r[code]={'status':'unavailable'}
                else:
                    x,hashes=result;path=OUT/'hydrology'/(w['id']+'_'+code+'.npz')
                    path.parent.mkdir(parents=True,exist_ok=True)
                    if path.exists():
                        with np.load(path,allow_pickle=False) as f:assert np.array_equal(f['values'],x,equal_nan=True)
                    else:np.savez_compressed(path,values=x)
                    r[code]={'status':'available','sha256':ev.sha(path),'coverage':float(np.isfinite(x).mean()),
                             'pages':hashes}
            except (OSError,ValueError,RuntimeError) as exc:r[code]={'status':'unresolved','error':str(exc)}
        records.append(r);print('V18 context',w['id'],r['weather']['status'],flush=True)
    ev.save(OUT/'inventory.json',{'plan':ev.sha(OUT/'plan.json'),'records':records})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','acquire'])
    {'prepare':prepare,'acquire':acquire}[p.parse_args().stage]()
