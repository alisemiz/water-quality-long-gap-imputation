"""Archive ERA5 reanalysis context at public USGS station coordinates."""
import argparse
import csv
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import timedelta, datetime, timezone
from pathlib import Path

from independent_basins_v10c import ROOT, read, sha, write, dt

CFG=ROOT/'configs/modeling/weather_physics_evidence_v13.json'
OUT=ROOT/'data/interim/modeling/reports/four_goal_evidence_v13'
RAW=ROOT/'data/raw/weather_research_v13'
INVENTORY=ROOT/'data/interim/modeling/reports/next_research_feasibility_v2/station_metadata_inventory.csv'


def binding():
    return {'config':sha(CFG),'script':sha(Path(__file__)),'plan':sha(OUT/'plan.json'),'locations':sha(INVENTORY)}


def prepare():
    p=read(OUT/'plan.json'); inv={r['station_id']:r for r in csv.DictReader(INVENTORY.open(encoding='utf-8-sig'))}
    windows=[]
    for w in p['windows']:
        lon,lat=json.loads(inv[w['station']]['coordinates'])
        start=dt(w['start_utc']); end=start+timedelta(days=w['days'])
        windows.append({'id':w['id'],'station':w['station'],'latitude':lat,'longitude':lon,
                        'start':start.isoformat(),'end':end.isoformat()})
    write(OUT/'weather_plan.json',{'bindings':binding(),'windows':windows,'target_values_used':False,
          'attribution':'Open-Meteo, ERA5 / Copernicus Climate Change Service (C3S), ECMWF. CC BY 4.0.'})
    print('Weather plan',len(windows),flush=True)


def acquire():
    p=read(OUT/'weather_plan.json'); assert p['bindings']==binding()
    cfg=read(CFG); records=[]
    for w in p['windows']:
        start=dt(w['start']); end=dt(w['end'])
        params={'latitude':w['latitude'],'longitude':w['longitude'],
            'start_date':(start-timedelta(days=1)).date().isoformat(),
            'end_date':end.date().isoformat(),'hourly':','.join(cfg['hourly']),
            'models':cfg['model'],'timezone':'GMT'}
        url=cfg['source']+'?'+urllib.parse.urlencode(params)
        path=RAW/(w['id']+'.json'); receipt=RAW/(w['id']+'.receipt.json')
        try:
            if path.exists() and receipt.exists():
                r=read(receipt); assert r['url']==url and r['sha256']==sha(path)
            else:
                if path.exists() or receipt.exists():raise ValueError('Incomplete weather cache')
                for attempt in range(4):
                    try:
                        with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'CEVRE-PRO-research/13'}),timeout=90) as response:
                            body=response.read(); status=response.status
                        break
                    except urllib.error.HTTPError as exc:
                        if exc.code not in (429,500,502,503,504) or attempt==3: raise
                        delay=float(exc.headers.get('Retry-After',2**attempt))
                        if delay>60: raise RuntimeError('Weather source cooldown requested') from exc
                        time.sleep(delay)
                    except urllib.error.URLError:
                        if attempt==3: raise
                        time.sleep(2**attempt)
                obj=json.loads(body)
                if 'hourly' not in obj: raise ValueError('Invalid weather response')
                RAW.mkdir(parents=True,exist_ok=True);path.write_bytes(body)
                r={'url':url,'sha256':sha(path),'http_status':status,
                   'retrieved_utc':datetime.now(timezone.utc).isoformat(),'model':cfg['model']}
                write(receipt,r)
            data=read(path)
            records.append({'window':w['id'],'status':'available','sha256':r['sha256'],
                'receipt_sha256':sha(receipt),'grid_latitude':data.get('latitude'),
                'grid_longitude':data.get('longitude'),'grid_elevation_m':data.get('elevation'),
                'units':data.get('hourly_units')})
        except (OSError,ValueError,RuntimeError) as exc:
            records.append({'window':w['id'],'status':'unresolved','error':str(exc)})
        print('Weather',w['id'],records[-1]['status'],flush=True)
    write(OUT/'weather_inventory.json',{'plan_sha256':sha(OUT/'weather_plan.json'),'records':records})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','acquire'])
    {'prepare':prepare,'acquire':acquire}[p.parse_args().stage]()
