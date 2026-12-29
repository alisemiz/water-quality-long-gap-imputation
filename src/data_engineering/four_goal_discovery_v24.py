"""Discover a fresh V24 cohort from hashed USGS metadata and quality-only observations."""
import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import four_goal_discovery_v22 as old

d=old
ROOT=d.ROOT
R=d.R
OUT=R/'four_goal_stations_v24'
RAW=ROOT/'data/raw/four_goal_stations_v24'
CFG=ROOT/'configs/data_engineering/four_goal_discovery_v24.json'
read,sha,save=d.read,d.sha,d.save


def bindings():
    return {'script':sha(Path(__file__)),'config':sha(CFG),'previous_discovery':sha(Path(d.__file__)),
            'previous_cohort':sha(R/'four_goal_stations_v22/cohort_freeze.json'),
            'previous_freeze':sha(R/'four_goal_stations_v22/candidate_freeze.json'),
            'previous_quality':sha(R/'four_goal_stations_v22/verification.json'),
            'metadata':sha(d.PRIOR/'national_metadata.json')}


def prepare():
    cfg=read(CFG);prior=read(d.OUT/'plan.json');frozen=read(d.OUT/'candidate_freeze.json')
    known=set(prior['excluded_stations'])
    known.update(r['station_id'] for r in prior['candidates'])
    huc8=set(frozen['excluded_huc8'])|{r['huc12'][:8] for r in prior['candidates']}
    huc4=set(prior['excluded_huc4'])
    d.acquisition.CFG=CFG
    by=defaultdict(list)
    for page in read(d.PRIOR/'national_metadata.json')['pages']:
        p=d.CACHE/'metadata'/page['code']/f"page_{page['page']:03d}.json.gz"
        assert sha(p)==page['sha256']
        for feat in json.loads(gzip.decompress(p.read_bytes())).get('features',[]):
            x=feat['properties'];sid=x.get('monitoring_location_id');h=x.get('hydrologic_unit_code') or ''
            code=x.get('parameter_code')
            if (not sid or not sid.startswith('USGS-') or sid in known or len(h)<8 or h[:4] in huc4 or h[:8] in huc8
                or x.get('state_name')=='California' or x.get('country_name')!='United States of America'
                or code not in d.base.CODES or x.get('unit_of_measure') not in d.base.UNITS[code]
                or x.get('computation_identifier')!='Instantaneous' or x.get('data_type')!='Continuous values'
                or not x.get('begin') or not x.get('end')):continue
            by[sid].append(dict(x,computation_period_identifier='Points'))
    regions=defaultdict(list)
    rank=lambda sid:hashlib.sha256(f"{cfg['seed']}|{sid}".encode()).digest()
    for sid,ps in by.items():
        selection=d.acquisition.select_series({'features':[{'properties':x} for x in ps]})
        if selection:
            p=ps[0];row={'station_id':sid,'state':p['state_name'],'huc12':p['hydrologic_unit_code']}
            regions[row['huc12'][:2]].append(row)
    for a in regions.values():a.sort(key=lambda r:rank(r['station_id']))
    chosen=[];used=set()
    while len(chosen)<cfg['maximum_candidates'] and any(regions.values()):
        for region in sorted(regions):
            while regions[region]:
                r=regions[region].pop(0);h=r['huc12'][:8]
                if h in used:continue
                chosen.append(r);used.add(h);break
            if len(chosen)>=cfg['maximum_candidates']:break
    save(OUT/'plan.json',{'bindings':bindings(),'candidates':chosen,'excluded_stations':sorted(known),
         'excluded_huc8':sorted(huc8),'excluded_huc4':sorted(huc4),
         'scope':'Availability-only candidates from hashed public metadata. Prior V22 candidates and watersheds excluded.'})
    print('V24 metadata candidates',len(chosen),flush=True)


def checked():
    p=read(OUT/'plan.json');assert p['bindings']==bindings();return p


def screen():
    d.acquisition.CFG=CFG;d.acquisition.OUT=OUT;d.acquisition.plan=checked;d.base.RAW=RAW
    d.acquisition.screen()


def freeze():
    p=checked();net=read(OUT/'network_screen.json');assert net['plan_sha256']==sha(OUT/'plan.json')
    rank=lambda sid:hashlib.sha256(f"{read(CFG)['seed']}|{sid}".encode()).digest()
    chosen=[];ids=set();hucs=set(p['excluded_huc8'])
    for row in sorted((r for r in net['candidates'] if r['status']=='candidate'),key=lambda r:rank(r['station_id'])):
        sid,h=row['station_id'],row['huc12'][:8]
        if h in hucs or set(row['links'])&ids or any(sid in a['links'] for a in chosen):continue
        chosen.append(row);ids.add(sid);hucs.add(h)
    save(OUT/'candidate_freeze.json',{'plan_sha256':sha(OUT/'plan.json'),'network_sha256':sha(OUT/'network_screen.json'),
         'script_sha256':sha(Path(__file__)),'excluded_huc8':p['excluded_huc8'],'candidates':chosen,
         'target_statistics_used':False})
    print('V24 screened candidates',len(chosen),flush=True)


def acquire():
    checked();cfg=read(CFG);frozen=read(OUT/'candidate_freeze.json')
    assert frozen['network_sha256']==sha(OUT/'network_screen.json')
    d.base.RAW=RAW;d.quality.CFG=CFG
    accepted=[];windows=[];audit=[]
    for row in frozen['candidates']:
        sid=row['station_id'];receipt=OUT/'station_quality'/(sid+'.json')
        if receipt.exists():
            result=read(receipt);assert result['plan']==sha(OUT/'candidate_freeze.json')
        else:
            options=[];attempts=[]
            for start in d.quality.starts(row['selection']):
                if any(abs((start-t).total_seconds())<(cfg['window_days']+cfg['embargo_days'])*86400
                       for t,_,_ in options):continue
                try:
                    x,receipts,cadence=d.quality.period(sid,row['selection'],start,cfg['window_days'])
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
                               'start_utc':start.isoformat(),'days':cfg['window_days'],
                               'sha256':sha(path),'source_receipts':receipts})
            result={'plan':sha(OUT/'candidate_freeze.json'),'station':sid,'huc12':row['huc12'],
                    'accepted':len(ww)==2,'windows':ww,'attempts':attempts}
            save(receipt,result)
        audit.append({'station':sid,'sha256':sha(receipt),'accepted':result['accepted']})
        if result['accepted']:
            accepted.append({'station':sid,'huc12':row['huc12']});windows.extend(result['windows'])
        print('V24 quality',sid,result['accepted'],flush=True)
        if len(accepted)>=cfg['preferred_stations']:break
    regions=sorted({r['huc12'][:2] for r in accepted})
    save(OUT/'cohort_freeze.json',{'plan':sha(OUT/'candidate_freeze.json'),'accepted':accepted,
         'windows':windows,'quality_audit':audit,'huc2_regions':regions,'target_statistics_used':False,
         'independence_certified':False,'meets_station_goal':len(accepted)>=cfg['minimum_stations_goal']
          and len(regions)>=cfg['minimum_huc2_goal']})
    print('V24 cohort',len(accepted),'stations',len(regions),'regions',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','screen','freeze','acquire'])
    {'prepare':prepare,'screen':screen,'freeze':freeze,'acquire':acquire}[p.parse_args().stage]()
