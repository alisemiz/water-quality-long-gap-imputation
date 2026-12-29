"""Acquire a new V22 cohort using public metadata and availability only."""
import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import four_goal_station_acquisition_v14 as acquisition
import four_goal_quality_v14d as quality

base = acquisition.base
ROOT = acquisition.ROOT
R = ROOT / 'data/interim/modeling/reports'
OUT = R / 'four_goal_stations_v22'
RAW = ROOT / 'data/raw/four_goal_stations_v22'
CFG = ROOT / 'configs/data_engineering/four_goal_discovery_v22.json'
CACHE = ROOT / 'data/raw/four_goal_stations_v14b'
PRIOR = R / 'four_goal_stations_v21b_discovery'
read, sha, save = base.read, base.sha, base.write


def bindings():
    return {'script': sha(Path(__file__)), 'config': sha(CFG),
            'acquisition': sha(Path(acquisition.__file__)), 'quality': sha(Path(quality.__file__)),
            'fetch': sha(Path(base.__file__)), 'metadata': sha(PRIOR/'national_metadata.json'),
            'prior_plan': sha(PRIOR/'plan.json'),
            'prior_cohort': sha(R/'four_goal_stations_v21_combined/cohort_freeze.json'),
            'prior_quality': sha(R/'four_goal_stations_v21b/cohort_freeze.json'),
            'prior_candidates': sha(R/'four_goal_stations_v21b/plan.json')}


def rank(s):
    return hashlib.sha256(f'20270122|{s}'.encode()).digest()


def prepare():
    cfg = read(CFG)
    prior = read(PRIOR/'plan.json')
    prev_plan = read(R/'four_goal_stations_v21b/plan.json')
    prev_quality = read(R/'four_goal_stations_v21b/cohort_freeze.json')
    attempted = {r['station'] for r in prev_quality['quality_audit']}
    reusable = {r['station_id']: r for r in prev_plan['candidates']
                if r['station_id'] not in attempted}
    # All earlier exposures, including metadata-screened locations, are excluded.
    known = set(prior['excluded_stations']) | set(prior['network_exposed_stations'])
    known.update(r['station_id'] for r in prev_plan['candidates'] if r['station_id'] not in reusable)
    known.update(r['station_id'] for r in read(R/'four_goal_stations_v21/plan.json')['candidates'])
    huc8 = set(prior['excluded_huc8'])
    huc8.update(r['huc12'][:8] for r in read(R/'four_goal_stations_v21_combined/cohort_freeze.json')['accepted'])
    huc4 = set(prior['excluded_huc4'])
    acquisition.CFG = CFG
    pages = read(PRIOR/'national_metadata.json')['pages']
    by = defaultdict(list)
    for page in pages:
        path = CACHE/'metadata'/page['code']/f"page_{page['page']:03d}.json.gz"
        assert sha(path) == page['sha256']
        data = json.loads(gzip.decompress(path.read_bytes()))
        for feature in data.get('features', []):
            p = feature['properties']
            sid, h, code = p.get('monitoring_location_id'), p.get('hydrologic_unit_code') or '', p.get('parameter_code')
            if (not sid or not sid.startswith('USGS-') or sid in known or sid in reusable or len(h)<8
                or h[:4] in huc4 or h[:8] in huc8 or p.get('state_name')=='California'
                or p.get('country_name')!='United States of America' or code not in base.CODES
                or p.get('unit_of_measure') not in base.UNITS[code]
                or p.get('computation_identifier')!='Instantaneous'
                or p.get('data_type')!='Continuous values' or not p.get('begin') or not p.get('end')):
                continue
            by[sid].append(dict(p, computation_period_identifier='Points'))
    options = []
    for sid, ps in by.items():
        selection = acquisition.select_series({'features':[{'properties':p} for p in ps]})
        if selection:
            p = ps[0]
            options.append({'station_id':sid, 'state':p['state_name'], 'huc12':p['hydrologic_unit_code'],
                            'metadata_common_start':selection['start'], 'metadata_common_end':selection['end']})
    # Previously screened but never quality-sampled candidates are first.
    first = sorted(reusable.values(), key=lambda r:rank(r['station_id']))
    first = [{k:r[k] for k in ('station_id','state','huc12')} for r in first
             if r['huc12'][:8] not in huc8 and r['huc12'][:4] not in huc4]
    regions = defaultdict(list)
    for r in sorted(options, key=lambda r:rank(r['station_id'])):
        regions[r['huc12'][:2]].append(r)
    chosen = list(first)
    used = {r['huc12'][:8] for r in chosen}
    while len(chosen)<cfg['maximum_candidates'] and any(regions.values()):
        for region in sorted(regions):
            while regions[region]:
                r=regions[region].pop(0); h=r['huc12'][:8]
                if h in used: continue
                chosen.append(r);used.add(h);break
            if len(chosen)>=cfg['maximum_candidates']: break
    chosen=chosen[:cfg['maximum_candidates']]
    save(OUT/'plan.json', {'bindings':bindings(), 'candidates':chosen,
         'excluded_stations':sorted(known), 'excluded_huc4':sorted(huc4), 'excluded_huc8':sorted(huc8),
         'scope':'Cached public metadata, hash-ranked candidates. Previously unattempted candidates first. '
                 'Network and availability screens precede any model scoring.'})
    print('V22 candidates',len(chosen),'unattempted screened',len(first),'other metadata eligible',len(options),flush=True)


def checked_plan():
    p=read(OUT/'plan.json')
    assert p['bindings']==bindings()
    return p


def screen():
    acquisition.CFG=CFG; acquisition.OUT=OUT; acquisition.plan=checked_plan; base.RAW=RAW
    acquisition.screen()


def freeze():
    p=checked_plan(); net=read(OUT/'network_screen.json')
    assert net['plan_sha256']==sha(OUT/'plan.json')
    chosen=[]; ids=set(); hucs=set()
    for row in sorted((r for r in net['candidates'] if r['status']=='candidate'),
                      key=lambda r:rank(r['station_id'])):
        sid,h=row['station_id'],row['huc12'][:8]
        if h in hucs or set(row['links'])&ids or any(sid in a['links'] for a in chosen):continue
        chosen.append(row);ids.add(sid);hucs.add(h)
    save(OUT/'candidate_freeze.json',{'plan_sha256':sha(OUT/'plan.json'),
         'network_sha256':sha(OUT/'network_screen.json'),'candidates':chosen,'target_statistics_used':False})
    print('V22 network-screened',len(chosen),flush=True)


def acquire():
    checked_plan()
    cfg=read(CFG); frozen=read(OUT/'candidate_freeze.json')
    assert frozen['network_sha256']==sha(OUT/'network_screen.json')
    base.RAW=RAW;quality.CFG=CFG
    accepted=[];windows=[];audit=[]
    for row in frozen['candidates']:
        sid=row['station_id'];receipt=OUT/'station_quality'/(sid+'.json')
        if receipt.exists():
            result=read(receipt);assert result['plan']==sha(OUT/'candidate_freeze.json')
        else:
            options=[];attempts=[]
            for start in quality.starts(row['selection']):
                if any(abs((start-t).total_seconds())<(cfg['window_days']+cfg['embargo_days'])*86400
                       for t,_,_ in options):continue
                try:
                    x,receipts,cadence=quality.period(sid,row['selection'],start,cfg['window_days'])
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
        print('V22 quality',sid,result['accepted'],flush=True)
        if len(accepted)>=cfg['preferred_stations']:break
    regions=sorted({r['huc12'][:2] for r in accepted})
    save(OUT/'cohort_freeze.json',{'plan':sha(OUT/'candidate_freeze.json'),'accepted':accepted,
         'windows':windows,'quality_audit':audit,'huc2_regions':regions,'target_statistics_used':False,
         'independence_certified':False,'meets_station_goal':len(accepted)>=cfg['minimum_stations_goal']
          and len(regions)>=cfg['minimum_huc2_goal']})
    print('V22 cohort',len(accepted),'stations',len(regions),'regions',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','screen','freeze','acquire'])
    {'prepare':prepare,'screen':screen,'freeze':freeze,'acquire':acquire}[parser.parse_args().stage]()
