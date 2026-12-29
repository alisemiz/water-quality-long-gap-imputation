"""Discover V25 stations before any V25 model evaluation."""
import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import four_goal_discovery_v22 as old

d=old
ROOT=d.ROOT
R=d.R
OUT=R/'four_goal_stations_v25'
RAW=ROOT/'data/raw/four_goal_stations_v25'
CFG=ROOT/'configs/data_engineering/four_goal_discovery_v25.json'
read,sha,save=d.read,d.sha,d.save


def bindings():
    return {'script':sha(Path(__file__)),'config':sha(CFG),'acquisition':sha(Path(d.acquisition.__file__)),
        'quality':sha(Path(d.quality.__file__)),'fetch':sha(Path(d.base.__file__)),
        'metadata':sha(d.PRIOR/'national_metadata.json'),
        'previous':sha(R/'four_goal_stations_v24c/cohort_freeze.json'),
        'previous_plan':sha(R/'four_goal_stations_v24b/plan.json')}


def rank(s):
    return hashlib.sha256(f"{read(CFG)['seed']}|{s}".encode()).digest()


def prepare():
    cfg=read(CFG);prev=read(R/'four_goal_stations_v24b/plan.json')
    excluded=set(prev['excluded_stations'])|{r['station_id'] for r in prev['candidates']}
    exposed=set();huc8=set()
    for path in sorted(R.glob('four_goal_stations_*/cohort_freeze.json')):
        if path.parent==OUT:continue
        c=read(path)
        for w in c.get('windows',[]):
            exposed.add(w['station'])
            if w.get('huc8'):huc8.add(w['huc8'])
        for a in c.get('quality_audit',[]):
            if isinstance(a,dict) and 'station' in a:exposed.add(a['station'])
    audit=ROOT/'data/interim/modeling/reports/next_research_data_audit_v2_1/exposure_scope_audit.json'
    exposed.update(read(audit)['prior_raw_station_ids'])
    exposed.update(['USGS-01632900','USGS-02035000','USGS-02054750','USGS-05543010',
                    'USGS-04027000','USGS-02292900','USGS-11447650'])
    excluded.update(exposed);pages=[]
    for page in read(d.PRIOR/'national_metadata.json')['pages']:
        p=d.CACHE/'metadata'/page['code']/f"page_{page['page']:03d}.json.gz"
        assert sha(p)==page['sha256']
        pages.extend(json.loads(gzip.decompress(p.read_bytes())).get('features',[]))
    for f in pages:
        p=f['properties'];h=p.get('hydrologic_unit_code') or ''
        if p.get('monitoring_location_id') in exposed and len(h)>=8:huc8.add(h[:8])
    by=defaultdict(list)
    for f in pages:
        p=f['properties'];sid=p.get('monitoring_location_id');h=p.get('hydrologic_unit_code') or '';code=p.get('parameter_code')
        if (not sid or not sid.startswith('USGS-') or sid in excluded or len(h)<8 or h[:8] in huc8
            or p.get('state_name')=='California' or p.get('country_name')!='United States of America'
            or code not in d.base.CODES or p.get('unit_of_measure') not in d.base.UNITS[code]
            or p.get('computation_identifier')!='Instantaneous' or p.get('data_type')!='Continuous values'
            or not p.get('begin') or not p.get('end')):continue
        by[sid].append(dict(p,computation_period_identifier='Points'))
    d.acquisition.CFG=CFG
    regions=defaultdict(list)
    for sid,ps in by.items():
        selection=d.acquisition.select_series({'features':[{'properties':p} for p in ps]})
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
    save(OUT/'plan.json',{'bindings':bindings(),'candidates':chosen,'excluded_ids':sorted(excluded),
        'excluded_stations':sorted(exposed),'excluded_huc8':sorted(huc8),'target_statistics_used':False,
        'scope':'Prior sampled watersheds excluded. Metadata and bounded river-network screening precede quality acquisition.'})
    print('V25 metadata candidates',len(chosen),flush=True)


def checked():
    p=read(OUT/'plan.json');assert p['bindings']==bindings();return p


def screen():
    d.acquisition.CFG=CFG;d.acquisition.OUT=OUT;d.acquisition.plan=checked;d.base.RAW=RAW
    d.acquisition.screen()


def freeze():
    p=checked();net=read(OUT/'network_screen.json');assert net['plan_sha256']==sha(OUT/'plan.json')
    chosen=[];ids=set();hucs=set(p['excluded_huc8'])
    for row in sorted((r for r in net['candidates'] if r['status']=='candidate'),key=lambda r:rank(r['station_id'])):
        sid,h=row['station_id'],row['huc12'][:8]
        if h in hucs or set(row['links'])&ids or any(sid in r['links'] for r in chosen):continue
        chosen.append(row);ids.add(sid);hucs.add(h)
    save(OUT/'candidate_freeze.json',{'plan':sha(OUT/'plan.json'),'network':sha(OUT/'network_screen.json'),
        'script':sha(Path(__file__)),'candidates':chosen})
    print('V25 network candidates',len(chosen),flush=True)


def dates(selection,cfg):
    a,b=d.base.dt(selection['start']),d.base.dt(selection['end'])
    opts=[]
    for year in range(cfg['latest_year'],cfg['earliest_year']-1,-1):
        for month in (1,4,7,10):
            t=d.base.dt(f'{year}-{month:02d}-15T00:00:00Z')
            if a<=t and t+timedelta(days=cfg['window_days'])<=b:opts.append(t)
    return sorted(opts,key=lambda t:(-t.year,rank(t.isoformat())))[:cfg['maximum_periods_per_station']]


def acquire():
    checked();cfg=read(CFG);frozen=read(OUT/'candidate_freeze.json')
    assert frozen['network']==sha(OUT/'network_screen.json')
    d.base.RAW=RAW;d.quality.CFG=CFG
    accepted=[];windows=[];audit=[]
    for row in frozen['candidates']:
        sid=row['station_id'];receipt=OUT/'station_quality'/(sid+'.json')
        if receipt.exists():
            result=read(receipt);assert result['plan']==sha(OUT/'candidate_freeze.json')
        else:
            opts=[];attempts=[]
            for t in dates(row['selection'],cfg):
                if any(abs((t-u).total_seconds())<(cfg['window_days']+cfg['embargo_days'])*86400 for u,_,_ in opts):continue
                try:
                    x,receipts,cadence=d.quality.period(sid,row['selection'],t,cfg['window_days'])
                    coverage=np.isfinite(x).mean(axis=0)
                    ok=bool(np.all(coverage>=cfg['minimum_channel_coverage']) and
                            all(v is not None and v>=60 and 900%v==0 for v in cadence.values()))
                    attempts.append({'start':t.isoformat(),'coverage':coverage.tolist(),'cadence':cadence,
                                     'receipts':receipts,'eligible':ok})
                    if ok:opts.append((t,x,receipts))
                except (ValueError,OSError,RuntimeError) as exc:
                    attempts.append({'start':t.isoformat(),'error':str(exc),'eligible':False})
                if len(opts)==2:break
            ww=[]
            if len(opts)==2:
                for i,(t,x,receipts) in enumerate(opts):
                    wid=f'{sid}_{i}';p=OUT/'windows'/(wid+'.npz');p.parent.mkdir(parents=True,exist_ok=True)
                    if p.exists():
                        with np.load(p,allow_pickle=False) as f:assert np.array_equal(f['values'],x,equal_nan=True)
                    else:np.savez_compressed(p,values=x)
                    ww.append({'id':wid,'station':sid,'huc8':row['huc12'][:8],'huc2':row['huc12'][:2],
                        'start_utc':t.isoformat(),'days':cfg['window_days'],'sha256':sha(p),'source_receipts':receipts})
            result={'plan':sha(OUT/'candidate_freeze.json'),'station':sid,'accepted':len(ww)==2,
                    'windows':ww,'attempts':attempts}
            save(receipt,result)
        audit.append({'station':sid,'sha256':sha(receipt),'accepted':result['accepted']})
        if result['accepted']:
            accepted.append({'station':sid,'huc12':row['huc12']});windows.extend(result['windows'])
        print('V25 quality',sid,result['accepted'],flush=True)
        if len(accepted)>=cfg['preferred_stations']:break
    regions=sorted({r['huc12'][:2] for r in accepted})
    save(OUT/'cohort_freeze.json',{'plan':sha(OUT/'candidate_freeze.json'),'accepted':accepted,'windows':windows,
        'quality_audit':audit,'huc2_regions':regions,'target_statistics_used':False,'independence_certified':False,
        'meets_station_goal':len(accepted)>=cfg['minimum_stations_goal'] and len(regions)>=cfg['minimum_huc2_goal']})
    print('V25 cohort',len(accepted),'stations',len(regions),'regions',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','screen','freeze','acquire'])
    {'prepare':prepare,'screen':screen,'freeze':freeze,'acquire':acquire}[p.parse_args().stage]()
