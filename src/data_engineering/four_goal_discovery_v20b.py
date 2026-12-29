"""National USGS metadata discovery with the V14 quality-only acquisition workflow."""
import argparse
import hashlib
import urllib.parse
from collections import defaultdict
from pathlib import Path

import four_goal_station_acquisition_v14 as v14

base=v14.base
ROOT=v14.ROOT
CFG=ROOT/'configs/data_engineering/four_goal_discovery_v20.json'
OUT=ROOT/'data/interim/modeling/reports/four_goal_stations_v20b_discovery'
RAW=ROOT/'data/raw/four_goal_stations_v20b_discovery'
METADATA_CACHE=ROOT/'data/raw/four_goal_stations_v14b'
PREVIOUS=ROOT/'data/interim/modeling/reports/four_goal_stations_v20_discovery'
read,sha,save=base.read,base.sha,base.write


def configure():
    v14.CFG=CFG;v14.OUT=OUT;base.RAW=RAW
    def checked_plan():
        p=read(OUT/'plan.json')
        assert p['script_sha256']==sha(Path(__file__)) and p['config_sha256']==sha(CFG)
        assert p['acquisition_script_sha256']==sha(Path(v14.__file__))
        assert p['previous_plan_sha256']==sha(PREVIOUS/'plan.json')
        assert p['discovery_sha256']==sha(OUT/'national_metadata.json')
        return p
    v14.plan=checked_plan


def discover():
    # Reuse the hashed public metadata pages acquired in V14b.
    base.RAW=METADATA_CACHE
    cfg=read(CFG); prior=read(PREVIOUS/'plan.json')
    excluded=set(prior['excluded_stations'])|{r['station_id'] for r in prior['candidates']}
    reports=ROOT/'data/interim/modeling/reports'
    # Retain all original exposure exclusions and the HUC4 units of all
    # network-screened candidates that could enter the final cohort.
    huc4=set(read(reports/'four_goal_stations_v14c/plan.json')['excluded_huc4'])
    for version in ('v14c','v14e'):
        huc4.update(r['huc12'][:4] for r in read(reports/('four_goal_stations_'+version)/'candidate_freeze.json')['candidates'])
    by=defaultdict(list); pages=[]
    endpoint='https://api.waterdata.usgs.gov/ogcapi/v1/collections/combined-metadata/items'
    fields=('id,monitoring_location_id,parameter_code,unit_of_measure,begin,end,computation_identifier,'
            'data_type,sublocation_identifier,hydrologic_unit_code,state_name,country_name,primary')
    for code in base.CODES:
        params={'parameter_code':code,'computation_identifier':'Instantaneous','data_type':'Continuous values',
                'limit':5000,'f':'json','properties':fields}
        url=endpoint+'?'+urllib.parse.urlencode(params)
        for page in range(cfg['maximum_pages_per_parameter']):
            if not url:break
            data,receipt=base.fetch(url,f'metadata/{code}/page_{page:03d}')
            pages.append({'code':code,'page':page,'sha256':receipt['sha256']})
            for f in data.get('features',[]):
                p=f['properties'];sid=p.get('monitoring_location_id');h=p.get('hydrologic_unit_code') or ''
                if (not sid or not sid.startswith('USGS-') or sid in excluded or len(h)<8 or h[:4] in huc4
                    or p.get('state_name')=='California' or p.get('country_name')!='United States of America'
                    or p.get('parameter_code')!=code or p.get('data_type')!='Continuous values'
                    or p.get('unit_of_measure') not in base.UNITS[code] or not p.get('begin') or not p.get('end')):continue
                p=dict(p,computation_period_identifier='Points')
                by[sid].append(p)
            url=next((l['href'] for l in data.get('links',[]) if l.get('rel')=='next'),None)
            print('National metadata',code,page,len(data.get('features',[])),flush=True)
        if url:raise RuntimeError('National metadata page limit reached')
    candidates=[]
    for sid,ps in by.items():
        if not all(any(p['parameter_code']==c for p in ps) for c in base.CODES):continue
        selection=v14.select_series({'features':[{'properties':p} for p in ps]})
        if selection:
            p=ps[0]
            candidates.append({'station_id':sid,'state':p['state_name'],'huc12':p['hydrologic_unit_code'],
                'metadata_common_start':selection['start'],'metadata_common_end':selection['end']})
    # One candidate per HUC4, round-robin across HUC2 regions.
    regions=defaultdict(list)
    for r in sorted(candidates,key=lambda r:v14.rank(r['station_id'])):regions[r['huc12'][:2]].append(r)
    chosen=[];used=set()
    while len(chosen)<cfg['maximum_candidates']:
        added=False
        for region in sorted(regions):
            while regions[region] and regions[region][0]['huc12'][:4] in used:regions[region].pop(0)
            if regions[region]:
                r=regions[region].pop(0);chosen.append(r);used.add(r['huc12'][:4]);added=True
                if len(chosen)==cfg['maximum_candidates']:break
        if not added:break
    save(OUT/'national_metadata.json',{'pages':pages,'eligible_metadata_stations':len(candidates),
         'candidates':chosen,'target_statistics_used':False})
    save(OUT/'plan.json',{'config_sha256':sha(CFG),'script_sha256':sha(Path(__file__)),
        'acquisition_script_sha256':sha(Path(v14.__file__)),'previous_plan_sha256':sha(PREVIOUS/'plan.json'),
        'discovery_sha256':sha(OUT/'national_metadata.json'),'excluded_stations':sorted(excluded),
        'excluded_huc4':sorted(huc4),'candidates':chosen,'target_statistics_used':False})
    print('V14c national candidates',len(chosen),flush=True)
    base.RAW=RAW


if __name__=='__main__':
    configure()
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['discover','screen','freeze','acquire'])
    {'discover':discover,'screen':v14.screen,'freeze':v14.freeze_candidates,'acquire':v14.acquire}[p.parse_args().stage]()
