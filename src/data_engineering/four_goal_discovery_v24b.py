"""V24 supplemental discovery with HUC8 and network exclusions."""
import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import four_goal_discovery_v24 as v24

d=v24.d
OUT=d.R/'four_goal_stations_v24b'
CFG=d.ROOT/'configs/data_engineering/four_goal_discovery_v24b.json'
RAW=d.ROOT/'data/raw/four_goal_stations_v24b'
original_bindings=v24.bindings
v24.OUT=OUT;v24.CFG=CFG;v24.RAW=RAW


def bindings():
    return {**original_bindings(),'adapter':d.sha(Path(__file__)),
            'prior_discovery':d.sha(d.R/'four_goal_stations_v24/plan.json')}


v24.bindings=bindings


def prepare():
    cfg=d.read(CFG);prior=d.read(d.OUT/'plan.json');frozen=d.read(d.OUT/'candidate_freeze.json')
    known=set(prior['excluded_stations'])|{r['station_id'] for r in prior['candidates']}
    huc8=set(frozen['excluded_huc8'])|{r['huc12'][:8] for r in prior['candidates']}
    pages=[]
    for page in d.read(d.PRIOR/'national_metadata.json')['pages']:
        p=d.CACHE/'metadata'/page['code']/f"page_{page['page']:03d}.json.gz"
        assert d.sha(p)==page['sha256']
        pages.extend(json.loads(gzip.decompress(p.read_bytes())).get('features',[]))
    # Exclude HUC8 units of all identifiable prior locations in the metadata cache.
    for feat in pages:
        x=feat['properties'];h=x.get('hydrologic_unit_code') or ''
        if x.get('monitoring_location_id') in known and len(h)>=8:huc8.add(h[:8])
    d.acquisition.CFG=CFG
    by=defaultdict(list)
    for feat in pages:
        x=feat['properties'];sid=x.get('monitoring_location_id');h=x.get('hydrologic_unit_code') or ''
        code=x.get('parameter_code')
        if (not sid or not sid.startswith('USGS-') or sid in known or len(h)<8 or h[:8] in huc8
            or x.get('state_name')=='California' or x.get('country_name')!='United States of America'
            or code not in d.base.CODES or x.get('unit_of_measure') not in d.base.UNITS[code]
            or x.get('computation_identifier')!='Instantaneous' or x.get('data_type')!='Continuous values'
            or not x.get('begin') or not x.get('end')):continue
        by[sid].append(dict(x,computation_period_identifier='Points'))
    regions=defaultdict(list)
    rank=lambda sid:hashlib.sha256(f"{cfg['seed']}|{sid}".encode()).digest()
    for sid,ps in by.items():
        if d.acquisition.select_series({'features':[{'properties':p} for p in ps]}):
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
    d.save(OUT/'plan.json',{'bindings':bindings(),'candidates':chosen,'excluded_stations':sorted(known),
        'excluded_huc8':sorted(huc8),'excluded_huc4':[],
        'scope':'HUC8 and bounded network exclusions. HUC4 exclusion relaxed before new model scoring. '
                'V24 original metadata-only plan had insufficient candidate support.'})
    print('V24b metadata candidates',len(chosen),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','screen','freeze','acquire'])
    {'prepare':prepare,'screen':v24.screen,'freeze':v24.freeze,'acquire':v24.acquire}[p.parse_args().stage]()
