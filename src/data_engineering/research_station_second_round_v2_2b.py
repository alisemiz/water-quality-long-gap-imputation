"""Second metadata-only search among distinct subbasins of archived states."""
import argparse
import csv
import json
from pathlib import Path
import research_station_expansion_v2_2 as e

OUT=e.ROOT/'data/interim/modeling/reports/next_research_station_second_round_v2_2b'
RAW=e.ROOT/'data/raw/research_v2_2b'
PLAN=e.ROOT/'configs/data_engineering/research_station_second_round_v2_2b.json'

def prepare():
    previous={s['station_id'] for s in e.read(e.PLAN)['stations']}
    previous|={s['station_id'] for s in e.read(e.ROOT/'configs/data_engineering/research_acquisition_protocol_v2_1.json')['candidates']}
    previous|=set(e.read(e.OLDOUT/'exposure_scope_audit.json')['prior_raw_station_ids'])|{'USGS-05586300'}
    rows=list(csv.DictReader((e.PREVIOUS/'station_metadata_inventory.csv').open()))
    rows=[r for r in rows if r['station_id'] not in previous and r['prior_raw_archive_or_pilot']=='False'
          and r['same_huc4_as_known_station']=='False' and float(r['metadata_common_days_upper_bound'])>=1825]
    rows.sort(key=lambda r:(-float(r['metadata_common_days_upper_bound']),r['station_id']))
    selected=[];seen=set()
    for r in rows:
        h=r['huc12'][:8]
        if h not in seen:
            selected.append({k:r[k] for k in ['station_id','state','huc12','coordinates','metadata_common_start','metadata_common_end','metadata_common_days_upper_bound','source_files']})
            seen.add(h)
        if len(selected)==24:break
    e.write(PLAN,{'version':'V2.2b','status':'frozen_before_observations',
       'rule':'next24 archived metadata candidates not in V1/V2.1/V2.2, >=5yr common metadata span, unique HUC8, no known previous HUC4; HUC8 does not prove independence',
       'inventory_sha256':e.digest(e.PREVIOUS/'station_metadata_inventory.csv'),
       'probe':'temperature Jan15-22 and Jul15-22 of latest complete common year, both median/modal exactly15min',
       'full':'only passing probe; five channels, three latest complete common years; no resampling',
       'candidate_values_policy':'sealed raw only, availability/quality/timestamps public, no target magnitude statistics or scores',
       'stations':selected,'new_final_roles_assigned':False})
    print('Second round frozen',len(selected),flush=True)

def delegate(stage):
    e.OUT=OUT;e.RAW2=RAW;e.PLAN=PLAN
    {'metadata':e.metadata,'probe':e.probe,'full':e.full,'audit':e.audit,
     'extend-prepare':e.extend_prepare,'extend-full':e.extend_full,'extend-audit':e.extend_audit}[stage]()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','metadata','probe','full','audit','extend-prepare','extend-full','extend-audit']);a=p.parse_args()
    prepare() if a.stage=='prepare' else delegate(a.stage)
