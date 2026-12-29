"""Metadata-only candidate inventory and small, explicit public-source checks."""
import argparse
import csv
import json
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from next_research_feasibility_v2 import ROOT, OUT, CODES, read, sha, put, table, rel, dt


def candidates():
    groups, files = defaultdict(list), {}
    for p in sorted((ROOT/'data/raw/usgs/station_search').rglob('parameter_*_page_*.json')):
        files[rel(p)] = sha(p)
        for f in read(p)['features']:
            v = f['properties']
            if v.get('computation_period_identifier') != 'Points' or v.get('computation_identifier') != 'Instantaneous':
                continue
            if v.get('parameter_code') not in CODES:
                continue
            row = dict(v)
            row['coordinates'] = f.get('geometry', {}).get('coordinates')
            row['source_file'] = rel(p)
            groups[v['monitoring_location_id']].append(row)
    prior = {p.name for p in (ROOT/'data/raw/usgs').glob('USGS-*')}
    roles = {s['station_id']: s['role'] for s in read(ROOT/'data/processed/multistation_v1/manifest.json')['stations']}
    development_huc4 = {str(v.get('hydrologic_unit_code', ''))[:4] for sid in roles for v in groups.get(sid, [])}
    inventory = []
    for sid, series in sorted(groups.items()):
        by_code = defaultdict(list)
        for v in series:
            by_code[v['parameter_code']].append(v)
        if len(by_code) != 5:
            continue
        # One longest metadata interval per channel; never infer continuous availability.
        selected = {}
        for code, values in by_code.items():
            valid = [v for v in values if v.get('begin_utc') and v.get('end_utc')]
            if not valid:
                break
            selected[code] = max(valid, key=lambda v: dt(v['end_utc'])-dt(v['begin_utc']))
        if len(selected) != 5:
            continue
        start = max(dt(v['begin_utc']) for v in selected.values())
        end = min(dt(v['end_utc']) for v in selected.values())
        first = selected['00010']
        huc = str(first.get('hydrologic_unit_code') or '')
        inventory.append({'station_id': sid, 'state': first.get('state_name'), 'huc12': huc,
                          'coordinates': json.dumps(first.get('coordinates')), 'prior_raw_archive_or_pilot': sid in prior,
                          'historical_role': roles.get(sid, 'prior_candidate' if sid in prior else 'metadata_only_candidate'),
                          'metadata_common_start': start.isoformat(), 'metadata_common_end': end.isoformat(),
                          'metadata_common_days_upper_bound': max(0,(end-start).days),
                          'same_huc4_as_known_station': huc[:4] in development_huc4,
                          'cadence_verified': False, 'independent_final_verified': False,
                          'source_files': ';'.join(sorted({v['source_file'] for v in selected.values()}))})
    eligible = [r for r in inventory if not r['prior_raw_archive_or_pilot'] and r['huc12'] and not r['same_huc4_as_known_station'] and r['metadata_common_days_upper_bound'] >= 730]
    eligible.sort(key=lambda r: (-r['metadata_common_days_upper_bound'],r['station_id']))
    shortlist, hucs, states = [], set(), defaultdict(int)
    for r in eligible:
        if r['huc12'][:4] in hucs or states[r['state']] >= 2:
            continue
        shortlist.append(r)
        hucs.add(r['huc12'][:4]); states[r['state']] += 1
        if len(shortlist) == 8:
            break
    table(OUT/'station_metadata_inventory.csv',inventory)
    put(OUT/'candidate_shortlist.json', {'selection_uses': 'archived metadata only; no numerical targets',
        'rule': 'five instantaneous series; >=730d intersecting metadata intervals; exclude known raw/pilot stations and known HUC4; descending metadata overlap, <=2/state, unique HUC4; first 8',
        'limitations': 'Interval intersection is an upper bound, not actual overlap/cadence/Approved support. HUC4 screen is not routed independence. Absence of local raw folder is not a complete exposure audit.',
        'status': 'needs_verification', 'candidates': shortlist, 'source_sha256':files})
    role_rows = []
    for sid in sorted(prior):
        role = roles.get(sid, 'candidate_with_prior_pilot_or_EDA')
        role_rows.append({'station_id':sid,'historical_role':role,
                         'exposure': 'fit_and_development' if role=='train' else 'validation_scores_seen' if role=='validation' else 'historical_final_126_masks_scored' if role=='final_test' else 'prior_pilot_or_EDA_values_must_be_audited',
                         'new_clean_final_eligible_now':False,
                         'permitted_now':'TRAIN pilot' if role=='train' else 'metadata_only_inventory',
                         'evidence':f'data/raw/usgs/{sid}/; data/processed/multistation_v1/manifest.json'})
    for r in shortlist:
        role_rows.append({'station_id':r['station_id'],'historical_role':'metadata_only_candidate',
                         'exposure':'no_local_station_raw_directory_found; full_access_history_needs_verification',
                         'new_clean_final_eligible_now':False,'permitted_now':'metadata and sealed availability indicators only',
                         'evidence':r['source_files']})
    table(OUT/'station_role_access_ledger.csv',role_rows)
    print('Metadata inventory:',len(inventory),'shortlist:',[r['station_id'] for r in shortlist],flush=True)


def fetch():
    split = read(ROOT/'data/processed/multistation_v1/manifest.json')
    ids = [s['station_id'] for s in split['stations'] if s['role']=='train']
    ids += [r['station_id'] for r in read(OUT/'candidate_shortlist.json')['candidates']]
    receipt = []
    for sid in ids:
        p = OUT/'source_checks'/f'{sid}_metadata.json'
        url = f'https://api.waterdata.usgs.gov/ogcapi/v0/collections/time-series-metadata/items?monitoring_location_id={sid}&f=json&limit=1000'
        rec = {'station_id':sid,'url':url,'scope':'metadata_only_no_observations'}
        try:
            if not p.exists():
                with urllib.request.urlopen(url,timeout=25) as response:
                    raw = response.read()
                    data=json.loads(raw)
                    if any(x.get('rel')=='next' for x in data.get('links',[])):
                        raise ValueError('Pagination requires separate review')
                    p.parent.mkdir(parents=True,exist_ok=True)
                    p.write_bytes(raw)
            data=read(p)
            rec.update({'status':'available','source_file':rel(p),'sha256':sha(p),
                        'feature_count':len(data['features']), 'api_timestamp':data.get('timeStamp')})
        except Exception as exc:
            rec.update({'status':'needs_verification','error':str(exc)})
        receipt.append(rec)
        print(sid,rec['status'],flush=True)
    put(OUT/'source_checks/metadata_receipt.json',receipt)


def contexts():
    rows=[]
    split=read(ROOT/'data/processed/multistation_v1/manifest.json')
    for s in split['stations']:
        if s['role']!='train': continue
        sid=s['station_id']; p=OUT/'source_checks'/f'{sid}_metadata.json'
        if not p.exists():
            features=[]
        else:
            features=[f for f in read(p)['features'] if f['properties'].get('computation_period_identifier')=='Points']
        for name,code,keywords in [('discharge','00060',[]),('gage_height','00065',[]),('precipitation','00045',['precipitation']),('barometric_pressure',None,['barometric','atmospheric pressure']),('salinity',None,['salinity'])]:
            matches=[f['properties'] for f in features if (code and f['properties'].get('parameter_code')==code) or any(k in f['properties'].get('parameter_name','').lower() for k in keywords)]
            flow_file=ROOT/'data/raw/usgs/USGS-01632900/observations/context_discharge_2024-01-08_2024-01-11.json'
            local=sid=='USGS-01632900' and name=='discharge'
            rows.append({'station_id':sid,'role':'TRAIN_only_context_development','covariate':name,
                'status':'available' if local else 'missing',
                'local_values':'289 records, 2024-01-08 to 2024-01-11 inclusive; 72h; revised archive' if local else 'not archived as audited context',
                'remote_metadata_status':'available' if matches else 'needs_verification',
                'series_ids':';'.join(v.get('id',v.get('time_series_id','')) for v in matches),
                'units':';'.join(sorted({v.get('unit_of_measure','') for v in matches})),
                'record_periods':json.dumps([(v.get('begin_utc',v.get('begin')),v.get('end_utc',v.get('end'))) for v in matches]),
                'station_match':'same_USGS_id; sublocation and hydrology still to audit',
                'distance_direction':'same site; routing not verified',
                'original_cadence':'15min verified locally for 72h' if local else 'needs_verification',
                'observed_at_utc':'source.time' if local else 'missing',
                'available_at_utc':'unknown; last_modified is not historical availability',
                'alignment':'exact UTC only; no backfill from future; rainfall interval endpoints required',
                'quality':'Approved + empty qualifier; verify on acquisition',
                'aggregation':'none', 'missingness_mask':'required_in_V2',
                'source':rel(flow_file) if local else rel(p) if p.exists() else '',
                'source_sha256':sha(flow_file) if local else sha(p) if p.exists() else '',
                'usable_for_12_to_18d_pilot':False})
        rows.append({'station_id':sid,'role':'TRAIN','covariate':'calendar_UTC','status':'available',
                     'local_values':'timestamp-derived diurnal/annual harmonics','remote_metadata_status':'not_applicable',
                     'series_ids':'timestamp_utc','units':'UTC phase','record_periods':'same as TRAIN CSV',
                     'station_match':'exact station','distance_direction':'not_applicable','original_cadence':'15min',
                     'observed_at_utc':'timestamp_utc','available_at_utc':'known deterministically',
                     'alignment':'UTC; do not relabel as solar/local time','quality':'validated grid',
                     'aggregation':'none','missingness_mask':'not_applicable','source':s['output_csv'].replace('\\','/'),
                     'source_sha256':s['output_sha256'],'usable_for_12_to_18d_pilot':True})
    table(OUT/'context_inventory.csv',rows)
    fp=ROOT/'data/raw/usgs/USGS-01632900/observations/context_discharge_2024-01-08_2024-01-11.json'
    d=read(fp); v=[f['properties'] for f in d['features']]
    times=sorted(dt(x['time']) for x in v)
    event=read(ROOT/'data/interim/stations/USGS-01632900/analysis/event_context_eda.json')
    events=[{'event_id':'smith_2024_01_09_hydrologic_candidate','station_id':'USGS-01632900',
             'status':'available','evidence_level':'coincident discharge and turbidity; cause not verified',
             'flow_records':len(v),'start_utc':times[0].isoformat(),'end_utc':times[-1].isoformat(),
             'flow_cadence_minutes':sorted({(b-a).total_seconds()/60 for a,b in zip(times,times[1:])}),
             'flow_approved_unqualified':sum(x['approval_status']=='Approved' and not x['qualifier'] for x in v),
             'flow_source':rel(fp),'flow_source_sha256':sha(fp),'primary_independent_event':False,
             'long_gap_context_sufficient':False,'rainfall_or_incident_cause':'missing',
             'evidence_doc':'docs/data_engineering/02_pilot_eda.md'}]
    for key,val in event['extremes'].items():
        events.append({'event_id':key,'station_id':'USGS-01632900','status':'needs_verification',
                       'evidence_level':'signal-only extreme candidate; not independent event',
                       'center_time_utc':val['center_time_utc'],'source':'data/interim/stations/USGS-01632900/analysis/event_context_eda.json'})
    put(OUT/'event_inventory.json',{'events':events,'verified_independent_long_gap_events':0,
        'maintenance_failure_logs':'missing','precipitation_pressure_values':'missing',
        'external_sources':[
            {'url':'https://www.ncei.noaa.gov/access/storm-events-database/','status':'available','local_station_event_join':'missing','use':'retrospective event verification; not complete absence-of-event labels'},
            {'url':'https://water.usgs.gov/water-resources/software/DOTABLES/','status':'available','applicability':'temperature, pressure, salinity/conductance and units required; no 100% hard cap'},
            {'url':'https://api.waterdata.usgs.gov/docs/ogcapi/migration/','status':'available','use':'metadata and source field semantics'}]})
    print('Context rows:',len(rows),'independent long-gap events: 0',flush=True)


def locations():
    ids=[r['station_id'] for r in read(OUT/'candidate_shortlist.json')['candidates']]
    ids += [s['station_id'] for s in read(ROOT/'data/processed/multistation_v1/manifest.json')['stations'] if s['role']=='train']
    rows=[]
    for sid in ids:
        p=OUT/'source_checks'/f'{sid}_location.json'
        url=f'https://api.waterdata.usgs.gov/ogcapi/v0/collections/monitoring-locations/items/{sid}?f=json'
        if not p.exists():
            with urllib.request.urlopen(url,timeout=25) as response: raw=response.read()
            d=json.loads(raw)
            if d.get('id')!=sid:raise ValueError('Station identity mismatch')
            p.write_bytes(raw)
        d=read(p);v=d['properties']
        rows.append({'station_id':sid,'name':v['monitoring_location_name'],'huc':v.get('hydrologic_unit_code'),
                     'coordinates':json.dumps(d.get('geometry',{}).get('coordinates')),
                     'timezone':v.get('time_zone_abbreviation'),'drainage_area':v.get('drainage_area'),
                     'url':url,'source':rel(p),'sha256':sha(p)})
        print(sid,v['monitoring_location_name'],flush=True)
    table(OUT/'location_inventory.csv',rows)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['candidates','fetch','contexts','locations'])
    args=ap.parse_args()
    globals()[args.stage]()
