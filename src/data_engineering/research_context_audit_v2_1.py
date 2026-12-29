"""TRAIN-only context preparation and exploratory hydrologic episode registry.

Does not load candidate magnitudes, fit models, score imputation, or change V1.
"""
import argparse
import csv
import gzip
import io
from collections import Counter, defaultdict
from datetime import timedelta, timezone
from pathlib import Path
from research_acquisition_v2_1 import (ROOT, OUT, RAW, PROCESSED, PLAN, PREVIOUS,
    np, read, write, csvwrite, digest, relative, date, jobs, jobpath, property_iterator, flags)

CONTRACT=ROOT/'configs/data_engineering/research_context_contract_v2_1.json'
START=date('2022-01-01T00:00:00Z'); END=date('2025-01-01T00:00:00Z')
N=int((END-START).total_seconds()/900)
WEATHER_VARS=['temperature','station_level_pressure','precipitation','precipitation_15_minute']
WSTART=date('2024-01-01T00:00:00Z'); WEND=END
LEGACY={'313','314','315','322','335','343','344','346'}
MODERN={'220','221','222','223','347','348'}


def prepare():
    write(CONTRACT,{
        'id':'context_and_event_audit_v2_1','scope':'TRAIN retrospective feasibility only; no model input release',
        'usgs':'finite Approved empty qualifier; exact UTC 15min grid; duplicates excluded; native units preserved',
        'weather':'UTC; raw measurement/report/source/QC codes retained; missing and -9999 remain missing',
        'weather_quality':'modern QC1 or legacy QC1/5 strict; legacy QC0/4/9 gross-only; source382 rain blank QC strict; all other codes excluded',
        'measurement_codes':'blank or trace T for rain; other rain measurement codes excluded; trace not treated as exact zero or numeric rain',
        'precipitation':'source382 hourly and 15min intervals retained separately; METAR last reported value in UTC hour, never sum intermediate running totals; require final minute>=45; last bad QC does not fall back to earlier good value',
        'weather_selection':'for rain prefer exact15min with >=50% year coverage, rank by distance; otherwise nearest available nominal hourly source; temp/pressure nearest station with any strict accepted observations; report missing support',
        'weather_asof':'observed timestamp <= query; max age90min; retrospective only, historical arrival time unknown; not a real-time availability claim',
        'pressure':'station pressure only; sea-level pressure and altimeter never substituted; no transfer to water elevation; DO physics applicability remains zero',
        'event_threshold':'per TRAIN station discharge if present else gage-height; q95 of eligible2022-2023 only; >=1000FIT cells; 2024 diagnostic episodes',
        'event_duration':'at least6 consecutive hours > threshold on15min grid; missing cell breaks run; merge runs within72h transitively',
        'event_independence':'episode grouping is operational, not proven storm independence; cross-station time-overlap+72h connected components recorded conservatively',
        'rain_match':'accepted positive precipitation or trace between onset-72h and hydro peak; spatial catchment relevance unverified, hence co-occurrence only',
        'event_window':'UTC day containing hydro peak minus15days; 30day window; centered12/15/18d full-five-channel hidden blocks and visible boundaries audited using existing TRAIN quality flags only',
        'quiet_labels':'none; absent weather/catologue evidence is unknown, not quiet',
        'physical_tolerances':'not selected; no clipping or new physical acceptance claim',
        'colab_required':False})


def quality_grade(source,qc,variable,measurement=''):
    if variable.startswith('precipitation') and measurement not in ['', 'T']:return 'excluded'
    if source in MODERN:return 'strict' if qc=='1' else 'excluded'
    if source in LEGACY:
        if qc in ['1','5']:return 'strict'
        if qc in ['0','4','9']:return 'gross_only'
    if source=='382' and variable.startswith('precipitation') and qc=='':return 'strict'
    return 'excluded'


def number(raw):
    try:
        x=float(raw)
        return x if np.isfinite(x) and x!=-9999 else None
    except (ValueError,TypeError):return None


def last_hourly(rows):
    """Keep the LAST source report, including its QC; no earlier-good fallback."""
    latest={}
    duplicates=set()
    for r in rows:
        t=date(r['observed_at_utc']);key=t.replace(minute=0,second=0,microsecond=0)
        if key not in latest or r['observed_at_utc']>latest[key]['observed_at_utc']:
            latest[key]=r;duplicates.discard(key)
        elif r['observed_at_utc']==latest[key]['observed_at_utc']:duplicates.add(key)
    return [r for k,r in sorted(latest.items()) if k not in duplicates]


def asof_indices(times,queries,max_age_seconds=5400):
    ix=np.searchsorted(times,queries,side='right')-1
    if not len(times):return np.full(len(queries),-1,dtype=int)
    safe=np.maximum(ix,0)
    return np.where((ix>=0)&((queries-times[safe])<=max_age_seconds),ix,-1)


def weather():
    assert CONTRACT.exists()
    coverage=[];normalized={};records=read(OUT/'weather_acquisition.json')['records']
    for source in records:
        if source['status']!='available':continue
        p=ROOT/source['path'];assert digest(p)==source['sha256'];gid=source['weather_station_id']
        byvar=defaultdict(list);counts={v:Counter() for v in WEATHER_VARS}
        with p.open(encoding='utf-8') as f:
            for row in csv.DictReader(f,delimiter='|'):
                t=date(row['DATE']+'Z')
                if not WSTART<=t<WEND:continue
                if row['STATION']!=gid:raise ValueError('Unexpected weather station')
                for v in WEATHER_VARS:
                    value=number(row[v]);counts[v]['rows']+=1
                    if value is None:continue
                    qc=row[v+'_Quality_Code'];src=row[v+'_Source_Code'];mc=row[v+'_Measurement_Code'];report=row[v+'_Report_Type']
                    grade=quality_grade(src,qc,v,mc);counts[v]['finite']+=1;counts[v][grade]+=1
                    byvar[v].append({'weather_station_id':gid,'variable':v,'observed_at_utc':t.isoformat(),
                        'value':value,'unit':'C' if v=='temperature' else 'hPa' if v=='station_level_pressure' else 'mm',
                        'quality_grade':grade,'quality_code':qc,'source_code':src,'measurement_code':mc,
                        'report_type':report,'source_station_id':row[v+'_Source_Station_ID'],
                        'interval_minutes':15 if v=='precipitation_15_minute' else 60 if v=='precipitation' and src=='382' else '',
                        'interval_semantics':'fixed_duration_source' if v=='precipitation_15_minute' or (v=='precipitation' and src=='382') else 'nominal_hour_running_total' if v=='precipitation' else 'instantaneous',
                        'historical_available_at':'unknown'})
        # Retain original codes and excluded records for audit; source bytes are immutable.
        rawrows=[r for v in WEATHER_VARS for r in byvar[v]]
        folder=PROCESSED/'train_context/weather';folder.mkdir(parents=True,exist_ok=True)
        dest=folder/f'{gid}.csv.gz'
        buf=io.StringIO(newline='');writer=csv.DictWriter(buf,fieldnames=list(rawrows[0]));writer.writeheader();writer.writerows(rawrows)
        body=gzip.compress(buf.getvalue().encode(),mtime=0)
        if dest.exists() and dest.read_bytes()!=body:raise FileExistsError(dest)
        dest.write_bytes(body)
        usable={}
        for v in WEATHER_VARS:
            rows=byvar[v]
            timecounts=Counter(r['observed_at_utc'] for r in rows)
            if v=='precipitation':
                # Source382 hourly intervals are fixed; METAR running totals are reduced.
                fixed=[r for r in rows if r['source_code']=='382']
                metar=last_hourly([r for r in rows if r['report_type'] in ['FM15','FM16']])
                rows=fixed+[r for r in metar if date(r['observed_at_utc']).minute>=45]
            accepted=[r for r in rows if r['quality_grade']=='strict' and timecounts[r['observed_at_utc']]==1]
            accepted.sort(key=lambda r:r['observed_at_utc']);usable[v]=accepted
            hours={date(r['observed_at_utc']).replace(minute=0,second=0,microsecond=0) for r in accepted}
            coverage.append({'weather_station_id':gid,'variable':v,'finite_records':counts[v]['finite'],
                'strict_raw_records':counts[v]['strict'],'gross_only_records':counts[v]['gross_only'],
                'excluded_records':counts[v]['excluded'],'accepted_feature_records':len(accepted),
                'unique_covered_hours':len(hours),'fraction_8784_hours':len(hours)/8784,
                'duplicate_timestamps_excluded':sum(c for c in timecounts.values() if c>1),
                'source_path':source['path'],'source_sha256':source['sha256'],'normalized_path':relative(dest),'normalized_sha256':digest(dest)})
        normalized[gid]=usable
        print('weather normalized',gid,flush=True)
    csvwrite(OUT/'weather_variable_coverage.csv',coverage)
    selections=[]
    for sid in [s['station_id'] for s in read(PLAN)['train_context']]:
        links=sorted([r for r in read(OUT/'weather_acquisition_plan.json')['rows'] if r['station_id']==sid],key=lambda r:r['rank'])
        for feature in ['temperature','station_level_pressure','rain']:
            choices=[]
            for link in links:
                gid=link['weather_station_id'];vs=['precipitation_15_minute','precipitation'] if feature=='rain' else [feature]
                for v in vs:
                    c=next(r for r in coverage if r['weather_station_id']==gid and r['variable']==v)
                    if not c['accepted_feature_records']:continue
                    if v=='precipitation_15_minute' and c['accepted_feature_records']<35136*.5:continue
                    choices.append((0 if v=='precipitation_15_minute' else 1,link['rank'],v,link,c))
            chosen=min(choices,key=lambda x:x[:3]) if choices else None
            if chosen:
                _,_,v,link,c=chosen
                selections.append({'station_id':sid,'feature':feature,'weather_station_id':link['weather_station_id'],
                    'source_variable':v,'distance_km':link['distance_km'],'accepted_feature_records':c['accepted_feature_records'],
                    'fraction_covered_hours':c['fraction_8784_hours'],'scope':'retrospective_nearby_station_only',
                    'catchment_verified':False,'physical_pressure_transfer_verified':False})
            else:selections.append({'station_id':sid,'feature':feature,'weather_station_id':'','source_variable':'','distance_km':'',
                'accepted_feature_records':0,'fraction_covered_hours':0,'scope':'unavailable_strict_quality',
                'catchment_verified':False,'physical_pressure_transfer_verified':False})
    csvwrite(OUT/'weather_feature_selection.csv',selections)
    for row in selections:
        if not row['weather_station_id']:continue
        rows=normalized[row['weather_station_id']][row['source_variable']]
        # The selected feature view contains only strict, unique, time-valid rows.
        if row['source_variable']=='precipitation':
            fixed=[r for r in rows if r['source_code']=='382']
            metar=last_hourly([r for r in rows if r['report_type'] in ['FM15','FM16']])
            rows=fixed+[r for r in metar if date(r['observed_at_utc']).minute>=45]
        timecounts=Counter(r['observed_at_utc'] for r in normalized[row['weather_station_id']][row['source_variable']])
        rows=sorted([r for r in rows if r['quality_grade']=='strict' and timecounts[r['observed_at_utc']]==1],key=lambda r:r['observed_at_utc'])
        csvwrite(PROCESSED/'train_context/selected_weather_strict'/f"{row['station_id']}_{row['feature']}.csv",rows)
    write(OUT/'weather_context_manifest.json',{'contract_sha256':digest(CONTRACT),'sources':records,
        'status':'retrospective_context_prepared','operational_arrival_times_known':False,'DO_physics_applicable_cells':0})


def hydrology():
    assert CONTRACT.exists()
    alljobs=jobs('context');summary=[];pilot=[]
    for station in read(PLAN)['train_context']:
        sid=station['station_id'];folder=PROCESSED/'train_context/hydrology';folder.mkdir(parents=True,exist_ok=True)
        for code in station['series']:
            print('normalizing hydrology',sid,code,flush=True)
            selected=[j for j in alljobs if j['station_id']==sid and j['code']==code]
            if any(read(jobpath(j)/'manifest.json')['status']!='complete' for j in selected):raise ValueError('Context acquisition incomplete')
            x=np.full(N,np.nan);ok=np.zeros(N,bool);seen=np.zeros(N,bool);duplicate=np.zeros(N,bool)
            rows=[];stats=Counter();units=Counter();times=Counter();sources={}
            for job in selected:
                mp=jobpath(job)/'manifest.json';source_ref=relative(mp);sources[source_ref]=digest(mp)
                for props,t in property_iterator(job):
                    unit=props.get('unit_of_measure');units[unit]+=1;f=flags(props)
                    valid=all(f.values()) and unit==station['series'][code]['unit_of_measure']
                    rows.append({'station_id':sid,'code':code,'time_utc':t.isoformat(),'value':props['value'],
                        'unit':unit,'eligible':valid,'approval_status':props.get('approval_status'),
                        'qualifier':props.get('qualifier'),'series_id':job['series_id'],'source_manifest':source_ref,
                        'last_modified':props.get('last_modified'),'historical_available_at':'unknown'})
                    stats['observed']+=1;stats['eligible']+=valid;times[t]+=1
                    if START<=t<END:
                        delta=(t-START).total_seconds();idx=int(delta//900)
                        if delta%900:stats['off_grid']+=1;continue
                        if seen[idx]:duplicate[idx]=True
                        seen[idx]=True;ok[idx]=valid
                        if f['numeric']:x[idx]=float(props['value'])
            ok&=~duplicate
            dest=folder/f'{sid}_{code}.npz'
            if dest.exists():
                with np.load(dest) as d:
                    if not np.array_equal(ok,d['eligible']) or not np.array_equal(x,d['values'],equal_nan=True):raise ValueError('Context differs')
            else:np.savez_compressed(dest,values=x,eligible=ok,observed=seen,duplicate=duplicate)
            # All original rows including pilot-only earlier periods, provenance retained.
            buf=io.StringIO(newline='');w=csv.DictWriter(buf,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            p=dest.with_suffix('.csv.gz');body=gzip.compress(buf.getvalue().encode(),mtime=0)
            if p.exists() and p.read_bytes()!=body:raise FileExistsError(p)
            p.write_bytes(body)
            write(dest.with_suffix('.json'),{'start_utc':START.isoformat(),'end_exclusive_utc':END.isoformat(),'grid_minutes':15,
                'native_unit':station['series'][code]['unit_of_measure'],'sources':sources,'values_sha256':digest(dest),'rows_sha256':digest(p),
                'code':code,'role':'TRAIN_context','historical_available_at':'unknown','contract_sha256':digest(CONTRACT)})
            summary.append({'station_id':sid,'code':code,'source_records':stats['observed'],'source_eligible':stats['eligible'],
                'eligible_2022_2024_grid_cells':int(ok.sum()),'grid_cells':N,'fraction_eligible':float(ok.mean()),
                'off_grid':stats['off_grid'],'duplicates':int(duplicate.sum()),'native_units':str(dict(units)),
                'path':relative(dest),'sha256':digest(dest)})
            for window in read(PREVIOUS/'pilot_frame.json')['windows']:
                if window['station_id']!=sid:continue
                begin=date(window['start_utc']);end=date(window['end_exclusive_utc'])
                accepted={r['time_utc'] for r in rows if r['eligible'] and begin<=date(r['time_utc'])<end and times[date(r['time_utc'])]==1}
                expected={ (begin+timedelta(minutes=15*i)).isoformat() for i in range(2880)}
                pilot.append({'window_id':window['window_id'],'station_id':sid,'code':code,'eligible_exact_grid':len(accepted&expected),'required_cells':2880})
            print('hydrology normalized',sid,code,int(ok.sum()),flush=True)
    csvwrite(OUT/'hydrology_coverage.csv',summary);csvwrite(OUT/'prior_pilot_hydrology_coverage.csv',pilot)


def runs(mask):
    changes=np.diff(np.r_[False,mask,False].astype(int));return list(zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)))


def episodes(values,eligible,threshold,min_steps=24,merge_steps=288):
    segments=[(int(a),int(b)) for a,b in runs(eligible&(values>threshold)) if b-a>=min_steps]
    grouped=[]
    for a,b in segments:
        if grouped and a-grouped[-1][-1][1]<=merge_steps:grouped[-1].append((a,b))
        else:grouped.append([(a,b)])
    result=[]
    for group in grouped:
        ids=np.concatenate([np.arange(a,b) for a,b in group]);peak=int(ids[np.argmax(values[ids])])
        result.append({'start':group[0][0],'end':group[-1][1],'peak':peak,'exceedance_cells':len(ids),'segments':len(group),
            'censored':group[0][0]==0 or group[-1][1]==len(values) or not eligible[group[0][0]-1] or not eligible[min(group[-1][1],len(values)-1)]})
    return result


def train_eligibility(sid):
    eligible=np.zeros((N,5),bool)
    manifest=read(ROOT/'data/processed/multistation_v1/manifest.json')
    station=next(s for s in manifest['stations'] if s['station_id']==sid and s['role']=='train')
    p=ROOT/station['output_csv'];assert digest(p)==station['output_sha256']
    with p.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            t=date(row['timestamp_utc'])
            if START<=t<END:
                delta=(t-START).total_seconds()
                if delta%900==0:eligible[int(delta//900)]=[row[c+'_target_mask']=='1' for c in ['00010','00095','00300','00400','63680']]
    return eligible


def event_registry():
    records=[];thresholds=[];support=[];alignment=[]
    weather_selection=list(csv.DictReader((OUT/'weather_feature_selection.csv').open()))
    for station in read(PLAN)['train_context']:
        sid=station['station_id'];code='00060' if '00060' in station['series'] else '00065'
        p=PROCESSED/'train_context/hydrology'/f'{sid}_{code}.npz'
        with np.load(p) as d:x=d['values'];ok=d['eligible']
        cutoff=int((WSTART-START).total_seconds()/900)
        fit=x[:cutoff][ok[:cutoff]]
        if len(fit)<1000:continue
        threshold=float(np.quantile(fit,.95));eval_ok=ok.copy();eval_ok[:cutoff]=False
        thresholds.append({'station_id':sid,'code':code,'threshold':threshold,'native_unit':station['series'][code]['unit_of_measure'],
            'fit_period':'2022-2023','fit_cells':len(fit),'quantile':.95,'evaluation_period':'2024','source_sha256':digest(p)})
        weather_path=PROCESSED/'train_context/selected_weather_strict'/f'{sid}_rain.csv'
        rain=list(csv.DictReader(weather_path.open())) if weather_path.exists() else []
        rain_times=[date(r['observed_at_utc']) for r in rain if float(r['value'])>0 or r['measurement_code']=='T']
        rain_info=next(r for r in weather_selection if r['station_id']==sid and r['feature']=='rain')
        eligibility=train_eligibility(sid)
        for index,event in enumerate(episodes(x,eval_ok,threshold)):
            onset=START+timedelta(minutes=15*event['start']);end=START+timedelta(minutes=15*event['end']);peak=START+timedelta(minutes=15*event['peak'])
            matched=[t for t in rain_times if onset-timedelta(hours=72)<=t<=peak]
            wid=f'{sid}_hydro2024_{index:03d}';begin=peak.replace(hour=0,minute=0,second=0,microsecond=0)-timedelta(days=15)
            row={'event_id':wid,'station_id':sid,'hydrology_code':code,'onset_utc':onset.isoformat(),'end_exclusive_utc':end.isoformat(),
                'peak_utc':peak.isoformat(),'peak_native_value':float(x[event['peak']]),'threshold':threshold,
                'exceedance_hours':event['exceedance_cells']/4,'merged_segments':event['segments'],'boundary_censored':event['censored'],
                'weather_station_id':rain_info['weather_station_id'],'weather_distance_km':rain_info['distance_km'],
                'positive_or_trace_rain_reports':len(matched),'evidence':'hydrologic_episode_with_nearby_rain_cooccurrence' if matched else 'hydrologic_episode_rain_evidence_unknown',
                'catchment_rainfall_verified':False,'pollution_cause_inferred':False,'independent_storm_certified':False,
                'context_source_sha256':digest(p),'window_start_utc':begin.isoformat()}
            records.append(row)
            base=int((begin-START).total_seconds()/900)
            for days in [12,15,18]:
                length=days*96;left=(2880-length)//2;a=base+left;b=a+length
                in_range=base>=0 and base+2880<=N
                hidden_ok=in_range and bool(eligibility[a:b].all())
                boundaries=in_range and bool(eligibility[base:a].all(axis=1).any()) and bool(eligibility[b:base+2880].all(axis=1).any())
                support.append({'event_id':wid,'station_id':sid,'days':days,'full_five_hidden_eligible':hidden_ok,'visible_boundaries':boundaries,
                    'eligible_mask':hidden_ok and boundaries,'rain_cooccurrence':bool(matched),'boundary_censored':event['censored']})
        # Temporal no-lookahead demonstration on2024 grid. Arrival remains unknown.
        queries=np.arange(int(WSTART.timestamp()),int(WEND.timestamp()),900,dtype=np.int64)
        for feature in ['temperature','station_level_pressure']:
            file=PROCESSED/'train_context/selected_weather_strict'/f'{sid}_{feature}.csv'
            rows=list(csv.DictReader(file.open())) if file.exists() else []
            times=np.array([int(date(r['observed_at_utc']).timestamp()) for r in rows],dtype=np.int64)
            ix=asof_indices(times,queries);valid=ix>=0
            assert not valid.any() or np.all(times[ix[valid]]<=queries[valid])
            alignment.append({'station_id':sid,'feature':feature,'query_cells':len(queries),'observed_time_asof_supported':int(valid.sum()),
                'max_age_minutes':90,'future_observation_uses':0,'historical_arrival_verified':False,'operational_eligible_cells':0})
        print('events audited',sid,flush=True)
    # Time-related events are grouped across stations; this is deliberately conservative.
    cluster=-1;group_end=None
    for r in sorted(records,key=lambda r:r['onset_utc']):
        start=date(r['onset_utc']);end=date(r['end_exclusive_utc'])+timedelta(hours=72)
        if group_end is None or start>group_end:cluster+=1
        group_end=max(group_end,end) if group_end else end
        r['cross_station_time_cluster']=f'context2024_{cluster:03d}'
    csvwrite(OUT/'event_thresholds_train_only.csv',thresholds);csvwrite(OUT/'hydrologic_episode_registry.csv',records)
    csvwrite(OUT/'event_long_block_support.csv',support);csvwrite(OUT/'weather_asof_audit.csv',alignment)
    write(OUT/'event_registry_summary.json',{'episodes':len(records),'stations':len({r['station_id'] for r in records}),
        'nearby_rain_cooccurrence_episodes':sum(bool(r['positive_or_trace_rain_reports']) for r in records),
        'uncensored_episodes':sum(not r['boundary_censored'] for r in records),'cross_station_time_clusters':cluster+1,
        'eligible_event_masks':sum(r['eligible_mask'] for r in support),
        'certified_independent_storms':0,'verified_quiet_episodes':0,'new_final_evaluations':0,
        'threshold_scope':'TRAIN2022-2023; diagnostic2024; not a final event definition','contract_sha256':digest(CONTRACT)})


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','weather','hydrology','events']);args=ap.parse_args()
    {'prepare':prepare,'weather':weather,'hydrology':hydrology,'events':event_registry}[args.stage]()
