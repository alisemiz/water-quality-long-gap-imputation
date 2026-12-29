"""Metadata-first search for additional five-channel 15-minute stations.

Only source timestamps/quality/finite flags leave the sealed observation worker.
"""
import argparse
import csv
import json
import http.client
import statistics
import time
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import timedelta
from pathlib import Path
from research_acquisition_v2_1 import ROOT,PREVIOUS,RAW,OUT as OLDOUT,CODES,np,read,write,csvwrite,digest,relative,date,source_file,request,flags,count_support

SOURCE_REQUEST=request
def request(url):
    for attempt in range(4):
        try:return SOURCE_REQUEST(url)
        except (http.client.RemoteDisconnected,ConnectionResetError):
            if attempt==3:raise
            time.sleep(2**attempt)

OUT=ROOT/'data/interim/modeling/reports/next_research_station_expansion_v2_2'
RAW2=ROOT/'data/raw/research_v2_2'
PLAN=ROOT/'configs/data_engineering/research_station_expansion_v2_2.json'
BASE='https://api.waterdata.usgs.gov/ogcapi/v1/collections/continuous/items'

def prepare():
    old={r['station_id'] for r in read(ROOT/'configs/data_engineering/research_acquisition_protocol_v2_1.json')['candidates']}
    prior=set(read(OLDOUT/'exposure_scope_audit.json')['prior_raw_station_ids'])
    rows=list(csv.DictReader((PREVIOUS/'station_metadata_inventory.csv').open()))
    rows=[r for r in rows if r['station_id'] not in old|prior|{'USGS-05586300'} and r['prior_raw_archive_or_pilot']=='False'
          and r['same_huc4_as_known_station']=='False' and float(r['metadata_common_days_upper_bound'])>=1095]
    rows.sort(key=lambda r:(-float(r['metadata_common_days_upper_bound']),r['station_id']))
    seen={r['huc12'][:4] for r in read(PREVIOUS/'candidate_shortlist.json')['candidates']}
    selected=[]
    for r in rows:
        h=r['huc12'][:4]
        if h not in seen:selected.append({k:r[k] for k in ['station_id','state','huc12','coordinates','metadata_common_start','metadata_common_end','metadata_common_days_upper_bound','source_files']});seen.add(h)
        if len(selected)==24:break
    write(PLAN,{'version':'V2.2','status':'frozen_metadata_only_before_observation_fetch',
       'rule':'top24 by archived common metadata days, unique HUC4, no previous raw/pilot/V2.1 candidates, >=1095 metadata days; HUC4 is not independence proof',
       'archived_inventory_sha256':digest(PREVIOUS/'station_metadata_inventory.csv'),
       'probe':'temperature 00010, Jan15-22 and Jul15-22 in latest complete common calendar year capped at2024; need source median/modal15min in both probes',
       'full':'only probe-supported stations, five channels, three latest complete common years; exact source series/sublocation, no resampling',
       'quality':'finite Approved unqualified correct unit; support uses 30d, 12-18d, 7 patterns, 7d embargo',
       'candidate_values_policy':'logical sealed raw store; only cadence, finite/quality and support counts exposed; no numerical target summaries or model scoring',
       'selection_status':'metadata candidates only; no new final role','stations':selected})
    print('Frozen',len(selected),'new station metadata IDs',flush=True)

def metadata():
    rows=[]
    def one(s):
        sid=s['station_id'];url=f'https://api.waterdata.usgs.gov/ogcapi/v0/collections/time-series-metadata/items?monitoring_location_id={sid}&f=json&limit=1000'
        p=RAW2/'metadata'/f'{sid}.json'
        try:
            data=json.loads(source_file(url,p));features=[f['properties'] for f in data['features'] if f['properties'].get('computation_period_identifier')=='Points' and f['properties'].get('computation_identifier')=='Instantaneous']
            groups=defaultdict(lambda:defaultdict(list))
            for v in features:
                if v['parameter_code'] in CODES:groups[v.get('sublocation_identifier') or 'MAIN'][v['parameter_code']].append(v)
            options=[]
            for group,bycode in groups.items():
                if not all(c in bycode for c in CODES):continue
                chosen={c:max(bycode[c],key=lambda v:((date(v['end_utc'])-date(v['begin_utc'])).total_seconds(),v['id'])) for c in CODES}
                start=max(date(v['begin_utc']) for v in chosen.values());end=min(date(v['end_utc']) for v in chosen.values())
                options.append(((end-start).total_seconds(),group,chosen,start,end))
            if not options:return {'station_id':sid,'status':'no_common_five_series','metadata_path':relative(p),'metadata_sha256':digest(p)}
            _,group,chosen,start,end=max(options,key=lambda x:(x[0],x[1]))
            last=min(2024,end.year-1);years=list(range(last-2,last+1))
            if date(f'{years[0]}-01-01T00:00:00Z')<start:return {'station_id':sid,'status':'less_than_three_complete_years','metadata_path':relative(p),'metadata_sha256':digest(p)}
            return {'station_id':sid,'status':'metadata_five_series','sublocation':group,'years':years,'common_start':start.isoformat(),'common_end':end.isoformat(),
                    'series':{c:{k:v.get(k) for k in ['id','unit_of_measure','parameter_code','begin_utc','end_utc','sublocation_identifier']} for c,v in chosen.items()},
                    'metadata_path':relative(p),'metadata_sha256':digest(p)}
        except Exception as exc:return {'station_id':sid,'status':'metadata_error','error':type(exc).__name__+': '+str(exc)}
    with ThreadPoolExecutor(max_workers=3) as pool:
        fs=[pool.submit(one,s) for s in read(PLAN)['stations']]
        for f in as_completed(fs):
            r=f.result();rows.append(r);print('metadata',r['station_id'],r['status'],flush=True)
    write(OUT/'metadata_screen.json',{'plan_sha256':digest(PLAN),'stations':sorted(rows,key=lambda r:r['station_id'])})

def fetch_job(s,code,begin,end,label,kind):
    sid=s['station_id'];series=s['series'][code]
    folder=RAW2/'sealed_observations'/sid/code/label;mp=folder/'manifest.json'
    params={'monitoring_location_id':sid,'parameter_code':code,'time_series_id':series['id'],'datetime':begin+'/'+end,
        'limit':50000,'f':'json','skipGeometry':'true','properties':'time,value,unit_of_measure,approval_status,qualifier,time_series_id'}
    import urllib.parse,gzip,hashlib
    url=BASE+'?'+urllib.parse.urlencode(params)
    manifest=read(mp) if mp.exists() else {'station_id':sid,'code':code,'start':begin,'end_exclusive':end,'series_id':series['id'],'status':'running','pages':[]}
    if any(manifest[k]!=v for k,v in [('station_id',sid),('code',code),('start',begin),('end_exclusive',end),('series_id',series['id'])]):raise ValueError('Job identity differs')
    index=0
    try:
        while url:
            index+=1
            if index>30:raise ValueError('Page budget')
            p=folder/f'page_{index:04d}.json.gz'
            if len(manifest['pages'])>=index:
                old=manifest['pages'][index-1]
                if old['url']!=url or digest(p)!=old['sha256']:raise ValueError('Cached page changed')
                body=gzip.decompress(p.read_bytes())
                if hashlib.sha256(body).hexdigest()!=old['decoded_sha256']:raise ValueError('Cached decode changed')
            else:
                body,info=request(url);folder.mkdir(parents=True,exist_ok=True)
                p.write_bytes(gzip.compress(body,mtime=0))
                manifest['pages'].append({'url':url,'file':p.name,'sha256':digest(p),'decoded_sha256':hashlib.sha256(body).hexdigest(),'http':info})
                write(mp,manifest,mutable=True)
            data=json.loads(body)
            url=next((x['href'] for x in data.get('links',[]) if x.get('rel')=='next'),None)
        manifest['status']='complete';manifest.pop('error',None);write(mp,manifest,mutable=True)
    except Exception as exc:
        manifest['status']='incomplete';manifest['error']=type(exc).__name__+': '+str(exc);write(mp,manifest,mutable=True)
    return {'station_id':sid,'code':code,'label':label,'kind':kind,'status':manifest['status'],'manifest':relative(mp)}

def observations(sid,code,label):
    import gzip,hashlib
    mp=RAW2/'sealed_observations'/sid/code/label/'manifest.json';m=read(mp)
    if m['status']!='complete':raise ValueError('Incomplete observations')
    start=date(m['start']);end=date(m['end_exclusive'])
    for page in m['pages']:
        p=mp.parent/page['file'];assert digest(p)==page['sha256']
        body=gzip.decompress(p.read_bytes());assert hashlib.sha256(body).hexdigest()==page['decoded_sha256']
        for f in json.loads(body)['features']:
            v=f['properties'];t=date(v['time'])
            if start<=t<end:
                if v['time_series_id']!=m['series_id']:raise ValueError('Unexpected series')
                yield v,t

def probe():
    candidates=[s for s in read(OUT/'metadata_screen.json')['stations'] if s['status']=='metadata_five_series']
    tasks=[]
    for s in candidates:
        y=s['years'][-1]
        for month in [1,7]:tasks.append((s,'00010',f'{y}-{month:02d}-15T00:00:00Z',f'{y}-{month:02d}-22T00:00:00Z',f'probe_{y}_{month:02d}','probe'))
    results=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        fs=[pool.submit(fetch_job,*task) for task in tasks]
        for f in as_completed(fs):
            r=f.result();results.append(r);print('probe fetch',r['station_id'],r['label'],r['status'],flush=True)
    audit=[]
    for r in sorted(results,key=lambda r:(r['station_id'],r['label'])):
        if r['status']!='complete':audit.append({**r,'records':0,'median_cadence_minutes':'','modal_cadence_minutes':'','approved_unqualified_finite':0});continue
        times=[];quality=0
        for v,t in observations(r['station_id'],r['code'],r['label']):times.append(t);quality+=all(flags(v).values())
        unique=sorted(set(times));deltas=[(b-a).total_seconds()/60 for a,b in zip(unique,unique[1:])]
        audit.append({**r,'records':len(times),'median_cadence_minutes':statistics.median(deltas) if deltas else None,
                      'modal_cadence_minutes':Counter(deltas).most_common(1)[0][0] if deltas else None,'approved_unqualified_finite':quality})
    csvwrite(OUT/'probe_cadence.csv',audit)
    accepted=[]
    for s in candidates:
        rs=[r for r in audit if r['station_id']==s['station_id']]
        if len(rs)==2 and all(r['status']=='complete' and r['median_cadence_minutes']==15 and r['modal_cadence_minutes']==15 for r in rs):accepted.append(s)
    write(OUT/'full_acquisition_plan.json',{'status':'frozen_after_timestamp_only_probe','accepted':accepted,
          'rule':'both Jan and Jul source temperature probe modal and median15min; no target magnitude summaries','probe_audit_sha256':digest(OUT/'probe_cadence.csv')})
    print('15-minute probe-supported',len(accepted),'of',len(candidates),flush=True)

def full():
    accepted=read(OUT/'full_acquisition_plan.json')['accepted'];tasks=[]
    for s in accepted:
        for y in s['years']:
            for code in CODES:tasks.append((s,code,f'{y}-01-01T00:00:00Z',f'{y+1}-01-01T00:00:00Z',str(y),'full'))
    results=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        fs=[pool.submit(fetch_job,*task) for task in tasks]
        for f in as_completed(fs):
            r=f.result();results.append(r);print('full fetch',r['station_id'],r['code'],r['label'],r['status'],flush=True)
    write(OUT/'full_acquisition.json',{'complete':sum(r['status']=='complete' for r in results),'total':len(tasks),'jobs':sorted(results,key=lambda r:(r['station_id'],r['code'],r['label']))},mutable=True)

def audit():
    accepted=read(OUT/'full_acquisition_plan.json')['accepted'];results=[];support=[]
    acquisition=read(OUT/'full_acquisition.json')
    if acquisition['complete']!=acquisition['total']:
        raise ValueError('Full support audit requires every source job complete')
    for s in accepted:
        sid=s['station_id'];start=date(f"{s['years'][0]}-01-01T00:00:00Z");end=date(f"{s['years'][-1]+1}-01-01T00:00:00Z")
        n=int((end-start).total_seconds()/900);e=np.zeros((n,5),bool);cadences={};complete=True
        for ci,code in enumerate(CODES):
            times=[];dups=np.zeros(n,bool);observed=np.zeros(n,bool)
            for y in s['years']:
                label=str(y);mp=RAW2/'sealed_observations'/sid/code/label/'manifest.json'
                if not mp.exists() or read(mp)['status']!='complete':raise ValueError('Incomplete station source')
                for v,t in observations(sid,code,label):
                    times.append(t);delta=(t-start).total_seconds()
                    if delta%900:continue
                    ix=int(delta//900)
                    if observed[ix]:dups[ix]=True
                    observed[ix]=True
                    e[ix,ci]=all(flags(v).values()) and v['unit_of_measure']==s['series'][code]['unit_of_measure']
            unique=sorted(set(times));deltas=[(b-a).total_seconds()/60 for a,b in zip(unique,unique[1:])]
            cadences[code]=statistics.median(deltas) if deltas else None
            e[:,ci]&=~dups
        source15=all(v==15 for v in cadences.values())
        selected={days:next(r for r in count_support(e) if r['pattern']=='full_five_channel_blackout' and r['days']==days)['plus_7d_embargo_windows'] for days in [12,15,18]}
        allsupport=count_support(e);minimum=min(r['plus_7d_embargo_windows'] for r in allsupport)
        results.append({'station_id':sid,'years':','.join(map(str,s['years'])),'all_jobs_complete':complete,'all_channels_source15':source15,
             'full5_12d':selected[12],'full5_15d':selected[15],'full5_18d':selected[18],'minimum49_strata':minimum,
             'passes20_every_stratum':complete and source15 and minimum>=20,'cadences':json.dumps(cadences),
             'numerical_target_statistics_computed':False,'new_final_certified':False})
        for r in allsupport:support.append({'station_id':sid,**r})
        print('audited',sid,source15,selected,flush=True)
    csvwrite(OUT/'station_gate.csv',results);csvwrite(OUT/'block_support.csv',support)

def extend_prepare():
    rows=list(csv.DictReader((OUT/'station_gate.csv').open()))
    metadata={r['station_id']:r for r in read(OUT/'full_acquisition_plan.json')['accepted']}
    selected=[]
    for r in rows:
        s=metadata[r['station_id']];first=date(s['common_start']).year+1;last=s['years'][-1]
        extra=list(range(first,s['years'][0]))
        # Availability-only selection, with a larger historical opportunity.
        if len(extra)>=2 and int(r['full5_18d'])>=5:
            selected.append({'station_id':r['station_id'],'years':extra,'source_years':s['years'],
                             'common_start':s['common_start'],'common_end':s['common_end'],
                             'sublocation':s['sublocation'],'series':s['series'],
                             'previous_full5_18d_support':int(r['full5_18d'])})
    write(OUT/'historical_extension_plan.json',{'status':'frozen_before_historical_observation_fetch',
          'rule':'at least two additional complete common calendar years before current 3-year period and >=5 embargo-packed 18d all-five windows in current 3 years; availability only',
          'base_gate_sha256':digest(OUT/'station_gate.csv'),'selected':selected,'new_final_role':False})
    print('Historical extension selected',len(selected),'stations and',sum(len(s['years'])*5 for s in selected),'jobs',flush=True)

def extend_full():
    selected=read(OUT/'historical_extension_plan.json')['selected'];tasks=[]
    for s in selected:
        for y in s['years']:
            for code in CODES:tasks.append((s,code,f'{y}-01-01T00:00:00Z',f'{y+1}-01-01T00:00:00Z',str(y),'historical_extension'))
    results=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        fs=[pool.submit(fetch_job,*task) for task in tasks]
        for f in as_completed(fs):
            r=f.result();results.append(r);print('extension fetch',r['station_id'],r['code'],r['label'],r['status'],flush=True)
    write(OUT/'historical_extension_acquisition.json',{'complete':sum(r['status']=='complete' for r in results),'total':len(tasks),
          'jobs':sorted(results,key=lambda r:(r['station_id'],r['code'],r['label']))},mutable=True)

def extend_audit():
    plan=read(OUT/'historical_extension_plan.json');acquisition=read(OUT/'historical_extension_acquisition.json')
    if acquisition['complete']!=acquisition['total']:raise ValueError('Historical source acquisition incomplete')
    rows=[];support=[]
    for s in plan['selected']:
        sid=s['station_id'];years=s['years']+s['source_years'];start=date(f'{years[0]}-01-01T00:00:00Z');end=date(f'{years[-1]+1}-01-01T00:00:00Z')
        n=int((end-start).total_seconds()/900);e=np.zeros((n,5),bool);cadences={}
        for ci,code in enumerate(CODES):
            times=[];observed=np.zeros(n,bool);dups=np.zeros(n,bool)
            for y in years:
                for v,t in observations(sid,code,str(y)):
                    times.append(t);delta=(t-start).total_seconds()
                    if delta%900:continue
                    ix=int(delta//900)
                    if observed[ix]:dups[ix]=True
                    observed[ix]=True
                    e[ix,ci]=all(flags(v).values()) and v['unit_of_measure']==s['series'][code]['unit_of_measure']
            unique=sorted(set(times));deltas=[(b-a).total_seconds()/60 for a,b in zip(unique,unique[1:])]
            cadences[code]=statistics.median(deltas) if deltas else None
            e[:,ci]&=~dups
        result=count_support(e);minimum=min(r['plus_7d_embargo_windows'] for r in result)
        full18=next(r for r in result if r['pattern']=='full_five_channel_blackout' and r['days']==18)['plus_7d_embargo_windows']
        rows.append({'station_id':sid,'years':','.join(map(str,years)),'all_channels_source15':all(v==15 for v in cadences.values()),
             'full5_18d':full18,'minimum49_strata':minimum,'passes20_every_stratum':all(v==15 for v in cadences.values()) and minimum>=20,
             'cadences':json.dumps(cadences),'new_final_certified':False,'numerical_target_statistics_computed':False})
        for r in result:support.append({'station_id':sid,**r})
        print('extended audit',sid,'18d',full18,'min',minimum,flush=True)
    csvwrite(OUT/'historical_extension_gate.csv',rows);csvwrite(OUT/'historical_extension_block_support.csv',support)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','metadata','probe','full','audit','extend-prepare','extend-full','extend-audit']);a=p.parse_args()
    {'prepare':prepare,'metadata':metadata,'probe':probe,'full':full,'audit':audit,
     'extend-prepare':extend_prepare,'extend-full':extend_full,'extend-audit':extend_audit}[a.stage]()
