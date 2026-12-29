"""Bounded V2.1 acquisition. Candidate values stay in a separate raw archive.

Only timestamps, quality/finite flags and metadata leave the candidate audit.
No value summaries, plots, model fits, final scores, or V1 mutations.
"""
from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import statistics
import sys
import time
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'data/interim/modeling/local_numeric_runtime_v1'))
import numpy as np

OUT=ROOT/'data/interim/modeling/reports/next_research_data_audit_v2_1'
RAW=ROOT/'data/raw/research_v2_1'
PROCESSED=ROOT/'data/processed/research_v2_1'
PREVIOUS=ROOT/'data/interim/modeling/reports/next_research_feasibility_v2'
PLAN=ROOT/'configs/data_engineering/research_acquisition_protocol_v2_1.json'
CODES=['00010','00095','00300','00400','63680']
EXPECTED={'00010':['degC'],'00095':['uS/cm'],'00300':['mg/l'],'00400':['pH Units'],'63680':['FNU','_FNU']}
BASE='https://api.waterdata.usgs.gov/ogcapi/v1/collections/continuous/items'
BACKOFF_LOCK=threading.Lock()


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rawsha(b):return hashlib.sha256(b).hexdigest()
def stamp():return datetime.now(timezone.utc).isoformat()
def date(s):return datetime.fromisoformat(s.replace('Z','+00:00')).astimezone(timezone.utc)
def relative(p):return Path(p).resolve().relative_to(ROOT).as_posix()


def write(p,obj,mutable=False):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    raw=(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8')
    if p.exists() and not mutable and p.read_bytes()!=raw:raise FileExistsError(str(p))
    temp=p.with_name(p.name+'.tmp');temp.write_bytes(raw);temp.replace(p)


def csvwrite(p,rows):
    if not rows:return
    buf=io.StringIO(newline='');w=csv.DictWriter(buf,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    raw=buf.getvalue().encode('utf-8')
    if p.exists() and p.read_bytes()!=raw:raise FileExistsError(str(p))
    p.write_bytes(raw)


def request(url,timeout=45):
    parsed=urllib.parse.urlparse(url)
    if parsed.scheme!='https' or parsed.hostname not in ['api.waterdata.usgs.gov','api.water.usgs.gov','www.ncei.noaa.gov','noaa-ghcn-pds.s3.amazonaws.com']:
        raise ValueError('Unapproved public source host')
    backoff_file=OUT/('backoff_'+parsed.hostname.replace('.','_')+'.json')
    if backoff_file.exists():
        until=date(read(backoff_file)['not_before_utc'])
        if datetime.now(timezone.utc)<until:
            raise RuntimeError('Source cooldown active until '+until.isoformat())
    for attempt in range(4):
        try:
            headers={'Accept-Encoding':'gzip','User-Agent':'CEVRE-PRO-research-audit/2.1'}
            if parsed.hostname=='api.waterdata.usgs.gov' and os.environ.get('USGS_API_KEY'):
                headers['X-Api-Key']=os.environ['USGS_API_KEY']
            req=urllib.request.Request(url,headers=headers)
            with urllib.request.urlopen(req,timeout=timeout) as response:
                body=response.read()
                if response.headers.get('Content-Encoding')=='gzip':body=gzip.decompress(body)
                return body,{'http_status':response.status,'server_date':response.headers.get('Date'),
                             'retrieved_at_utc':stamp(),'content_type':response.headers.get('Content-Type'),
                             'api_key_header_used':'X-Api-Key' in headers,
                             'rate_limit_remaining':response.headers.get('X-RateLimit-Remaining')}
        except urllib.error.HTTPError as exc:
            if exc.code not in [429,500,502,503,504] or attempt==3:raise
            delay=float(exc.headers.get('Retry-After',2**attempt))
            if delay>55:
                until=datetime.now(timezone.utc)+timedelta(seconds=delay+5)
                with BACKOFF_LOCK:
                    if backoff_file.exists():until=max(until,date(read(backoff_file)['not_before_utc']))
                    write(backoff_file,{'host':parsed.hostname,'reason':'HTTP Retry-After','not_before_utc':until.isoformat(),'retry_after_seconds':delay},mutable=True)
                raise RuntimeError('Source cooldown active until '+until.isoformat()) from exc
            time.sleep(delay)
        except (TimeoutError,urllib.error.URLError):
            if attempt==3:raise
            time.sleep(2**attempt)


def source_file(url,p):
    p=Path(p);receipt=p.with_suffix(p.suffix+'.receipt.json')
    if p.exists():
        d=read(receipt)
        if d['url']!=url or digest(p)!=d['sha256']:raise ValueError('Cached public source differs')
        return p.read_bytes()
    body,info=request(url)
    p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(body)
    write(receipt,{'url':url,'sha256':digest(p),'bytes':len(body),**info})
    return body


def select_series(sid,codes):
    metadata=PREVIOUS/'source_checks'/f'{sid}_metadata.json'
    values=[f['properties'] for f in read(metadata)['features'] if f['properties'].get('computation_period_identifier')=='Points' and f['properties'].get('computation_identifier')=='Instantaneous']
    # Full, consistent sublocation group. Longest common historical interval;
    # deterministic metadata-only tie-breaking. Never merge concurrent sensors.
    groups=defaultdict(lambda:defaultdict(list))
    for v in values:
        if v['parameter_code'] in codes:
            groups[v.get('sublocation_identifier') or 'MAIN'][v['parameter_code']].append(v)
    options=[]
    for group,bycode in groups.items():
        if not all(c in bycode for c in codes):continue
        chosen={c:max(bycode[c],key=lambda v:((date(v['end_utc'])-date(v['begin_utc'])).total_seconds(),v['id'])) for c in codes}
        begin=max(date(v['begin_utc']) for v in chosen.values());end=min(date(v['end_utc']) for v in chosen.values())
        options.append(((end-begin).total_seconds(),group,chosen,begin,end))
    if not options:raise ValueError('No common sublocation channel group '+sid)
    _,group,chosen,begin,end=max(options,key=lambda x:(x[0],x[1]))
    return group,chosen,begin,end


def prepare():
    candidates=[]
    for r in csv.DictReader((PREVIOUS/'candidate_independence_review.csv').open(encoding='utf-8')):
        if r['station_id']=='USGS-05586300':continue
        sid=r['station_id'];group,chosen,begin,end=select_series(sid,CODES)
        # Complete calendar years before known common end; recent bound is 2024.
        last=min(2024,end.year-1)
        years=list(range(last-2,last+1))
        candidates.append({'station_id':sid,'sublocation':group,'years':years,
            'start_utc':f'{years[0]}-01-01T00:00:00Z','end_exclusive_utc':f'{last+1}-01-01T00:00:00Z',
            'series':{c:{k:v.get(k) for k in ['id','parameter_code','unit_of_measure','begin_utc','end_utc','sublocation_identifier','web_description']} for c,v in chosen.items()},
            'metadata_sha256':digest(PREVIOUS/'source_checks'/f'{sid}_metadata.json')})
    train=[]
    for s in read(ROOT/'data/processed/multistation_v1/manifest.json')['stations']:
        if s['role']!='train':continue
        sid=s['station_id'];metadata=read(PREVIOUS/'source_checks'/f'{sid}_metadata.json')
        available=[f['properties'] for f in metadata['features'] if f['properties'].get('computation_period_identifier')=='Points' and f['properties'].get('parameter_code') in ['00060','00065']]
        selected={}
        for c in ['00060','00065']:
            choices=[v for v in available if v['parameter_code']==c]
            if choices:
                v=max(choices,key=lambda x:(date(x['end_utc'])-date(x['begin_utc'])).total_seconds())
                selected[c]={k:v.get(k) for k in ['id','parameter_code','unit_of_measure','begin_utc','end_utc','sublocation_identifier']}
        windows=[w for w in read(PREVIOUS/'pilot_frame.json')['windows'] if w['station_id']==sid]
        train.append({'station_id':sid,'series':selected,'years':[2022,2023,2024],
                      'pilot_extra_windows':[{'start_utc':(date(w['start_utc'])-timedelta(days=6)).isoformat(),'end_exclusive_utc':(date(w['end_exclusive_utc'])+timedelta(days=6)).isoformat(),'window_id':w['window_id']} for w in windows if date(w['start_utc']).year not in [2022,2023,2024]]})
    plan={'protocol_id':'research_data_acquisition_v2_1','status':'frozen_before_candidate_values',
        'candidate_scope':'last three complete common calendar years, capped at 2024; chosen only from metadata',
        'candidate_values_policy':'raw numerical observations stored only in sealed_candidates; audit worker checks finite/quality/time only; no magnitude statistics, target selection, model access or scoring',
        'seal_kind':'logical access separation, not encrypted or OS-enforced',
        'probe':'temperature and DO, Jan15-22 and Jul15-22 in last selected year; incompatible cadence is flagged, not resampled',
        'exact_15min_contract':'per-series median source cadence exactly15 minutes; dominant cadence not inferred from metadata data_gap_interval',
        'full_audit':'all 7 candidates archived for bounded years, including incompatible cadence, to report availability under exact-grid contract separately',
        'quality':'finite numeric value, Approved, empty qualifier; no magnitude filtering',
        'duplicate_policy':'duplicate timestamps flagged and excluded from eligibility; no averaging',
        'support':'30d window, daily UTC starts; 12..18d centered blocks, seven patterns, boundaries; max disjoint windows plus7d embargo; no stochastic independence claim',
        'train_context_scope':'2022-2024 plus existing pilot windows outside that period with six-day context each side',
        'network':'NLDI registered features plus UM/UT/DM/DD bounded navigation; absent links do not prove global independence',
        'weather':'nearest documented GHCNh candidates per TRAIN site, station/elevation/variable support recorded; no automatic catchment equivalence',
        'event_registry':'TRAIN context-derived hydrologic candidates; independent weather/episode matching separate; no quiet label from absent catalogue entry',
        'max_concurrent_requests':3,'new_final_roles_assigned':False,'colab_required':False,
        'candidates':candidates,'train_context':train}
    write(PLAN,plan)
    # Protect both completed V1 and the completed V2 pilot/preparation release.
    files={r['path']:r['sha256'] for r in read(PREVIOUS/'v1_preservation_before.json')['files']}
    files.update({p:v['sha256'] for p,v in read(PREVIOUS/'release_manifest.json')['files'].items()})
    for p,h in files.items():
        if digest(ROOT/p)!=h:raise ValueError('Previous release changed: '+p)
    write(OUT/'preservation_before.json',{'files':files})
    print('Plan frozen:',len(candidates),'candidates;',sum(len(t['series']) for t in train),'TRAIN context series;',len(files),'protected files',flush=True)


def jobs(kind):
    plan=read(PLAN);result=[]
    entries=plan['candidates'] if kind in ['candidate','probe'] else plan['train_context']
    for station in entries:
        sid=station['station_id']
        for code,v in station['series'].items():
            spans=[]
            if kind=='probe':
                if code not in ['00010','00300']:continue
                year=station['years'][-1]
                spans=[(f'{year}-{month:02d}-15T00:00:00Z',f'{year}-{month:02d}-22T00:00:00Z',f'probe_{year}_{month:02d}') for month in [1,7]]
            else:
                spans=[(f'{y}-01-01T00:00:00Z',f'{y+1}-01-01T00:00:00Z',str(y)) for y in station['years']]
                if kind=='context':spans += [(w['start_utc'],w['end_exclusive_utc'],w['window_id']) for w in station['pilot_extra_windows']]
            for start,end,label in spans:
                result.append({'station_id':sid,'code':code,'series_id':v['id'],'unit':v['unit_of_measure'],'start':start,'end_exclusive':end,'label':label,'kind':kind,'protocol_sha256':digest(PLAN)})
    return result


def jobpath(job):
    category={'candidate':'sealed_candidates','probe':'sealed_candidate_probes','context':'context_usgs'}[job['kind']]
    return RAW/category/job['station_id']/job['code']/job['label']


def fetch_job(job):
    folder=jobpath(job);mp=folder/'manifest.json'
    if mp.exists():
        manifest=read(mp)
        if manifest['job']!=job:raise ValueError('Acquisition identity differs')
    else:manifest={'job':job,'status':'running','pages':[]}
    params={'monitoring_location_id':job['station_id'],'parameter_code':job['code'],'time_series_id':job['series_id'],
        'datetime':job['start']+'/'+job['end_exclusive'],'limit':50000,'f':'json','skipGeometry':'true',
        'properties':'time,value,unit_of_measure,approval_status,qualifier,last_modified,method_category,time_series_id,statistic_id'}
    url=BASE+'?'+urllib.parse.urlencode(params);index=0;seen=set()
    try:
        while url:
            if url in seen or index>100:raise ValueError('Pagination cycle/budget violation')
            seen.add(url);index+=1;p=folder/f'page_{index:04d}.json.gz'
            old=manifest['pages'][index-1] if len(manifest['pages'])>=index else None
            if old:
                if old['url']!=url or digest(p)!=old['archive_sha256']:raise ValueError('Saved page differs')
                body=gzip.decompress(p.read_bytes())
                if rawsha(body)!=old['decoded_sha256']:raise ValueError('Decoded page differs')
            else:
                body,info=request(url)
                data=json.loads(body)
                if not isinstance(data.get('features'),list):raise ValueError('Unexpected continuous response')
                folder.mkdir(parents=True,exist_ok=True)
                p.write_bytes(gzip.compress(body,compresslevel=6,mtime=0))
                manifest['pages'].append({'url':url,'file':p.name,'archive_sha256':digest(p),'decoded_sha256':rawsha(body),
                    'feature_count':len(data['features']),'decoded_bytes':len(body),**info})
                write(mp,manifest,mutable=True)
            data=json.loads(body)
            url=next((x['href'] for x in data.get('links',[]) if x.get('rel')=='next'),None)
            if url:time.sleep(0.2)
        manifest['status']='complete';manifest['record_count']=sum(p['feature_count'] for p in manifest['pages'])
        manifest.pop('error',None);write(mp,manifest,mutable=True)
        return {'job':job,'status':'complete','records':manifest['record_count'],'manifest':relative(mp),'sha256':digest(mp)}
    except Exception as exc:
        # Do not log response bodies or candidate values, even on failure.
        manifest['status']='incomplete';manifest['error']=type(exc).__name__+': '+str(exc)
        write(mp,manifest,mutable=True)
        return {'job':job,'status':'incomplete','error':manifest['error'],'manifest':relative(mp),'sha256':digest(mp)}


def fetch(kind):
    todo=jobs(kind);results=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(fetch_job,j):j for j in todo}
        for future in as_completed(futures):
            r=future.result();results.append(r);j=r['job']
            print(kind,j['station_id'],j['code'],j['label'],r['status'],r.get('records',''),flush=True)
    results.sort(key=lambda r:(r['job']['station_id'],r['job']['code'],r['job']['label']))
    write(OUT/f'{kind}_acquisition.json',{'protocol_sha256':digest(PLAN),'jobs':results,'complete':sum(r['status']=='complete' for r in results),'total':len(todo)},mutable=True)


def property_iterator(job):
    folder=jobpath(job);manifest=read(folder/'manifest.json')
    if manifest['job']!=job or manifest['status']!='complete':raise ValueError('Incomplete/mismatched acquisition')
    for page in manifest['pages']:
        p=folder/page['file']
        if digest(p)!=page['archive_sha256']:raise ValueError('Raw page changed')
        body=gzip.decompress(p.read_bytes())
        if rawsha(body)!=page['decoded_sha256']:raise ValueError('Raw decode changed')
        for f in json.loads(body)['features']:
            props=f['properties']
            if props.get('time_series_id')!=job['series_id']:raise ValueError('Unrequested series returned')
            t=date(props['time'])
            if date(job['start'])<=t<date(job['end_exclusive']):yield props,t


def finite_flag(value):
    try:return math.isfinite(float(value))
    except (ValueError,TypeError):return False


def flags(props):
    return {'numeric':finite_flag(props.get('value')),'approved':props.get('approval_status')=='Approved',
            'unqualified':props.get('qualifier') in [None,'',[]]}


def packing(starts,width=2880,embargo=0):
    count=0;end=-1
    for start in starts:
        if start>=end:count+=1;end=start+width+embargo
    return count


def count_support(eligible):
    patterns=[('single_'+c,[i]) for i,c in enumerate(CODES)]+[('paired_conductance_turbidity',[1,4]),('full_five_channel_blackout',list(range(5)))]
    starts=np.arange(0,len(eligible)-2880+1,96);rows=[]
    for name,ci in patterns:
        good=np.all(eligible[:,ci],axis=1);prefix=np.r_[0,np.cumsum(~good)]
        for days in range(12,19):
            length=days*96;left=(2880-length)//2;a=starts+left;b=a+length
            complete=prefix[b]==prefix[a]
            bounds=((prefix[a]-prefix[starts])<left)&((prefix[starts+2880]-prefix[b])<(2880-left-length))
            valid=starts[complete&bounds]
            components=0;end=-1
            for start in valid:
                if start>=end:components+=1
                end=max(end,int(start)+2880)
            seasons={}
            # month support can be recovered from starts; keep the raw starts metadata-only.
            rows.append({'pattern':name,'days':days,'candidate_windows':len(starts),'eligible_block_windows':int(complete.sum()),
                'boundary_supported_windows':len(valid),'max_nonoverlap_windows':packing(valid),
                'plus_7d_embargo_windows':packing(valid,embargo=672),'overlap_components':components,
                'rejected_target_unavailable':int((~complete).sum()),'rejected_boundary':int((complete&~bounds).sum())})
    return rows


def audit_candidates(kind='candidate',completed=False):
    report=OUT/'complete_candidate_audit' if completed else OUT
    availability='candidate_availability_complete' if completed else 'candidate_availability'
    plan=read(PLAN);alljobs=jobs(kind);stats=[];support=[];sources={}
    if completed and any(read(jobpath(j)/'manifest.json')['status']!='complete' for j in alljobs):
        raise ValueError('Complete audit requires every acquisition job')
    for station in plan['candidates']:
        sid=station['station_id'];start=date(station['start_utc']);end=date(station['end_exclusive_utc']);n=int((end-start).total_seconds()/900)
        eligible=np.zeros((n,5),bool);observed=np.zeros((n,5),bool);duplicates=np.zeros((n,5),bool)
        station_ok=True
        for c,code in enumerate(CODES):
            selected=[j for j in alljobs if j['station_id']==sid and j['code']==code]
            if not selected:continue
            times=[];statuses=Counter();qualifiers=Counter();units=Counter();invalid=0;offgrid=0;duplicate=0
            complete=all((jobpath(j)/'manifest.json').exists() and read(jobpath(j)/'manifest.json')['status']=='complete' for j in selected)
            if not complete:
                station_ok=False;stats.append({'station_id':sid,'channel':code,'status':'incomplete','records':0,'unique_times':0,'median_cadence_minutes':None,'modal_cadence_minutes':None,'off_grid':0,'duplicates':0,'numeric_unavailable':0,'eligible_grid_cells':0,'approved_counts':'{}','qualifiers':'{}','units':'{}'});continue
            for job in selected:
                mp=jobpath(job)/'manifest.json';sources[relative(mp)]=digest(mp)
                for props,t in property_iterator(job):
                    f=flags(props);times.append(t);statuses[str(props.get('approval_status'))]+=1;qualifiers[str(props.get('qualifier'))]+=1;units[props.get('unit_of_measure','')]+=1
                    if not f['numeric']:invalid+=1
                    seconds=(t-start).total_seconds();idx=int(seconds//900)
                    if seconds%900 or idx<0 or idx>=n:offgrid+=1;continue
                    if observed[idx,c]:duplicate+=1;duplicates[idx,c]=True
                    observed[idx,c]=True
                    eligible[idx,c]=all(f.values()) and props.get('unit_of_measure') in EXPECTED[code]
            eligible[:,c]&=~duplicates[:,c]
            ordered=sorted(set(times));delta=[(b-a).total_seconds()/60 for a,b in zip(ordered,ordered[1:])]
            median=statistics.median(delta) if delta else None;mode=Counter(delta).most_common(1)[0][0] if delta else None
            if median!=15:station_ok=False
            stats.append({'station_id':sid,'channel':code,'status':'audited','records':len(times),'unique_times':len(ordered),
                'median_cadence_minutes':median,'modal_cadence_minutes':mode,'off_grid':offgrid,'duplicates':duplicate,
                'numeric_unavailable':invalid,'eligible_grid_cells':int(eligible[:,c].sum()),
                'approved_counts':json.dumps(dict(statuses)),'qualifiers':json.dumps(dict(qualifiers)), 'units':json.dumps(dict(units))})
        if kind=='candidate':
            p=PROCESSED/availability/f'{sid}.npz';p.parent.mkdir(parents=True,exist_ok=True)
            if p.exists():
                with np.load(p,allow_pickle=False) as old:
                    assert np.array_equal(old['eligible'],eligible) and np.array_equal(old['observed'],observed)
            else:np.savez_compressed(p,eligible=eligible,observed=observed,duplicate=duplicates)
            write(p.with_suffix('.json'),{'station_id':sid,'start_utc':station['start_utc'],'end_exclusive_utc':station['end_exclusive_utc'],
                'grid_minutes':15,'channel_order':CODES,'numeric_values_present':False,'availability_sha256':digest(p),
                'source_cadence_15min_all_channels':station_ok,'no_resampling':True,'protocol_sha256':digest(PLAN)})
            for r in count_support(eligible):support.append({'station_id':sid,'contract_15min_supported':station_ok,**r})
        print('availability audit:',sid,'source15min',station_ok,flush=True)
    csvwrite(report/f'{kind}_channel_audit.csv',stats)
    if support:csvwrite(report/'candidate_block_support.csv',support)
    write(report/f'{kind}_audit_manifest.json',{'status':'completed_availability_only_audit','source_manifests':sources,
        'numerical_target_statistics_computed':False,'numerical_target_values_exported':False,'magnitudes_opened_to_development':False,
        'finite_and_quality_worker_access':True,'logical_seal_not_security_boundary':True})


def preservation():
    files=read(OUT/'preservation_before.json')['files'];changed=[p for p,h in files.items() if digest(ROOT/p)!=h]
    write(OUT/'preservation_after.json',{'checked':len(files),'changed':changed,'passed':not changed},mutable=True)
    if changed:raise ValueError('Prior release files changed')
    print('Preserved',len(files),'previous files',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=['prepare','probe','candidate','context','audit-probe','audit-candidate','audit-candidate-complete','preservation'])
    args=ap.parse_args()
    if args.stage=='prepare':prepare()
    elif args.stage in ['probe','candidate','context']:fetch(args.stage)
    elif args.stage.startswith('audit-'):audit_candidates(args.stage.split('-')[1],completed=args.stage.endswith('-complete'))
    else:preservation()
