"""V10c prospective screening with exact quarter-hour targets and partial context."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / 'configs/data_engineering/independent_basins_v10c.json'
OUT = ROOT / 'data/interim/modeling/reports/independent_basins_v10c'
RAW = ROOT / 'data/raw/research_v10'
CODES = ['00010', '00095', '00300', '00400', '63680']
UNITS = {'00010': ['degC'], '00095': ['uS/cm'], '00300': ['mg/l'], '00400': ['pH Units'], '63680': ['_FNU', 'FNU']}
META = 'https://api.waterdata.usgs.gov/ogcapi/v1/collections/time-series-metadata/items'
CONT = 'https://api.waterdata.usgs.gov/ogcapi/v1/collections/continuous/items'
NLDI = 'https://api.water.usgs.gov/nldi/linked-data/nwissite'


def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def write(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n').encode()
    if p.exists() and p.read_bytes() != data: raise FileExistsError(p)
    if not p.exists(): p.write_bytes(data)
def dt(s): return datetime.fromisoformat(s.replace('Z', '+00:00')).astimezone(timezone.utc)


def fetch(url, stem):
    """Cache public responses with hashes, respecting retry instructions."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != 'https' or parsed.hostname not in ('api.waterdata.usgs.gov', 'api.water.usgs.gov'):
        raise ValueError('Unexpected public source')
    path = RAW / (stem + '.json.gz'); receipt = RAW / (stem + '.receipt.json')
    if path.exists() and receipt.exists():
        r = read(receipt)
        if r['url'] != url or sha(path) != r['sha256']: raise ValueError('Cached response changed')
        return json.loads(gzip.decompress(path.read_bytes())), r
    headers = {'User-Agent': 'CEVRE-PRO-research/10', 'Accept-Encoding': 'gzip'}
    if parsed.hostname == 'api.waterdata.usgs.gov' and os.environ.get('USGS_API_KEY'):
        headers['X-Api-Key'] = os.environ['USGS_API_KEY']
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
                body = response.read()
                if response.headers.get('Content-Encoding') == 'gzip': body = gzip.decompress(body)
                status = response.status
            break
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 4: raise
            delay = float(exc.headers.get('Retry-After', 2**attempt))
            if delay > 60: raise RuntimeError(f'Source requests cooldown of {delay} seconds') from exc
            time.sleep(delay)
        except (TimeoutError, urllib.error.URLError):
            if attempt == 4: raise
            time.sleep(2**attempt)
    path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(gzip.compress(body, mtime=0))
    r = {'url': url, 'sha256': sha(path), 'decoded_sha256': hashlib.sha256(body).hexdigest(), 'http_status': status}
    write(receipt, r)
    return json.loads(body), r


def prepare():
    cfg = read(CFG); inventory = ROOT / cfg['source']
    rows = list(csv.DictReader(inventory.open(encoding='utf-8-sig'))); by = {r['station_id']:r for r in rows}
    known = set(read(ROOT/'data/interim/modeling/reports/next_research_data_audit_v2_1/exposure_scope_audit.json')['prior_raw_station_ids'])
    known.update(['USGS-0208458893','USGS-09070500','USGS-11510700','USGS-03512000','USGS-05553700',
                  'USGS-12098700','USGS-14317450','USGS-05586300'])
    excluded = set(known)
    for path in (ROOT/'configs/data_engineering').glob('research*.json'):
        data = read(path)
        excluded.update(r.get('station_id', r.get('id')) for k in ('stations','candidates') for r in data.get(k,[]) if isinstance(r,dict))
    hucs = {by[s]['huc12'][:4] for s in known if s in by}
    options = [r for r in rows if r['station_id'] not in excluded and r['state'] != 'California'
        and r['prior_raw_archive_or_pilot']=='False' and r['same_huc4_as_known_station']=='False'
        and r['huc12'][:4] not in hucs and float(r['metadata_common_days_upper_bound'] or 0)>=1095]
    options.sort(key=lambda r: (-float(r['metadata_common_days_upper_bound']), r['station_id']))
    # Round-robin across HUC2 and HUC4, limiting repeated local candidates.
    by_region = {}
    for row in options: by_region.setdefault(row['huc12'][:2], []).append(row)
    chosen, counts = [], Counter()
    for round_no in range(2):
        for region in sorted(by_region):
            available = [r for r in by_region[region] if counts[r['huc12'][:4]] < 2 and r['station_id'] not in {q['station_id'] for q in chosen}]
            if available:
                r = available[0]; chosen.append({k:r[k] for k in ('station_id','state','huc12','metadata_common_days_upper_bound')})
                counts[r['huc12'][:4]] += 1
                if len(chosen) == cfg['candidate_limit']: break
        if len(chosen) == cfg['candidate_limit']: break
    for r in options:
        if len(chosen) >= cfg['candidate_limit']: break
        if counts[r['huc12'][:4]] < 2 and r['station_id'] not in {q['station_id'] for q in chosen}:
            chosen.append({k:r[k] for k in ('station_id','state','huc12','metadata_common_days_upper_bound')}); counts[r['huc12'][:4]] += 1
    write(OUT/'plan.json', {'config_sha256':sha(CFG),'script_sha256':sha(Path(__file__)),
        'inventory_sha256':sha(inventory),'known_stations':sorted(known),'excluded_huc4':sorted(hucs),
        'candidates':chosen,'target_values_used':False})
    print('Prepared',len(chosen),'candidates',flush=True)


def plan():
    p = read(OUT/'plan.json')
    assert p['config_sha256']==sha(CFG) and p['script_sha256']==sha(Path(__file__))
    assert p['inventory_sha256']==sha(ROOT/read(CFG)['source'])
    return p


def series_for(meta, sid, cfg):
    groups = {}
    for feature in meta.get('features',[]):
        p = feature['properties']; c = p.get('parameter_code')
        if c not in CODES or p.get('computation_identifier') != 'Instantaneous' or p.get('computation_period_identifier') != 'Points': continue
        if p.get('unit_of_measure') not in UNITS[c] or not p.get('begin') or not p.get('end'): continue
        groups.setdefault(p.get('sublocation_identifier') or 'MAIN', {}).setdefault(c, []).append(p)
    options = []
    for sub, bycode in groups.items():
        if not all(c in bycode for c in CODES): continue
        selected = {c:max(bycode[c],key=lambda p:((dt(p['end'])-dt(p['begin'])).total_seconds(),p['id'])) for c in CODES}
        start = max(dt(p['begin']) for p in selected.values()); end = min(dt(p['end']) for p in selected.values())
        last = min(cfg['last_calendar_year'], end.year-1)
        if start <= datetime(last-1,1,1,tzinfo=timezone.utc):
            options.append(((end-start).total_seconds(), sub, selected, start, end, last))
    if not options: return None
    _, sub, selected, start, end, last = max(options,key=lambda x:(x[0],x[1]))
    return {'sublocation':sub,'common_start':start.isoformat(),'common_end':end.isoformat(),'last_year':last,
        'series':{c:{k:selected[c].get(k) for k in ('id','unit_of_measure','begin','end')} for c in CODES}}


def screen():
    p = plan(); cfg = read(CFG); known = set(p['known_stations']); allids = {r['station_id'] for r in p['candidates']}
    results = []
    for row in p['candidates']:
        sid = row['station_id']; record = dict(row); record['network'] = {}; record['links'] = []
        try:
            url = META+'?'+urllib.parse.urlencode({'monitoring_location_id':sid,'f':'json','limit':1000})
            meta, receipt = fetch(url, f'network/{sid}_metadata'); record['metadata_sha256'] = receipt['sha256']
            if any(l.get('rel') == 'next' for l in meta.get('links', [])): raise ValueError('Metadata response paginated')
            record['selection'] = series_for(meta,sid,cfg)
            if not record['selection']: raise ValueError('No common compatible five-series two-year interval')
            feature, fr = fetch(f'{NLDI}/{sid}?f=json',f'network/{sid}_feature')
            if not feature.get('features') or not feature['features'][0]['properties'].get('comid'):
                raise ValueError('NLDI feature lacks COMID')
            record['comid'] = feature['features'][0]['properties']['comid']; record['feature_sha256'] = fr['sha256']
            for mode in ('UT','DD'):
                url = f'{NLDI}/{sid}/navigation/{mode}/nwissite?f=json&distance={cfg["nldi_distance_km"]}&excludeGeometry=true'
                data, rr = fetch(url,f'network/{sid}_{mode}'); found = {f['properties'].get('identifier') for f in data.get('features',[])}
                if any(l.get('rel')=='next' for l in data.get('links',[])): raise ValueError('NLDI response paginated')
                record['network'][mode] = rr['sha256']; record['links'] += sorted((found & (known|allids))-{sid})
            record['links'] = sorted(set(record['links'])); record['prior_links'] = sorted(set(record['links']) & known)
            record['status'] = 'linked_prior' if record['prior_links'] else 'network_candidate'
        except (ValueError, OSError, RuntimeError) as exc:
            record['status'] = 'unresolved'; record['error'] = type(exc).__name__+': '+str(exc)
        results.append(record); print('Screen',sid,record['status'],flush=True)
    write(OUT/'network_screen.json',{'plan_sha256':sha(OUT/'plan.json'),'candidates':results,
        'absence_of_bounded_links_proves_independence':False})


def period_values(sid, selected, start, days):
    end = start + timedelta(days=days); n = days*96; x = np.full((n,5),np.nan); receipts=[]; cadence={}
    for ci, code in enumerate(CODES):
        series = selected['series'][code]['id']; params = {'monitoring_location_id':sid,'parameter_code':code,
            'time_series_id':series,'datetime':start.isoformat().replace('+00:00','Z')+'/'+end.isoformat().replace('+00:00','Z'),
            'limit':10000,'f':'json','skipGeometry':'true','properties':'time,value,unit_of_measure,approval_status,qualifier,time_series_id'}
        url = CONT+'?'+urllib.parse.urlencode(params); seen=set(); times=[]; duplicates=set(); values={}
        for page in range(8):
            if not url: break
            data, receipt = fetch(url,f'observations/{sid}/{start:%Y%m%d}/{code}/page_{page:02d}'); receipts.append(receipt)
            for feature in data.get('features',[]):
                p=feature['properties']; t=dt(p['time']); offset=(t-start).total_seconds()
                if not 0<=offset<n*900: continue
                if p.get('time_series_id') != series or p.get('unit_of_measure') not in UNITS[code]: raise ValueError('Series/unit mismatch')
                times.append(offset)
                if offset in seen: duplicates.add(offset)
                seen.add(offset)
                if offset%900 or p.get('approval_status')!='Approved' or p.get('qualifier') not in (None,'',[]): continue
                try: value=float(p['value'])
                except (ValueError,TypeError): continue
                if np.isfinite(value): values[int(offset//900)]=value
            url=next((l['href'] for l in data.get('links',[]) if l.get('rel')=='next'),None)
        if url: raise ValueError('Continuous page limit exceeded')
        diffs=np.diff(sorted(set(times))); mode=Counter(diffs).most_common(1)
        cadence[code]=float(mode[0][0]) if mode else None
        if not mode or mode[0][0] not in (300, 900): continue
        for i,value in values.items():
            if i*900 not in duplicates: x[i,ci]=value
    return x,receipts,cadence


def acquire():
    p=plan(); cfg=read(CFG); screen_data=read(OUT/'network_screen.json')
    assert screen_data['plan_sha256']==sha(OUT/'plan.json')
    candidates=[r for r in screen_data['candidates'] if r['status']=='network_candidate']
    support=[]; eligible=[]
    for r in candidates:
        sid=r['station_id']; selected=r['selection']; options=[]; source=[]
        for year in (selected['last_year'],selected['last_year']-1):
            for season in cfg['season_starts']:
                start=dt(f'{year}-{season}T00:00:00Z')
                if start<dt(selected['common_start']) or start+timedelta(days=cfg['retrieval_days'])>dt(selected['common_end']): continue
                try: x,receipts,cadence=period_values(sid,selected,start,cfg['retrieval_days'])
                except (ValueError,OSError,RuntimeError) as exc:
                    support.append({'station':sid,'period':start.isoformat(),'error':type(exc).__name__+': '+str(exc)}); continue
                source.extend(receipts); valid=np.isfinite(x); n=cfg['window_days']*96
                prefix=np.vstack([np.zeros((1,5),dtype=int),np.cumsum(valid,axis=0)])
                starts=[]
                for i in range(0,len(x)-n+1,96):
                    coverage=(prefix[i+n]-prefix[i])/n
                    if coverage[2] == 1 and np.all(coverage[[0,1,3,4]] >= cfg['minimum_context_coverage']):
                        starts.append(i)
                support.append({'station':sid,'period':start.isoformat(),'cadence_seconds':cadence,'eligible_daily_starts':len(starts)})
                for i in starts:
                    stamp=start+timedelta(seconds=i*900)
                    rank=hashlib.sha256(f'{cfg["seed"]}|{sid}|{stamp.isoformat()}'.encode()).digest()
                    options.append((rank,stamp,x[i:i+n].copy()))
                # Stop after two separated complete periods, without examining values.
                if len({t.date().year*100+t.month for _,t,_ in options})>=cfg['windows_per_station']: break
            if len({t.date().year*100+t.month for _,t,_ in options})>=cfg['windows_per_station']: break
        chosen=[]
        for _,stamp,x in sorted(options,key=lambda q:q[0]):
            if any(abs((stamp-old).total_seconds()) < (cfg['window_days']+cfg['embargo_days'])*86400 for old,_ in chosen): continue
            chosen.append((stamp,x))
            if len(chosen)==cfg['windows_per_station']: break
        if len(chosen) == cfg['windows_per_station']:
            eligible.append({'station':sid,'huc12':r['huc12'],'links':r['links'],'windows':chosen,
                'source_receipt_hashes':sorted({q['sha256'] for q in source})})
        print('Support',sid,len(chosen),'blocks',flush=True)
    # One per HUC8, excluding bounded links in either direction.
    accepted=[]; used_huc=set(); used_ids=set(); windows=[]
    for r in sorted(eligible,key=lambda q:(-len(q['windows']),q['huc12'],q['station'])):
        h=r['huc12'][:8]
        if h in used_huc or set(r['links']) & used_ids: continue
        if any(r['station'] in q['links'] for q in accepted): continue
        used_huc.add(h);used_ids.add(r['station']);accepted.append({k:v for k,v in r.items() if k!='windows'})
        for i,(stamp,x) in enumerate(r['windows']):
            wid=f'{r["station"]}_{i}'; path=OUT/'windows'/f'{wid}.npz'; path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists(): np.savez_compressed(path,values=x)
            else:
                with np.load(path,allow_pickle=False) as f: assert np.array_equal(f['values'],x,equal_nan=True)
            windows.append({'id':wid,'station':r['station'],'huc8':h,'huc4':h[:4],'huc2':h[:2],
                'start_utc':stamp.isoformat(),'days':cfg['window_days'],'sha256':sha(path)})
    regions={r['huc12'][:2] for r in accepted}
    write(OUT/'cohort_freeze.json',{'plan_sha256':sha(OUT/'plan.json'),'network_sha256':sha(OUT/'network_screen.json'),
        'accepted':accepted,'windows':windows,'support_audit':support,'huc2_regions':sorted(regions),
        'minimum_support_passed':len(accepted)>=cfg['minimum_stations'] and len(regions)>=cfg['minimum_huc2_regions'],
        'target_statistics_or_scores_used':False,'independence_certified':False})
    print('Frozen',len(accepted),'stations',len(regions),'HUC2 regions',flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','screen','acquire'])
    args=parser.parse_args();{'prepare':prepare,'screen':screen,'acquire':acquire}[args.stage]()
