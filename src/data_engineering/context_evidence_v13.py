"""Acquire matched public USGS context for the frozen V10d blocks."""
import argparse
import hashlib
import urllib.parse
from datetime import timedelta
from pathlib import Path

import numpy as np
import independent_basins_v10c as base

ROOT = base.ROOT
CFG = ROOT / 'configs/modeling/four_goal_evidence_v13.json'
OUT = ROOT / 'data/interim/modeling/reports/four_goal_evidence_v13'
base.RAW = ROOT / 'data/raw/research_v13'
read, sha, save = base.read, base.sha, base.write


def bindings():
    cfg = read(CFG); cohort = ROOT / cfg['cohort']
    return {'config': sha(CFG), 'script': sha(__file__), 'fetch_script': sha(base.__file__),
            'cohort': sha(cohort/'cohort_freeze.json')}


def prepare():
    cfg = read(CFG); cohort = read(ROOT / cfg['cohort'] / 'cohort_freeze.json')
    stations = sorted({w['station'] for w in cohort['windows']})
    selected = {s:min((w['id'] for w in cohort['windows'] if w['station']==s),
        key=lambda wid: hashlib.sha256(f'{cfg["seed"]}|{wid}'.encode()).digest()) for s in stations}
    save(OUT/'plan.json', {'bindings':bindings(), 'stations':stations, 'ablation_blocks':selected,
         'windows':cohort['windows'], 'target_values_used':False})
    print('V13 plan', len(stations), 'stations', flush=True)


def plan():
    p = read(OUT/'plan.json'); assert p['bindings'] == bindings(); return p


def metadata():
    p = plan(); cfg = read(CFG); rows = []
    for sid in p['stations']:
        url = base.META + '?' + urllib.parse.urlencode({'monitoring_location_id':sid,'f':'json','limit':1000})
        try:
            data, receipt = base.fetch(url, f'metadata/{sid}')
            if any(l.get('rel')=='next' for l in data.get('links', [])): raise ValueError('Paginated metadata')
            series = []
            for f in data.get('features', []):
                q = f['properties']
                if (q.get('parameter_code') in cfg['context_codes'] and q.get('computation_identifier')=='Instantaneous'
                    and q.get('computation_period_identifier')=='Points' and q.get('begin') and q.get('end')):
                    series.append({k:q.get(k) for k in ('id','parameter_code','unit_of_measure','sublocation_identifier','begin','end')})
            rows.append({'station':sid,'series':series,'receipt_sha256':receipt['sha256']})
        except (ValueError, OSError, RuntimeError) as exc:
            rows.append({'station':sid,'error':str(exc),'series':[]})
        print('Context metadata',sid,len(rows[-1]['series']), flush=True)
    save(OUT/'context_metadata.json', {'plan_sha256':sha(OUT/'plan.json'),'stations':rows})


def acquire():
    p = plan(); cfg = read(CFG); meta = read(OUT/'context_metadata.json')
    assert meta['plan_sha256'] == sha(OUT/'plan.json')
    by = {r['station']:r for r in meta['stations']}; results = []
    for w in p['windows']:
        sid = w['station']; start = base.dt(w['start_utc']); end = start+timedelta(days=30)
        for code in cfg['context_codes']:
            options = [s for s in by[sid]['series'] if s['parameter_code']==code
                       and base.dt(s['begin']) <= start and base.dt(s['end']) >= end]
            if not options:
                results.append({'window':w['id'],'code':code,'status':'unavailable_metadata'}); continue
            chosen = sorted(options, key=lambda s: (s['sublocation_identifier'] not in (None,'','MAIN'),s['id']))[0]
            x = np.full(2880, np.nan); seen=set(); duplicate=set(); receipts=[]
            params = {'monitoring_location_id':sid,'parameter_code':code,'time_series_id':chosen['id'],
                'datetime':start.isoformat().replace('+00:00','Z')+'/'+end.isoformat().replace('+00:00','Z'),
                'limit':10000,'f':'json','skipGeometry':'true',
                'properties':'time,value,unit_of_measure,approval_status,qualifier,time_series_id'}
            url=base.CONT+'?'+urllib.parse.urlencode(params)
            try:
                for page in range(8):
                    if not url: break
                    data, receipt = base.fetch(url,f'observations/{w["id"]}/{code}/page_{page:02d}')
                    receipts.append(receipt['sha256'])
                    for feature in data.get('features', []):
                        q=feature['properties']; offset=(base.dt(q['time'])-start).total_seconds()
                        if not 0<=offset<2880*900 or offset%900: continue
                        if q.get('time_series_id') != chosen['id'] or q.get('unit_of_measure') != chosen['unit_of_measure']:
                            raise ValueError('Series or unit mismatch')
                        i=int(offset//900)
                        if i in seen: duplicate.add(i)
                        seen.add(i)
                        if q.get('approval_status') != 'Approved' or q.get('qualifier') not in (None,'',[]): continue
                        try: v=float(q['value'])
                        except (ValueError,TypeError): continue
                        if np.isfinite(v): x[i]=v
                    url=next((l['href'] for l in data.get('links',[]) if l.get('rel')=='next'),None)
                if url: raise ValueError('Page limit exceeded')
                if duplicate: x[list(duplicate)]=np.nan
                path=OUT/'context'/f'{w["id"]}_{code}.npz'; path.parent.mkdir(parents=True,exist_ok=True)
                if path.exists():
                    with np.load(path,allow_pickle=False) as f: assert np.array_equal(f['values'],x,equal_nan=True)
                else: np.savez_compressed(path,values=x)
                coverage=float(np.isfinite(x).mean())
                results.append({'window':w['id'],'code':code,'status':'available','coverage':coverage,
                    'series':chosen,'receipts':receipts,'sha256':sha(path)})
            except (ValueError,OSError,RuntimeError) as exc:
                results.append({'window':w['id'],'code':code,'status':'unresolved','error':str(exc),'receipts':receipts})
        print('Context window',w['id'],flush=True)
    save(OUT/'context_inventory.json',{'metadata_sha256':sha(OUT/'context_metadata.json'),'records':results,
        'historical_availability_verified':False,'sublocation_equivalence_verified':False})


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','metadata','acquire'])
    {'prepare':prepare,'metadata':metadata,'acquire':acquire}[p.parse_args().stage]()
