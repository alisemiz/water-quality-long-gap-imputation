"""Prospective USGS station screening and quality-only V14 acquisition."""
import argparse
import csv
import hashlib
import os
import re
import urllib.parse
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

import independent_basins_v10c as base

ROOT = base.ROOT
CFG = ROOT / 'configs/data_engineering/four_goal_station_acquisition_v14.json'
OUT = ROOT / 'data/interim/modeling/reports/four_goal_stations_v14'
base.RAW = ROOT / 'data/raw/four_goal_stations_v14'
read, sha, save = base.read, base.sha, base.write


def rank(value):
    return hashlib.sha256(f'{read(CFG)["seed"]}|{value}'.encode()).hexdigest()


def prepare():
    cfg = read(CFG); inventory = ROOT / cfg['inventory']
    rows = list(csv.DictReader(inventory.open(encoding='utf-8-sig')))
    by = {r['station_id']: r for r in rows}
    exposure = ROOT / 'data/interim/modeling/reports/next_research_data_audit_v2_1/exposure_scope_audit.json'
    known = set(read(exposure)['prior_raw_station_ids'])
    known.update(r['station_id'] for r in rows if r['prior_raw_archive_or_pilot'] == 'True')
    source_plans = {}
    for path in sorted((ROOT / 'data/interim/modeling/reports').glob('independent_basins_v*/plan.json')):
        p = read(path); source_plans[str(path.relative_to(ROOT))] = sha(path)
        known.update(p.get('known_stations', []))
        known.update(r.get('station_id', r.get('station')) for r in p.get('candidates', []) if isinstance(r, dict))
    for directory, dirs, _ in os.walk(ROOT / 'data/raw'):
        for name in dirs:
            if re.fullmatch(r'USGS-\d{8,15}', name): known.add(name)
    known.discard(None)
    huc4 = {by[s]['huc12'][:4] for s in known if s in by and len(by[s]['huc12']) >= 4}
    options = [r for r in rows if r['station_id'] not in known and r['state'] != 'California'
               and r['huc12'][:4] not in huc4 and len(r['huc12']) >= 8
               and float(r['metadata_common_days_upper_bound'] or 0) >= cfg['minimum_metadata_days']]
    options.sort(key=lambda r: rank(r['station_id']))
    save(OUT / 'plan.json', {'config_sha256': sha(CFG), 'script_sha256': sha(Path(__file__)),
        'inventory_sha256': sha(inventory), 'exposure_sha256': sha(exposure), 'prior_plans': source_plans,
        'excluded_stations': sorted(known), 'excluded_huc4': sorted(huc4),
        'candidates': [{k: r[k] for k in ('station_id', 'state', 'huc12', 'metadata_common_start',
                      'metadata_common_end')} for r in options], 'target_statistics_used': False})
    print('V14 metadata candidates', len(options), flush=True)


def plan():
    p = read(OUT / 'plan.json')
    assert p['config_sha256'] == sha(CFG) and p['script_sha256'] == sha(Path(__file__))
    assert p['inventory_sha256'] == sha(ROOT / read(CFG)['inventory'])
    for path, h in p['prior_plans'].items(): assert sha(ROOT / path) == h
    return p


def select_series(meta):
    groups = {}
    for feature in meta.get('features', []):
        p = feature['properties']; c = p.get('parameter_code')
        if (c not in base.CODES or p.get('computation_identifier') != 'Instantaneous'
            or p.get('computation_period_identifier') != 'Points'
            or p.get('unit_of_measure') not in base.UNITS[c] or not p.get('begin') or not p.get('end')): continue
        groups.setdefault(p.get('sublocation_identifier') or 'MAIN', {}).setdefault(c, []).append(p)
    options = []
    for sub, codes in groups.items():
        if not all(c in codes for c in base.CODES): continue
        selected = {c: max(codes[c], key=lambda p: ((base.dt(p['end']) - base.dt(p['begin'])).total_seconds(), p['id']))
                    for c in base.CODES}
        start = max(base.dt(p['begin']) for p in selected.values())
        end = min(base.dt(p['end']) for p in selected.values())
        if (end - start).days >= read(CFG)['minimum_metadata_days']:
            options.append(((end - start).total_seconds(), sub, selected, start, end))
    if not options: return None
    _, sub, selected, start, end = max(options, key=lambda q: (q[0], q[1]))
    return {'sublocation': sub, 'start': start.isoformat(), 'end': end.isoformat(),
            'series': {c: {k: selected[c].get(k) for k in ('id', 'unit_of_measure', 'begin', 'end')}
                       for c in base.CODES}}


def screen():
    p = plan(); cfg = read(CFG); known = set(p['excluded_stations'])
    results = []
    for row in p['candidates']:
        sid = row['station_id']; r = dict(row, links=[], receipts={})
        try:
            url = base.META + '?' + urllib.parse.urlencode({'monitoring_location_id': sid, 'f': 'json', 'limit': 1000})
            meta, receipt = base.fetch(url, f'network/{sid}_metadata')
            r['receipts']['metadata'] = receipt['sha256']
            if any(l.get('rel') == 'next' for l in meta.get('links', [])): raise ValueError('Paginated metadata')
            r['selection'] = select_series(meta)
            if not r['selection']: raise ValueError('No compatible common five-channel interval')
            feature, rr = base.fetch(f'{base.NLDI}/{sid}?f=json', f'network/{sid}_feature')
            if not feature.get('features') or not feature['features'][0]['properties'].get('comid'):
                raise ValueError('No NLDI COMID')
            r['receipts']['feature'] = rr['sha256']
            for mode in ('UT', 'DD'):
                url = f'{base.NLDI}/{sid}/navigation/{mode}/nwissite?f=json&distance={cfg["network_distance_km"]}&excludeGeometry=true'
                data, rr = base.fetch(url, f'network/{sid}_{mode}')
                if any(l.get('rel') == 'next' for l in data.get('links', [])): raise ValueError('Paginated navigation')
                r['receipts'][mode] = rr['sha256']
                r['links'].extend(f['properties'].get('identifier') for f in data.get('features', []))
            r['links'] = sorted({s for s in r['links'] if s and s != sid})
            r['prior_links'] = sorted(set(r['links']) & known)
            r['status'] = 'linked_prior' if r['prior_links'] else 'candidate'
        except (ValueError, OSError, RuntimeError) as exc:
            r['status'] = 'unresolved'; r['error'] = str(exc)
        results.append(r)
        print('V14 screen', sid, r['status'], flush=True)
    save(OUT / 'network_screen.json', {'plan_sha256': sha(OUT / 'plan.json'), 'candidates': results,
         'independence_certified': False})


def freeze_candidates():
    p = plan(); net = read(OUT / 'network_screen.json')
    assert net['plan_sha256'] == sha(OUT / 'plan.json')
    options = sorted((r for r in net['candidates'] if r['status'] == 'candidate'), key=lambda r: rank(r['station_id']))
    chosen, ids, huc8 = [], set(), set()
    for r in options:
        sid, h = r['station_id'], r['huc12'][:8]
        if h in huc8 or set(r['links']) & ids or any(sid in q['links'] for q in chosen): continue
        chosen.append(r); ids.add(sid); huc8.add(h)
    save(OUT / 'candidate_freeze.json', {'network_sha256': sha(OUT / 'network_screen.json'),
        'candidates': chosen, 'selection': 'Hash order, one per HUC8, bounded network links excluded.',
        'target_statistics_used': False})
    print('V14 network-screened candidates', len(chosen), flush=True)


def periods(selection):
    start, end = base.dt(selection['start']), base.dt(selection['end'])
    day = timedelta(days=1); first = start.replace(hour=0, minute=0, second=0, microsecond=0) + day
    last = end - timedelta(days=35)
    if last < first: return []
    # Spread candidates through the available interval without using sensor values.
    dates = [first + timedelta(days=int(v)) for v in np.linspace(0, (last-first).days, 12)]
    dates.sort(key=lambda d: rank(d.isoformat()))
    return list(dict.fromkeys(dates))[:read(CFG)['maximum_periods_per_station']]


def acquire():
    plan(); cfg = read(CFG); frozen = read(OUT / 'candidate_freeze.json')
    assert frozen['network_sha256'] == sha(OUT / 'network_screen.json')
    accepted, audit, windows = [], [], []
    for r in frozen['candidates']:
        sid = r['station_id']; receipt = OUT / 'station_quality' / (sid + '.json')
        if receipt.exists():
            saved = read(receipt); assert saved['candidate_freeze_sha256'] == sha(OUT / 'candidate_freeze.json')
            audit.append(saved)
            if saved['accepted']: accepted.append(saved['station']); windows.extend(saved['windows'])
            continue
        options, attempts = [], []
        for start in periods(r['selection']):
            if any(abs((start - t).total_seconds()) < (cfg['window_days']+cfg['embargo_days'])*86400 for t, _, _ in options):
                continue
            try:
                x, receipts, cadence = base.period_values(sid, r['selection'], start, cfg['window_days'])
                coverage = np.isfinite(x).mean(axis=0)
                ok = all(v >= cfg['minimum_channel_coverage'] for v in coverage) and all(v in (300, 900) for v in cadence.values())
                attempts.append({'start': start.isoformat(), 'coverage': coverage.tolist(), 'cadence': cadence,
                    'receipts': [q['sha256'] for q in receipts], 'eligible': bool(ok)})
                if ok: options.append((start, x, attempts[-1]['receipts']))
            except (ValueError, OSError, RuntimeError) as exc:
                attempts.append({'start': start.isoformat(), 'error': str(exc), 'eligible': False})
            if len(options) == 2: break
        ww = []
        if len(options) == 2:
            for i, (start, x, receipts) in enumerate(options):
                wid = f'{sid}_{i}'; path = OUT / 'windows' / (wid + '.npz'); path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    with np.load(path, allow_pickle=False) as f: assert np.array_equal(x, f['values'], equal_nan=True)
                else: np.savez_compressed(path, values=x)
                ww.append({'id': wid, 'station': sid, 'huc8': r['huc12'][:8], 'huc2': r['huc12'][:2],
                           'start_utc': start.isoformat(), 'sha256': sha(path), 'source_receipts': receipts})
        station = {'station': sid, 'huc12': r['huc12']}
        result = {'candidate_freeze_sha256': sha(OUT / 'candidate_freeze.json'), 'station': station,
                  'accepted': len(ww) == 2, 'windows': ww, 'attempts': attempts}
        save(receipt, result); audit.append(result)
        if result['accepted']: accepted.append(station); windows.extend(ww)
        print('V14 quality', sid, 'accepted' if ww else 'insufficient', flush=True)
    regions = sorted({s['huc12'][:2] for s in accepted})
    save(OUT / 'cohort_freeze.json', {'candidate_freeze_sha256': sha(OUT / 'candidate_freeze.json'),
        'accepted': accepted, 'windows': windows, 'huc2_regions': regions,
        'quality_receipt_hashes': {s['station']['station']: sha(OUT / 'station_quality' / (s['station']['station']+'.json')) for s in audit},
        'meets_station_goal': len(accepted) >= cfg['minimum_stations_goal'] and len(regions) >= cfg['minimum_huc2_goal'],
        'target_statistics_used': False, 'independence_certified': False})
    print('V14 frozen', len(accepted), 'stations', len(regions), 'regions', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare', 'screen', 'freeze', 'acquire'])
    {'prepare': prepare, 'screen': screen, 'freeze': freeze_candidates, 'acquire': acquire}[p.parse_args().stage]()
