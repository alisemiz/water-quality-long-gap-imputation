"""V10d supplement: quality-only archived stations, separated from fresh V10c."""
import argparse
import csv
import gzip
import hashlib
import json
import shutil
from datetime import datetime, timedelta, timezone

import numpy as np
import independent_basins_v10c as base

CORE = base.OUT
OUT = CORE.with_name('independent_basins_v10d')
REPORTS = CORE.parent
ROOT = base.ROOT
GATES = [('next_research_station_expansion_v2_2', 'research_v2_2'),
         ('next_research_station_second_round_v2_2b', 'research_v2_2b'),
         ('next_research_station_third_round_v2_2c', 'research_v2_2c')]
CODES = base.CODES


def prepare():
    core = base.read(CORE / 'cohort_freeze.json'); plan = base.read(CORE / 'plan.json')
    inventory = ROOT / base.read(base.CFG)['source']
    by = {r['station_id']: r for r in csv.DictReader(inventory.open(encoding='utf-8-sig'))}
    known = set(plan['known_stations']) | {r['station'] for r in core['accepted']}
    blocked_huc4 = set(plan['excluded_huc4'])
    used = {w['huc8'] for w in core['windows']}
    options, gate_hashes = [], {}
    for report, raw in GATES:
        path = REPORTS / report / 'station_gate.csv'
        gate_hashes[str(path.relative_to(ROOT)).replace('\\', '/')] = base.sha(path)
        for g in csv.DictReader(path.open(encoding='utf-8-sig')):
            sid = g['station_id']; m = by.get(sid, {}); h = m.get('huc12', '')
            if (sid in known or not m or m['state'] == 'California' or len(h) < 8 or h[:4] in blocked_huc4
                or h[:8] in used or g.get('all_channels_source15') != 'True'
                or g.get('numerical_target_statistics_computed') != 'False'): continue
            options.append({'station': sid, 'huc12': h, 'raw_root': raw, 'quality_blocks_18d': int(g['full5_18d'])})
    candidates = []
    for r in sorted(options, key=lambda q: (-q['quality_blocks_18d'], q['station'])):
        if r['huc12'][:8] in used: continue
        used.add(r['huc12'][:8]); candidates.append(r)
    base.write(OUT / 'plan.json', {'script_sha256': base.sha(__file__), 'core_sha256': base.sha(CORE / 'cohort_freeze.json'),
        'inventory_sha256': base.sha(inventory), 'gate_hashes': gate_hashes, 'known_stations': sorted(known),
        'candidates': candidates, 'selection': 'Previously sealed quality-only archives; one per HUC8, ranked by prior 18-day availability then ID.',
        'target_scores_seen': False})
    print('Supplement candidates', len(candidates), flush=True)


def plan():
    p = base.read(OUT / 'plan.json')
    assert p['script_sha256'] == base.sha(__file__) and p['core_sha256'] == base.sha(CORE / 'cohort_freeze.json')
    assert p['inventory_sha256'] == base.sha(ROOT / base.read(base.CFG)['source'])
    for name, h in p['gate_hashes'].items(): assert base.sha(ROOT / name) == h
    return p


def screen():
    p = plan(); known = set(p['known_stations']); ids = {r['station'] for r in p['candidates']}
    rows = []
    for r in p['candidates']:
        sid = r['station']; result = dict(r); links = set()
        try:
            feature, fr = base.fetch(f'{base.NLDI}/{sid}?f=json', f'network/{sid}_feature')
            if not feature.get('features') or not feature['features'][0]['properties'].get('comid'):
                raise ValueError('NLDI COMID unavailable')
            result['feature_sha256'] = fr['sha256']; result['route_hashes'] = {}
            for mode in ('UT', 'DD'):
                url = f'{base.NLDI}/{sid}/navigation/{mode}/nwissite?f=json&distance=2000&excludeGeometry=true'
                data, rr = base.fetch(url, f'network/{sid}_{mode}')
                if any(l.get('rel') == 'next' for l in data.get('links', [])): raise ValueError('Paginated route')
                links.update(f['properties'].get('identifier') for f in data.get('features', []))
                result['route_hashes'][mode] = rr['sha256']
            result['links'] = sorted((links & (known | ids)) - {sid})
            result['status'] = 'linked_prior' if links & known else 'candidate'
        except (ValueError, OSError, RuntimeError) as exc:
            result['status'] = 'unresolved'; result['error'] = str(exc)
        rows.append(result); print('Supplement screen', sid, result['status'], flush=True)
    base.write(OUT / 'network_screen.json', {'plan_sha256': base.sha(OUT / 'plan.json'), 'candidates': rows})


def year_data(root, sid, year):
    start = datetime(year, 1, 1, tzinfo=timezone.utc)
    end = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
    x = np.full((int((end-start).total_seconds()/900), 5), np.nan)
    sources = {}
    for c, code in enumerate(CODES):
        mp = root / 'sealed_observations' / sid / code / str(year) / 'manifest.json'
        m = base.read(mp)
        if m['status'] != 'complete' or m['station_id'] != sid or m['code'] != code: raise ValueError('Incomplete source')
        sources[str(mp.relative_to(ROOT)).replace('\\', '/')] = base.sha(mp)
        seen = set(); duplicates = set()
        for page in m['pages']:
            path = mp.parent / page['file']
            if base.sha(path) != page['sha256']: raise ValueError('Source hash mismatch')
            sources[str(path.relative_to(ROOT)).replace('\\', '/')] = page['sha256']
            data = json.loads(gzip.decompress(path.read_bytes()))
            for feature in data.get('features', []):
                p = feature['properties']
                if p.get('time_series_id') != m['series_id'] or p.get('unit_of_measure') not in base.UNITS[code]:
                    raise ValueError('Series or unit mismatch')
                t = base.dt(p['time']); offset = (t-start).total_seconds()
                if offset < 0 or offset >= len(x)*900 or offset % 900: continue
                i = int(offset//900)
                if i in seen: duplicates.add(i)
                seen.add(i)
                if p.get('approval_status') != 'Approved' or p.get('qualifier') not in (None, '', []): continue
                try: v = float(p['value'])
                except (ValueError, TypeError): continue
                if np.isfinite(v): x[i, c] = v
        if duplicates: x[list(duplicates), c] = np.nan
    return start, x, sources


def acquire():
    p = plan(); net = base.read(OUT / 'network_screen.json')
    assert net['plan_sha256'] == base.sha(OUT / 'plan.json')
    core = base.read(CORE / 'cohort_freeze.json')
    accepted = [{**r, 'exposure': 'fresh_v10c'} for r in core['accepted']]
    windows = [{**w, 'exposure': 'fresh_v10c'} for w in core['windows']]
    dest = OUT / 'windows'; dest.mkdir(parents=True, exist_ok=True)
    for w in windows:
        src = CORE / 'windows' / (w['id'] + '.npz'); target = dest / src.name
        assert base.sha(src) == w['sha256']
        if not target.exists(): shutil.copyfile(src, target)
        assert base.sha(target) == w['sha256']
    audit = []; used_huc = {w['huc8'] for w in windows}; used_ids = {r['station'] for r in accepted}
    for r in net['candidates']:
        sid = r['station']; h = r['huc12'][:8]
        if r['status'] != 'candidate' or h in used_huc or set(r.get('links', [])) & used_ids:
            audit.append({'station': sid, 'status': 'network_or_huc_excluded'}); continue
        root = ROOT / 'data/raw' / r['raw_root']
        folders = [root / 'sealed_observations' / sid / c for c in CODES]
        years = set.intersection(*[{int(d.name) for d in f.iterdir() if d.is_dir() and d.name.isdigit()}
                                   if f.exists() else set() for f in folders])
        options, sources = [], {}
        for year in sorted(years, reverse=True):
            try: start, x, files = year_data(root, sid, year)
            except (ValueError, OSError, KeyError) as exc:
                audit.append({'station': sid, 'year': year, 'error': str(exc)}); continue
            sources.update(files); valid = np.isfinite(x); n = 30*96
            prefix = np.vstack([np.zeros((1, 5), dtype=int), np.cumsum(valid, axis=0)])
            for i in range(0, len(x)-n+1, 96):
                cov = (prefix[i+n]-prefix[i])/n
                if cov[2] != 1 or np.any(cov[[0,1,3,4]] < .9): continue
                stamp = start + timedelta(seconds=i*900)
                rank = hashlib.sha256(f'20261230|{sid}|{stamp.isoformat()}'.encode()).digest()
                options.append((rank, stamp, x[i:i+n].copy()))
            chosen = []
            for _, stamp, values in sorted(options, key=lambda q: q[0]):
                if all(abs(stamp-old) >= timedelta(days=37) for old, _ in chosen): chosen.append((stamp, values))
                if len(chosen) == 2: break
            if len(chosen) == 2: break
        if not options: chosen = []
        if len(chosen) != 2:
            audit.append({'station': sid, 'status': 'insufficient_blocks', 'eligible_daily_starts': len(options)}); continue
        accepted.append({'station': sid, 'huc12': r['huc12'], 'links': r['links'],
                         'exposure': 'previously_quality_screened', 'source_files': sources})
        used_huc.add(h); used_ids.add(sid)
        for i, (stamp, values) in enumerate(chosen):
            wid = f'{sid}_{i}'; path = dest / (wid + '.npz')
            if path.exists():
                with np.load(path, allow_pickle=False) as f: assert np.array_equal(f['values'], values, equal_nan=True)
            else: np.savez_compressed(path, values=values)
            windows.append({'id': wid, 'station': sid, 'huc8': h, 'huc4': h[:4], 'huc2': h[:2],
                            'start_utc': stamp.isoformat(), 'days': 30, 'sha256': base.sha(path),
                            'exposure': 'previously_quality_screened'})
        audit.append({'station': sid, 'status': 'accepted', 'eligible_daily_starts': len(options)})
        print('Supplement support', sid, '2 blocks', flush=True)
    regions = sorted({w['huc2'] for w in windows})
    base.write(OUT / 'cohort_freeze.json', {'plan_sha256': base.sha(OUT / 'plan.json'),
        'network_sha256': base.sha(OUT / 'network_screen.json'), 'core_sha256': base.sha(CORE / 'cohort_freeze.json'),
        'accepted': accepted, 'windows': windows, 'support_audit': audit, 'huc2_regions': regions,
        'minimum_support_passed': len(accepted) >= 5 and len(regions) >= 3,
        'target_statistics_or_scores_used': False, 'independence_certified': False,
        'scope': 'Fresh V10c plus previously sealed, quality-screened unscored archives; bounded NLDI absence cannot certify independence.'})
    print('Frozen', len(accepted), 'stations', len(regions), 'HUC2 regions', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare', 'screen', 'acquire'])
    stage = p.parse_args().stage
    {'prepare': prepare, 'screen': screen, 'acquire': acquire}[stage]()
