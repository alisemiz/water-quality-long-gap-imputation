"""V10c acquisition amendment: enforce actual 37-day separation before stopping."""
import argparse
import hashlib
from datetime import timedelta

import numpy as np
import independent_basins_v10c as base


def amendment():
    base.plan()
    return {'script_sha256': base.sha(__file__), 'plan_sha256': base.sha(base.OUT / 'plan.json'),
            'network_sha256': base.sha(base.OUT / 'network_screen.json'),
            'reason': 'Month changes can occur within one retrieval period; require two embargo-separated blocks before stopping.',
            'target_scores_seen': False}


def acquire():
    assert base.read(base.OUT / 'acquisition_amendment.json') == amendment()
    cfg = base.read(base.CFG); p = base.plan()
    screen = base.read(base.OUT / 'network_screen.json')
    assert screen['plan_sha256'] == base.sha(base.OUT / 'plan.json')
    candidates = [r for r in screen['candidates'] if r['status'] == 'network_candidate']
    support, eligible = [], []
    separation = timedelta(days=cfg['window_days'] + cfg['embargo_days'])
    def choose(options):
        picked = []
        for rank, stamp, x in sorted(options, key=lambda q: q[0]):
            if all(abs(stamp - old) >= separation for old, _ in picked):
                picked.append((stamp, x))
            if len(picked) == cfg['windows_per_station']: break
        return picked
    for r in candidates:
        sid = r['station_id']; selected = r['selection']; options, receipts = [], []
        for year in (selected['last_year'], selected['last_year'] - 1):
            for season in cfg['season_starts']:
                start = base.dt(f'{year}-{season}T00:00:00Z')
                if start < base.dt(selected['common_start']) or start + timedelta(days=cfg['retrieval_days']) > base.dt(selected['common_end']):
                    continue
                try:
                    x, rr, cadence = base.period_values(sid, selected, start, cfg['retrieval_days'])
                except (ValueError, OSError, RuntimeError) as exc:
                    support.append({'station': sid, 'period': start.isoformat(), 'error': type(exc).__name__ + ': ' + str(exc)})
                    continue
                receipts.extend(rr); valid = np.isfinite(x); n = cfg['window_days'] * 96
                prefix = np.vstack([np.zeros((1, 5), dtype=int), np.cumsum(valid, axis=0)])
                count = 0
                for i in range(0, len(x) - n + 1, 96):
                    coverage = (prefix[i+n] - prefix[i]) / n
                    if coverage[2] != 1 or np.any(coverage[[0, 1, 3, 4]] < cfg['minimum_context_coverage']): continue
                    stamp = start + timedelta(seconds=i * 900)
                    rank = hashlib.sha256(f'{cfg["seed"]}|{sid}|{stamp.isoformat()}'.encode()).digest()
                    options.append((rank, stamp, x[i:i+n].copy())); count += 1
                support.append({'station': sid, 'period': start.isoformat(), 'cadence_seconds': cadence,
                                'eligible_daily_starts': count})
                if len(choose(options)) == cfg['windows_per_station']: break
            if len(choose(options)) == cfg['windows_per_station']: break
        picked = choose(options)
        if len(picked) == cfg['windows_per_station']:
            eligible.append({'station': sid, 'huc12': r['huc12'], 'links': r['links'], 'windows': picked,
                             'source_receipt_hashes': sorted({q['sha256'] for q in receipts})})
        print('Support', sid, len(picked), 'blocks', flush=True)
    accepted, used_huc, used_ids, windows = [], set(), set(), []
    for r in sorted(eligible, key=lambda q: (q['huc12'], q['station'])):
        h = r['huc12'][:8]
        if h in used_huc or set(r['links']) & used_ids or any(r['station'] in q['links'] for q in accepted): continue
        used_huc.add(h); used_ids.add(r['station'])
        accepted.append({k: v for k, v in r.items() if k != 'windows'})
        for i, (stamp, x) in enumerate(r['windows']):
            wid = f'{r["station"]}_{i}'; path = base.OUT / 'windows' / f'{wid}.npz'
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists(): np.savez_compressed(path, values=x)
            else:
                with np.load(path, allow_pickle=False) as f: assert np.array_equal(f['values'], x, equal_nan=True)
            windows.append({'id': wid, 'station': r['station'], 'huc8': h, 'huc4': h[:4], 'huc2': h[:2],
                            'start_utc': stamp.isoformat(), 'days': cfg['window_days'], 'sha256': base.sha(path)})
    regions = {r['huc12'][:2] for r in accepted}
    base.write(base.OUT / 'cohort_freeze.json', {
        'plan_sha256': base.sha(base.OUT / 'plan.json'), 'network_sha256': base.sha(base.OUT / 'network_screen.json'),
        'amendment_sha256': base.sha(base.OUT / 'acquisition_amendment.json'), 'accepted': accepted, 'windows': windows,
        'support_audit': support, 'huc2_regions': sorted(regions),
        'minimum_support_passed': len(accepted) >= cfg['minimum_stations'] and len(regions) >= cfg['minimum_huc2_regions'],
        'target_statistics_or_scores_used': False, 'independence_certified': False})
    print('Frozen', len(accepted), 'stations', len(regions), 'HUC2 regions', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare', 'acquire'])
    if p.parse_args().stage == 'prepare': base.write(base.OUT / 'acquisition_amendment.json', amendment())
    else: acquire()
