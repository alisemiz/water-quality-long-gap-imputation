"""Quality-only selection of new exploratory oxygen-transfer stations."""
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import physical_event_hybrid_v5 as v5

ROOT = v5.ROOT
CFG = ROOT / 'configs/modeling/oxygen_transfer_distribution_v8.json'
OUT = ROOT / 'data/interim/modeling/reports/oxygen_transfer_distribution_v8'
read, save, digest = v5.read, v5.save, v5.digest
NETWORK = [
    'data/interim/modeling/reports/next_research_station_expansion_v2_2/network_routes.csv',
    'data/interim/modeling/reports/next_research_recent_year_v2_2d/network_audit.json',
    'data/interim/modeling/reports/next_research_station_third_round_v2_2c/network_connections.csv',
]


def main():
    cfg = read(CFG); old = read(v5.OUT / 'manifest.json')
    old_stations = {w['station'] for w in old['windows']}
    assert not old_stations.intersection(s['id'] for s in cfg['stations'])
    windows, audit, sources = [], [], {}
    embargo = cfg['embargo_days'] * 86400
    for station in cfg['stations']:
        sid = station['id']; years = {}; options = []
        for root, requested in station['sources'].items():
            for year in requested:
                try:
                    start, x, hashes = v5.year_data(sid, root, year)
                except (ValueError, FileNotFoundError) as exc:
                    audit.append({'station': sid, 'year': year, 'error': str(exc)}); continue
                sources.update(hashes); years[year] = x
                good = np.isfinite(x).all(axis=1); prefix = np.r_[0, np.cumsum(~good)]; counts = {}
                for days in cfg['preferred_window_days']:
                    n = days * 96; count = 0
                    for i in range(0, len(x)-n+1, 96):
                        if prefix[i+n] != prefix[i]:
                            continue
                        rank = hashlib.sha256(f'{cfg["seed"]}|{sid}|{year}|{days}|{i}'.encode()).digest()
                        options.append((days, rank, year, i, start+i*900)); count += 1
                    counts[str(days)] = count
                audit.append({'station': sid, 'year': year, 'eligible_daily_starts': counts})
        options.sort(key=lambda x: (-x[0], x[1])); chosen = []
        for days, _, year, i, start in options:
            if any(not (start+days*86400+embargo <= t or t+n+embargo <= start) for t, n in chosen):
                continue
            wid = f'{sid}_{year}_{len(chosen)}'; path = OUT / 'windows' / f'{wid}.npz'
            v5.v4.v3.save_npz(path, values=years[year][i:i+days*96])
            windows.append({'id': wid, 'station': sid, 'days': days,
                'start_utc': datetime.fromtimestamp(start, timezone.utc).isoformat(), 'sha256': digest(path),
                'network_note': station['network_note']})
            chosen.append((start, days*86400))
            if len(chosen) == cfg['windows_per_station']:
                break
        print(sid, 'selected', len(chosen), 'blocks', flush=True)
    if not windows:
        raise ValueError('No complete eligible blocks')
    save(OUT / 'manifest.json', {'config_sha256': digest(CFG), 'audit_script_sha256': digest(Path(__file__)),
        'source_manifests': sources, 'network_records': {p: digest(ROOT / p) for p in NETWORK},
        'prior_v5_manifest_sha256': digest(v5.OUT / 'manifest.json'), 'support_audit': audit, 'windows': windows,
        'independent_final': False, 'selection_uses_target_statistics': False})


if __name__ == '__main__':
    main()
