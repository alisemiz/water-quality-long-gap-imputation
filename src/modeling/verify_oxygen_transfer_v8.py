"""Independent V8 replay of calibration selection and transfer scores."""
from datetime import datetime

import numpy as np

import oxygen_transfer_distribution_v8 as e
from verify_partial_context_distribution_v7 import empirical_crps
from verify_partial_events_v7 import events


def main():
    cfg = e.read(e.CFG); cal = e.frozen(); manifest = e.read(e.OUT / 'manifest.json')
    old, donors, centers, scales = e.old_records(); scores = e.read(e.OUT / 'scores.json')
    assert not set(donors).intersection(w['station'] for w in manifest['windows'])
    ch = cfg['target_channel']; floor = -centers[ch]/scales[ch]
    def bounds(stations):
        return np.quantile(np.concatenate([old[(s, .6, 'all_hidden')]['target'] for s in stations]), [.1, .9])
    def measure(samples, y, lo, hi):
        event_y = events(y, lo, hi); event_x = np.array([events(x, lo, hi) for x in samples])
        return empirical_crps(samples, y), [empirical_crps(event_x[:, i], event_y[i]) for i in range(7)]
    max_error, calibration_rows = 0., 0
    for row in cal['history']:
        method, spread = row['method'], row['spread']; station_values = []
        for held in donors:
            train = [s for s in donors if s != held]; lo, hi = bounds(train); vals = []
            for frac in cfg['fractions']:
                for pat in cfg['patterns']:
                    r = old[(held, frac, pat)]
                    residual = np.stack([old[(s, frac, pat)]['target']-old[(s, frac, pat)][method] for s in train])
                    samples = np.maximum(r[method]+spread*residual, floor)
                    crps, ev = measure(samples, r['target'], lo, hi)
                    vals.append(crps + .05*(ev[0]+ev[1])/2 + .05*(ev[4]+ev[5])/2/(len(r['target'])/4))
            value = float(np.mean(vals)); error = abs(value-row['station_scores'][held]); max_error = max(max_error, error)
            assert error < 1e-9; station_values.append(value); calibration_rows += 1
        assert abs(float(np.mean(station_values))-row['mean_objective']) < 1e-9
    for method in e.METHODS:
        best = min((r for r in cal['history'] if r['method'] == method),
                   key=lambda r: (r['mean_objective'], abs(r['spread']-1)))
        assert best['spread'] == cal['selected_spread'][method]
    assert np.allclose(bounds(donors), cal['thresholds_normalized'])
    hashes = e.read(e.OUT / 'forecast_hashes.json'); assert hashes['calibration_sha256'] == e.digest(e.OUT / 'calibration.json')
    for name, h in hashes['files'].items():
        assert e.digest(e.OUT / name) == h
    dlookup = {(r['window'], r['fraction'], r['pattern'], r['method']): r for r in scores['distribution_rows']}
    plookup = {(r['window'], r['fraction'], r['pattern'], r['method']): r for r in scores['point_rows']}
    lo, hi = cal['thresholds_normalized']; n_dist = n_point = 0
    for w in manifest['windows']:
        for frac in cfg['fractions']:
            for pat in cfg['patterns']:
                with np.load(e.OUT / f'forecasts/{w["id"]}_{frac:.1f}_{pat}.npz', allow_pickle=False) as f:
                    x, a, y = (f[k] for k in ('experts', 'anchor', 'target'))
                methods = {'interpolation': np.maximum(a, floor), 'equal_four': np.maximum(x.mean(axis=0), floor)}
                for name, p in methods.items():
                    row = plookup[(w['id'], frac, pat, name)]
                    assert abs(float(np.abs(p-y).mean())-row['nmae']) < 1e-9; n_point += 1
                    residual = np.stack([old[(s, frac, pat)]['target']-old[(s, frac, pat)][name] for s in donors])
                    for suffix, samples in [('point', p[None]), ('raw_paths', np.maximum(p+residual, floor)),
                            ('calibrated_paths', np.maximum(p+cal['selected_spread'][name]*residual, floor))]:
                        r = dlookup[(w['id'], frac, pat, f'{name}_{suffix}')]; crps, ev = measure(samples, y, lo, hi)
                        error = abs(crps-r['crps']); maximum = max(max_error, error, *(abs(v-r['event_crps'][k]) for v, k in zip(ev,
                            ['peak', 'dip', 'peak_time_hours', 'dip_time_hours', 'high_longest_hours', 'low_longest_hours', 'std'])))
                        max_error = max(max_error, maximum); assert maximum < 1e-9; n_dist += 1
    pages = 0
    for name, h in manifest['source_manifests'].items():
        p = e.ROOT / name; assert e.digest(p) == h
        for page in e.read(p)['pages']:
            assert e.digest(p.parent / page['file']) == page['sha256']; pages += 1
    bundle = e.read(e.v7.v5.v4.v3.BUNDLE / 'bundle_manifest.json')
    for name, h in bundle['file_sha256'].items():
        assert e.digest(e.v7.v5.v4.v3.BUNDLE / name) == h
    intervals = []
    for w in manifest['windows']:
        start = datetime.fromisoformat(w['start_utc']).timestamp(); end = start + w['days']*86400
        for sid, a, b in intervals:
            if sid == w['station']:
                assert end + cfg['embargo_days']*86400 <= a or b + cfg['embargo_days']*86400 <= start
        intervals.append((w['station'], start, end))
    e.save(e.OUT / 'verification.json', {'status': 'passed', 'calibration_station_scores_replayed': calibration_rows,
        'transfer_point_scores_replayed': n_point, 'transfer_distribution_and_event_rows_replayed': n_dist,
        'source_pages_verified': pages, 'v1_files_verified': len(bundle['file_sha256']),
        'max_numeric_difference': max_error, 'donor_station_exclusion_verified': True,
        'scores_sha256': e.digest(e.OUT / 'scores.json'), 'script_sha256': e.digest(e.Path(__file__)), 'independent_final': False})
    print('Verified', calibration_rows, 'calibration scores and', n_dist, 'transfer distributions')


if __name__ == '__main__':
    main()
