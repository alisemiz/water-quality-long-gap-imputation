"""Verify V3 artifacts and independently replay point scores and event durations."""
from pathlib import Path

import numpy as np

import hybrid_development_v3 as e


def longest_run(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return int(np.max(ends - starts)) if len(starts) else 0


def main():
    cfg = e.read(e.CFG); m = e.read(e.OUT / 'manifest.json')
    fusion = e.read(e.OUT / 'fusion.json'); scores = e.read(e.OUT / 'scores.json')
    config = e.read(e.BUNDLE / 'config/model_bundle.json')
    bundle = e.read(e.BUNDLE / 'bundle_manifest.json')
    assert e.previous.sha(e.CFG) == m['config_sha256']
    assert e.previous.sha(Path(e.__file__)) == m['script_sha256']
    for name, digest in bundle['file_sha256'].items():
        assert e.previous.sha(e.BUNDLE / name) == digest, name
    for sources in m['source_manifests'].values():
        for name, digest in sources.items():
            assert e.previous.sha(e.ROOT / name) == digest, name
    for name, digest in e.read(e.OUT / 'forecast_hashes.json').items():
        assert e.previous.sha(e.OUT / name) == digest, name
    weights = np.array(fusion['weights']); alpha = np.array(fusion['alpha'])
    assert np.allclose(weights.sum(axis=1), 1) and np.all(weights >= cfg['minimum_expert_weight'] - 1e-6)
    assert np.all((alpha >= 0) & (alpha <= 1))
    centers = np.array([config['scaler_parameters'][c]['center'] for c in e.runtime.CODES])
    scales = np.array([config['scaler_parameters'][c]['scale'] for c in e.runtime.CODES])
    thresholds = np.array(fusion['fit_thresholds_physical_p10_p90'])
    v1 = np.array([[next(g['weights'][k] for g in config['fusion_rules']['groups']
                        if g['window_family'] == 'long' and g['parameter_code'] == c)
                    for k in e.KINDS] for c in e.runtime.CODES])
    lookup = {(r['window'], r['task'], r['method'], r['channel']): r for r in scores['rows']}
    replayed, events = 0, []
    for i, w in enumerate(m['windows']):
        path = e.OUT / 'windows' / f'{w["id"]}.npz'
        assert e.previous.sha(path) == w['window_sha256']
        with np.load(path, allow_pickle=False) as f:
            z = (f['values'] - centers) / scales
        for other in m['windows'][:i]:
            if w['station'] == other['station']:
                gap = cfg['embargo_days'] * 96
                assert (w['index'] + w['days'] * 96 + gap <= other['index'] or
                        other['index'] + other['days'] * 96 + gap <= w['index'])
        for task in cfg['tasks']:
            with np.load(e.OUT / 'forecasts' / f'{w["id"]}_{task["name"]}.npz', allow_pickle=False) as f:
                x, a, y, c, t = (f[k] for k in ('experts', 'anchor', 'target', 'channel', 'time'))
            expected = np.zeros_like(z, dtype=bool)
            left = (len(z) - task['days'] * 96) // 2
            expected[left:left + task['days'] * 96, task['channels']] = True
            et, ec = np.where(expected)
            assert np.array_equal(t, et) and np.array_equal(c, ec) and np.allclose(y, z[t, c])
            for ch in task['channels']:
                visible = np.flatnonzero(~expected[:, ch]); sel = c == ch
                assert np.allclose(a[sel], np.interp(t[sel], visible, z[visible, ch]))
            fused = (weights[c].T * x).sum(axis=0)
            methods = {'interpolation': a, **dict(zip(e.KINDS, x)), 'equal_four': x.mean(axis=0),
                       'v1_long_weights_transfer': (v1[c].T * x).sum(axis=0), 'v3_without_anchor': fused,
                       'v3': a + alpha[c] * (fused - a)}
            for j, kind in enumerate(e.KINDS):
                reduced = weights[c].T.copy(); reduced[j] = 0
                methods[f'v3_without_{kind}'] = a + alpha[c] * ((reduced * x).sum(axis=0) / reduced.sum(axis=0) - a)
            for method, p in methods.items():
                for ch in task['channels']:
                    sel = c == ch; row = lookup[(w['id'], task['name'], method, e.runtime.CODES[ch])]
                    assert np.isclose(np.abs(p[sel] - y[sel]).mean(), row['nmae'], atol=1e-9)
                    replayed += 1
                    if task['name'] == 'all_18d':
                        pred = p[sel] * scales[ch] + centers[ch]; target = y[sel] * scales[ch] + centers[ch]
                        lo, hi = thresholds[:, ch]
                        events.append({'window': w['id'], 'role': w['role'], 'method': method,
                            'channel': e.runtime.CODES[ch],
                            'observed_high_longest_hours': longest_run(target > hi) / 4,
                            'predicted_high_longest_hours': longest_run(pred > hi) / 4,
                            'observed_low_longest_hours': longest_run(target < lo) / 4,
                            'predicted_low_longest_hours': longest_run(pred < lo) / 4})
    assert replayed == len(scores['rows'])
    e.save(e.OUT / 'event_duration.json', {'thresholds': 'Fit-only physical p10/p90; longest contiguous run within gap',
                                         'rows': events})
    e.save(e.OUT / 'verification.json', {'status': 'passed', 'bundle_files_verified': len(bundle['file_sha256']),
        'score_rows_replayed': replayed, 'source_manifests_verified': sum(map(len, m['source_manifests'].values())),
        'window_embargo_verified': True, 'same_masks_and_targets_verified': True, 'independent_final': False,
        'evaluation_wrapper_sha256': e.previous.sha(e.ROOT / 'src/modeling/evaluate_hybrid_development_v3.py'),
        'verification_script_sha256': e.previous.sha(Path(__file__)),
        'artifact_sha256': {name: e.previous.sha(e.OUT / name) for name in
                            ['manifest.json', 'forecast_hashes.json', 'fusion.json', 'scores.json', 'diagnostics.json', 'event_duration.json']}})
    print('Verified', len(bundle['file_sha256']), 'V1 files and', replayed, 'score rows')


if __name__ == '__main__':
    main()
