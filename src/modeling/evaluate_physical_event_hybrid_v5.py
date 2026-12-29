"""Score frozen V5 across station roles and replay integrity checks."""
import numpy as np
import torch

import physical_event_hybrid_v5 as e
import evaluate_physical_event_hybrid_v4 as ev4
from verify_hybrid_development_v3 import longest_run


def main():
    torch.set_num_threads(2)
    cfg = e.read(e.CFG); cfg4 = e.read(e.v4.CFG); manifest = e.verify(); env = e.v4.environment()
    centers, scales, _, _, thresholds = env
    receipt = e.read(e.OUT / 'fit_receipt.json')
    assert receipt['manifest_sha256'] == e.digest(e.OUT / 'manifest.json')
    assert receipt['checkpoint_sha256'] == e.digest(e.OUT / 'residual.pt')
    assert receipt['development_hashes_sha256'] == e.digest(e.OUT / 'development_hashes.json')
    model = e.LinearResidual(cfg['residual_cap_iqr'], receipt['selected_shrink'])
    model.load_state_dict(torch.load(e.OUT / 'residual.pt', map_location='cpu', weights_only=True)); model.eval()
    v4_model = ev4.load_model(cfg4)
    files = {**e.read(e.OUT / 'development_hashes.json'), **e.read(e.OUT / 'check_hashes.json')}
    for name, h in files.items():
        assert e.digest(e.OUT / name) == h
    rows, correlations, summary = [], [], []
    for w in manifest['windows']:
        path = e.OUT / 'windows' / f'{w["id"]}.npz'; assert e.digest(path) == w['sha256']
        with np.load(path, allow_pickle=False) as f:
            z = (f['values'] - centers) / scales
        for fraction in cfg['fractions']:
            name = f'forecasts/{w["id"]}_{fraction:.1f}.npz'
            with np.load(e.OUT / name, allow_pickle=False) as f:
                r = {k: f[k] for k in f.files}
            r['z'] = z
            c, t, y = (r[k] for k in ('channel', 'time', 'target'))
            n = round(len(z) * fraction); left = (len(z) - n) // 2
            mask = np.zeros_like(z, dtype=bool); mask[left:left+n, :] = True
            et, ec = np.where(mask)
            assert np.array_equal(t, et) and np.array_equal(c, ec) and np.allclose(y, z[t, c])
            methods = ev4.predictions(r, model, env, cfg4)
            methods['v5'] = methods.pop('v4')
            methods['v4'] = ev4.predictions(r, v4_model, env, cfg4)['v4']
            for method, p in methods.items():
                assert np.isfinite(p).all()
                for ch in range(5):
                    sel = c == ch; yy, pp, tt = y[sel], p[sel], t[sel]
                    lo, hi = (thresholds[:, ch] - centers[ch]) / scales[ch]; phys = pp * scales[ch] + centers[ch]
                    var = float(np.var(yy))
                    rows.append({'station': w['station'], 'role': w['role'], 'window': w['id'], 'fraction': fraction,
                        'method': method, 'channel': e.CODES[ch], 'cells': int(sel.sum()),
                        'nmae': float(np.abs(pp - yy).mean()), 'mae': float(np.abs(pp - yy).mean() * scales[ch]),
                        'peak_error': float(abs(pp.max() - yy.max()) * scales[ch]), 'dip_error': float(abs(pp.min() - yy.min()) * scales[ch]),
                        'peak_time_error_hours': abs(int(tt[pp.argmax()]) - int(tt[yy.argmax()])) / 4,
                        'dip_time_error_hours': abs(int(tt[pp.argmin()]) - int(tt[yy.argmin()])) / 4,
                        'high_duration_error_hours': abs(int(np.sum(pp > hi)) - int(np.sum(yy > hi))) / 4,
                        'low_duration_error_hours': abs(int(np.sum(pp < lo)) - int(np.sum(yy < lo))) / 4,
                        'high_longest_error_hours': abs(longest_run(pp > hi) - longest_run(yy > hi)) / 4,
                        'low_longest_error_hours': abs(longest_run(pp < lo) - longest_run(yy < lo)) / 4,
                        'variance_ratio': float(np.var(pp) / var) if var > 1e-12 else None,
                        'negative_count': int(np.sum(phys < -1e-8)) if ch in (1, 2, 4) else 0,
                        'ph_screen_count': int(np.sum((phys < 0) | (phys > 14))) if ch == 3 else 0})
                for a, b in [(0, 2), (2, 3), (1, 4)]:
                    def corr(x):
                        aa, bb = x[c == a], x[c == b]
                        return float(np.corrcoef(aa, bb)[0, 1]) if min(np.std(aa), np.std(bb)) > 1e-12 else None
                    actual, pred = corr(y), corr(p)
                    correlations.append({'window': w['id'], 'fraction': fraction, 'method': method, 'channels': [e.CODES[a], e.CODES[b]],
                        'observed_r': actual, 'predicted_r': pred,
                        'absolute_error': abs(actual - pred) if actual is not None and pred is not None else None})
            for method in sorted(methods):
                subset = [r for r in rows if r['window'] == w['id'] and r['fraction'] == fraction and r['method'] == method]
                summary.append({'station': w['station'], 'role': w['role'], 'window': w['id'], 'fraction': fraction, 'method': method,
                    'mean_channel_nmae': float(np.mean([r['nmae'] for r in subset])),
                    'negative_count': sum(r['negative_count'] for r in subset), 'ph_screen_count': sum(r['ph_screen_count'] for r in subset)})
    aggregate = []
    for role in ('fit', 'validation', 'check'):
        for method in sorted({r['method'] for r in summary}):
            for frac in cfg['fractions']:
                subset = [r for r in summary if r['role'] == role and r['method'] == method and r['fraction'] == frac]
                stations = sorted({r['station'] for r in subset})
                val = np.mean([np.mean([r['mean_channel_nmae'] for r in subset if r['station'] == s]) for s in stations])
                aggregate.append({'role': role, 'method': method, 'fraction': frac, 'station_mean_nmae': float(val)})
    e.save(e.OUT / 'scores.json', {'aggregate': aggregate, 'summary': summary, 'rows': rows, 'correlations': correlations,
        'independent_final': False, 'thresholds': 'V3 fit-only physical p10/p90',
        'v1': 'Long-family point-weight transfer; diffusion median of four draws'})
    bundle = e.read(e.v4.v3.BUNDLE / 'bundle_manifest.json')
    for name, h in bundle['file_sha256'].items():
        assert e.digest(e.v4.v3.BUNDLE / name) == h, name
    for name, h in manifest['source_manifests'].items():
        assert e.digest(e.ROOT / name) == h, name
    intervals = []
    for w in manifest['windows']:
        from datetime import datetime
        start = datetime.fromisoformat(w['start_utc']).timestamp(); end = start + w['days'] * 86400
        for sid, a, b in intervals:
            if sid == w['station']:
                assert end + cfg['embargo_days'] * 86400 <= a or b + cfg['embargo_days'] * 86400 <= start
        intervals.append((w['station'], start, end))
    e.save(e.OUT / 'verification.json', {'status': 'passed', 'v1_files_verified': len(bundle['file_sha256']),
        'source_manifests_verified': len(manifest['source_manifests']), 'forecast_files_verified': len(files),
        'channel_score_rows': len(rows), 'same_masks_verified': True, 'station_block_embargo_verified': True,
        'scores_sha256': e.digest(e.OUT / 'scores.json'), 'evaluation_script_sha256': e.digest(e.Path(__file__)),
        'checkpoint_sha256': receipt['checkpoint_sha256'], 'independent_final': False})
    print('Verified', len(files), 'forecasts and', len(rows), 'channel scores', flush=True)


if __name__ == '__main__':
    main()
