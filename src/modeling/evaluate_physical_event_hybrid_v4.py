"""Paired context ablation, event/physics scoring and integrity checks for V4."""
import argparse

import numpy as np
import torch

import physical_event_hybrid_v4 as e
from verify_hybrid_development_v3 import longest_run


def load_model(cfg):
    receipt = e.read(e.OUT / 'fit_receipt.json')
    assert receipt['manifest_sha256'] == e.digest(e.OUT / 'manifest.json')
    assert receipt['checkpoint_sha256'] == e.digest(e.OUT / 'residual.pt')
    model = e.Residual(cfg['hidden_width'], cfg['max_residual_iqr'])
    model.load_state_dict(torch.load(e.OUT / 'residual.pt', map_location='cpu', weights_only=True))
    return model.eval()


def context(cfg):
    m = e.verify_protocol(); model = load_model(cfg)
    torch.set_num_threads(2); torch.manual_seed(cfg['seed'])
    config = e.read(e.v3.BUNDLE / 'config/model_bundle.json')
    models = e.v3.runtime.load_models(torch, e.v3.BUNDLE, config, 'cpu')
    centers, scales = e.environment()[:2]; hashes = {}
    for w in m['windows']:
        with np.load(e.OUT / 'windows' / f'{w["id"]}.npz', allow_pickle=False) as f:
            z = (f['values'] - centers) / scales
        for fraction in cfg['mask_fractions']:
            n = round(len(z) * fraction); left = (len(z) - n) // 2
            for name, channels in [('do_only', [2]), ('temperature_do', [0, 2])]:
                mask = np.zeros_like(z, dtype=bool); mask[left:left + n, channels] = True
                visible = ~mask; ti, ci = np.where(mask)
                planes = np.concatenate([np.where(visible, z, 0), visible, mask,
                                         np.zeros_like(mask), np.zeros_like(mask)], axis=1)
                condition = torch.from_numpy(planes.T[None].astype('float32')); pred = {}
                print('Context', w['id'], fraction, name, flush=True)
                with torch.inference_mode():
                    for kind in e.KINDS:
                        if kind == 'anchor_v':
                            draws = models[kind].sample(condition, num_samples=cfg['diffusion_draws'], sample_chunk_size=1,
                                generator=torch.Generator().manual_seed(cfg['seed']))[0].numpy().transpose(0, 2, 1)
                            pred[kind] = np.median(draws[:, ti, ci], axis=0)
                        else:
                            pred[kind] = models[kind](condition)[0].numpy().T[ti, ci]
                line = np.zeros_like(z)
                for c in channels:
                    ix = np.flatnonzero(visible[:, c]); line[:, c] = np.interp(np.arange(len(z)), ix, z[ix, c])
                file = f'context/{w["id"]}_{fraction:.1f}_{name}.npz'
                e.v3.save_npz(e.OUT / file, experts=np.stack([pred[k] for k in e.KINDS]), anchor=line[ti, ci],
                              target=z[ti, ci], channel=ci, time=ti)
                hashes[file] = e.digest(e.OUT / file)
    e.save(e.OUT / 'context_hashes.json', {'checkpoint_sha256': e.digest(e.OUT / 'residual.pt'), 'files': hashes})


def predictions(r, model, env, cfg):
    centers, scales, weights, alpha, _ = env
    x, a, y, c, t = (r[k] for k in ('experts', 'anchor', 'target', 'channel', 'time'))
    base = a + alpha[c] * ((weights[c].T * x).sum(axis=0) - a)
    frozen = e.read(e.v3.BUNDLE / 'config/model_bundle.json')['fusion_rules']['groups']
    v1 = np.array([[next(g['weights'][k] for g in frozen if g['window_family'] == 'long' and g['parameter_code'] == ch)
                    for k in e.KINDS] for ch in e.CODES])
    features = e.record(r['z'], x, a, y, c, t, env)['features']
    with torch.inference_mode():
        residual = model(torch.from_numpy(features)).numpy()
    raw = base + residual
    def project(p):
        out = p.copy()
        for ch in cfg['hard_nonnegative_channels']:
            sel = c == ch; out[sel] = np.maximum(out[sel], -centers[ch] / scales[ch])
        return out
    return {'interpolation': a, **dict(zip(e.KINDS, x)), 'equal_four': x.mean(axis=0),
            'v1_long_weights_transfer': (v1[c].T * x).sum(axis=0), 'v3': base,
            'v3_projected': project(base), 'v4': project(raw)}


def read_record(file, z):
    with np.load(file, allow_pickle=False) as f:
        r = {k: f[k] for k in f.files}
    assert np.allclose(r['target'], z[r['time'], r['channel']])
    r['z'] = z
    return r


def score(cfg):
    m = e.verify_protocol(); model = load_model(cfg); env = e.environment()
    centers, scales, _, _, thresholds = env
    main_hashes = e.read(e.OUT / 'forecast_hashes.json'); ctx_hashes = e.read(e.OUT / 'context_hashes.json')
    for collection in (main_hashes, ctx_hashes):
        assert collection['checkpoint_sha256'] == e.digest(e.OUT / 'residual.pt')
        for name, h in collection['files'].items():
            assert e.digest(e.OUT / name) == h
    rows, context_rows, correlations = [], [], []
    max_difference = 0.0
    for w in m['windows']:
        path = e.OUT / 'windows' / f'{w["id"]}.npz'; assert e.digest(path) == w['sha256']
        with np.load(path, allow_pickle=False) as f:
            z = (f['values'] - centers) / scales
        for fraction in cfg['mask_fractions']:
            r = read_record(e.OUT / f'forecasts/{w["id"]}_{fraction:.1f}.npz', z)
            c, t, y = (r[k] for k in ('channel', 'time', 'target'))
            n = round(len(z) * fraction); left = (len(z) - n) // 2
            mask = np.zeros_like(z, dtype=bool); mask[left:left+n, :] = True
            et, ec = np.where(mask); assert np.array_equal(t, et) and np.array_equal(c, ec)
            methods = predictions(r, model, env, cfg)
            max_difference = max(max_difference, float(np.max(np.abs(methods['v4'] - methods['v3_projected']))))
            for method, p in methods.items():
                assert np.isfinite(p).all()
                for ch in range(5):
                    sel = c == ch; yy = y[sel]; pp = p[sel]; scale = scales[ch]; center = centers[ch]
                    lo, hi = (thresholds[:, ch] - center) / scale; phys = pp * scale + center
                    var = float(np.var(yy)); tt = t[sel]
                    rows.append({'window': w['id'], 'fraction': fraction, 'channel': e.CODES[ch], 'method': method,
                        'cells': int(sel.sum()), 'nmae': float(np.abs(pp - yy).mean()), 'mae': float(np.abs(pp - yy).mean() * scale),
                        'peak_error': float(abs(pp.max() - yy.max()) * scale), 'dip_error': float(abs(pp.min() - yy.min()) * scale),
                        'peak_time_error_hours': float(abs(int(tt[pp.argmax()]) - int(tt[yy.argmax()])) / 4),
                        'dip_time_error_hours': float(abs(int(tt[pp.argmin()]) - int(tt[yy.argmin()])) / 4),
                        'high_duration_error_hours': float(abs(np.sum(pp > hi) - np.sum(yy > hi)) / 4),
                        'low_duration_error_hours': float(abs(np.sum(pp < lo) - np.sum(yy < lo)) / 4),
                        'high_longest_error_hours': abs(longest_run(pp > hi) - longest_run(yy > hi)) / 4,
                        'low_longest_error_hours': abs(longest_run(pp < lo) - longest_run(yy < lo)) / 4,
                        'variance_ratio': float(np.var(pp) / var) if var > 1e-12 else None,
                        'negative_count': int(np.sum(phys < -1e-8)) if ch in (1, 2, 4) else 0,
                        'ph_screen_count': int(np.sum((phys < 0) | (phys > 14))) if ch == 3 else 0})
                for a, b in [(0, 2), (2, 3), (1, 4)]:
                    def corr(v):
                        aa, bb = v[c == a], v[c == b]
                        return float(np.corrcoef(aa, bb)[0, 1]) if min(np.std(aa), np.std(bb)) > 1e-12 else None
                    actual, predicted = corr(y), corr(p)
                    correlations.append({'window': w['id'], 'fraction': fraction, 'method': method, 'channels': [e.CODES[a], e.CODES[b]],
                        'observed_r': actual, 'predicted_r': predicted,
                        'absolute_error': abs(actual - predicted) if actual is not None and predicted is not None else None})
            for name in ['do_only', 'temperature_do']:
                cr = read_record(e.OUT / f'context/{w["id"]}_{fraction:.1f}_{name}.npz', z)
                cp = predictions(cr, model, env, cfg); cs = cr['channel'] == 2; ms = c == 2
                assert np.array_equal(cr['time'][cs], t[ms])
                for method in methods:
                    context_rows.append({'window': w['id'], 'fraction': fraction, 'context': name, 'method': method,
                        'do_nmae': float(np.abs(cp[method][cs] - cr['target'][cs]).mean()),
                        'do_nmae_all_hidden': float(np.abs(methods[method][ms] - y[ms]).mean())})
    summary = []
    for w in m['windows']:
        for frac in cfg['mask_fractions']:
            for method in sorted({r['method'] for r in rows}):
                subset = [r for r in rows if r['window'] == w['id'] and r['fraction'] == frac and r['method'] == method]
                summary.append({'window': w['id'], 'fraction': frac, 'method': method,
                    'mean_channel_nmae': float(np.mean([r['nmae'] for r in subset])),
                    'negative_count': sum(r['negative_count'] for r in subset), 'ph_screen_count': sum(r['ph_screen_count'] for r in subset)})
    e.save(e.OUT / 'scores.json', {'summary': summary, 'rows': rows, 'context': context_rows, 'correlations': correlations,
        'independent_final': False, 'thresholds': 'V3 fit-only p10/p90; event errors within gap',
        'v1': 'Long-family transferred point weights; diffusion median of four draws'})
    bundle = e.read(e.v3.BUNDLE / 'bundle_manifest.json')
    for name, h in bundle['file_sha256'].items():
        assert e.digest(e.v3.BUNDLE / name) == h, name
    e.save(e.OUT / 'verification.json', {'status': 'passed', 'v1_files_verified': len(bundle['file_sha256']),
        'score_rows': len(rows), 'context_rows': len(context_rows), 'same_masks_verified': True,
        'max_v4_vs_projected_v3_difference': max_difference, 'independent_final': False,
        'evaluation_script_sha256': e.digest(e.Path(__file__)), 'scores_sha256': e.digest(e.OUT / 'scores.json'),
        'checkpoint_sha256': e.digest(e.OUT / 'residual.pt')})
    print('Scored', len(rows), 'channel rows; max V4/projected V3 difference', max_difference, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['context', 'score'])
    args = parser.parse_args(); {'context': context, 'score': score}[args.stage](e.read(e.CFG))
