"""Fixed four-expert oxygen validation on a prospectively screened cohort."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import partial_context_distribution_v7 as v7
from verify_hybrid_development_v3 import longest_run

ROOT = v7.ROOT
CFG = ROOT / 'configs/modeling/independent_oxygen_validation_v10d.json'
OUT = ROOT / 'data/interim/modeling/reports/independent_oxygen_validation_v10d'
COHORT = ROOT / 'data/interim/modeling/reports/independent_basins_v10d'
BUNDLE = v7.v5.v4.v3.BUNDLE


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    b = (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
    if p.exists() and p.read_bytes() != b:
        raise FileExistsError(p)
    if not p.exists():
        p.write_bytes(b)


def bindings():
    cfg = read(CFG); cohort = read(COHORT / 'cohort_freeze.json')
    assert cohort['target_statistics_or_scores_used'] is False
    bundle = read(BUNDLE / 'bundle_manifest.json')
    for name, expected in bundle['file_sha256'].items():
        assert sha(BUNDLE / name) == expected, name
    for w in cohort['windows']:
        assert sha(COHORT / 'windows' / (w['id'] + '.npz')) == w['sha256']
    for r in cohort['accepted']:
        for name, expected in r.get('source_files', {}).items():
            assert sha(ROOT / name) == expected, name
    return {'config_sha256': sha(CFG), 'script_sha256': sha(Path(__file__)),
            'cohort_sha256': sha(COHORT / 'cohort_freeze.json'),
            'plan_sha256': sha(COHORT / 'plan.json'),
            'network_sha256': sha(COHORT / 'network_screen.json'),
            'bundle_sha256': sha(BUNDLE / 'bundle_manifest.json'),
            'threshold_source_sha256': sha(ROOT / cfg['event_threshold_source'])}


def prepare():
    b = bindings(); cohort = read(COHORT / 'cohort_freeze.json'); cfg = read(CFG)
    windows = cohort['windows']; stations = sorted({w['station'] for w in windows})
    assert len({w['id'] for w in windows}) == len(windows)
    assert all(sum(w['station'] == s for w in windows) == cfg['minimum_windows_per_station'] for s in stations)
    save(OUT / 'manifest.json', {'bindings': b, 'stations': stations, 'windows': windows,
         'support_passed': cohort['minimum_support_passed'], 'independent_final': False})
    print('Protocol frozen', len(stations), 'stations', len(windows), 'blocks', flush=True)


def verify():
    m = read(OUT / 'manifest.json')
    assert m['bindings'] == bindings()
    return m


def infer():
    m = verify(); cfg = read(CFG)
    if not m['windows']:
        raise ValueError('No complete blocks; inference cannot run')
    config, centers, scales = v7.environment()
    seed = read(v7.v5.CFG)['seed']
    torch.set_num_threads(2); torch.manual_seed(seed)
    models = v7.v5.v4.v3.runtime.load_models(torch, BUNDLE, config, 'cpu')
    hashes = {}
    for w in m['windows']:
        with np.load(COHORT / 'windows' / (w['id'] + '.npz'), allow_pickle=False) as f:
            z = (f['values'] - centers) / scales
        assert z.shape == (30 * 96, 5) and np.isfinite(z[:, 2]).all()
        assert np.all(np.isfinite(z).mean(axis=0) >= 0.9)
        ch = cfg['target_channel']
        for frac in cfg['fractions']:
            n = round(len(z) * frac); left = (len(z) - n) // 2
            ti = np.arange(left, left + n)
            for pattern, channels in cfg['patterns'].items():
                name = f'forecasts/{w["id"]}_{frac:.1f}_{pattern}.npz'
                path = OUT / name; receipt = path.with_suffix('.sha256.json')
                if path.exists() and receipt.exists():
                    assert read(receipt)['sha256'] == sha(path)
                    assert read(receipt)['manifest_sha256'] == sha(OUT / 'manifest.json')
                    hashes[name] = sha(path)
                    continue
                if path.exists() or receipt.exists():
                    raise FileExistsError(f'Incomplete forecast requires inspection: {path}')
                mask = np.zeros_like(z, dtype=bool); mask[left:left+n, channels] = True
                natural = ~np.isfinite(z) & ~mask
                visible = ~(mask | natural)
                planes = np.concatenate([np.where(visible, z, 0), visible, mask,
                                         natural, np.zeros_like(mask)], axis=1)
                cond = torch.from_numpy(planes.T[None].astype('float32')); pred = {}
                print('Inference', w['id'], frac, pattern, flush=True)
                with torch.inference_mode():
                    for kind in v7.v5.KINDS:
                        if kind == 'anchor_v':
                            draws = models[kind].sample(cond, num_samples=cfg['diffusion_draws'],
                                sample_chunk_size=1, generator=torch.Generator().manual_seed(seed))[0].numpy().transpose(0, 2, 1)
                            pred[kind] = np.median(draws[:, ti, ch], axis=0)
                        else:
                            pred[kind] = models[kind](cond)[0].numpy().T[ti, ch]
                obs = np.flatnonzero(visible[:, ch]); anchor = np.interp(ti, obs, z[obs, ch])
                experts = np.stack([pred[k] for k in v7.v5.KINDS])
                assert np.isfinite(experts).all()
                v7.v5.v4.v3.save_npz(path, experts=experts, anchor=anchor, target=z[ti, ch], time=ti)
                save(receipt, {'sha256': sha(path), 'manifest_sha256': sha(OUT / 'manifest.json')})
                hashes[name] = sha(path)
    save(OUT / 'forecast_hashes.json', {'manifest_sha256': sha(OUT / 'manifest.json'), 'files': hashes})


def event_errors(p, y, lo, hi):
    return {'peak_error': float(abs(p.max() - y.max())),
            'dip_error': float(abs(p.min() - y.min())),
            'peak_time_error_hours': float(abs(int(p.argmax()) - int(y.argmax())) / 4),
            'dip_time_error_hours': float(abs(int(p.argmin()) - int(y.argmin())) / 4),
            'high_duration_error_hours': float(abs(longest_run(p > hi) - longest_run(y > hi)) / 4),
            'low_duration_error_hours': float(abs(longest_run(p < lo) - longest_run(y < lo)) / 4),
            'std_error': float(abs(p.std() - y.std()))}


def evaluate():
    m = verify(); cfg = read(CFG); hashes = read(OUT / 'forecast_hashes.json')
    assert hashes['manifest_sha256'] == sha(OUT / 'manifest.json')
    _, centers, scales = v7.environment(); ch = cfg['target_channel']
    floor = -centers[ch] / scales[ch]
    lo, hi = read(ROOT / cfg['event_threshold_source'])['thresholds_normalized']
    rows, contexts = [], []
    for w in m['windows']:
        with np.load(COHORT / 'windows' / (w['id'] + '.npz'), allow_pickle=False) as f:
            z = (f['values'] - centers) / scales
        for frac in cfg['fractions']:
            cases = {}
            for pattern in cfg['patterns']:
                name = f'forecasts/{w["id"]}_{frac:.1f}_{pattern}.npz'
                assert sha(OUT / name) == hashes['files'][name]
                with np.load(OUT / name, allow_pickle=False) as f:
                    x, a, y, ti = (f[k] for k in ('experts', 'anchor', 'target', 'time'))
                assert np.allclose(y, z[ti, ch]) and x.shape == (4, len(y))
                p = {'interpolation': np.maximum(a, floor),
                     **{k: np.maximum(v, floor) for k, v in zip(v7.v5.KINDS, x)},
                     'equal_four': np.maximum(x.mean(axis=0), floor)}
                cases[pattern] = (p, y, ti)
            full, fy, ft = cases['all_hidden']
            for pattern, (points, y, ti) in cases.items():
                assert np.array_equal(ti, ft) and np.allclose(y, fy)
                assert np.allclose(points['interpolation'], full['interpolation'])
                for method, pred in points.items():
                    err = float(np.abs(pred - y).mean())
                    base = {'station': w['station'], 'window': w['id'], 'huc2': w['huc2'], 'exposure': w['exposure'],
                            'fraction': frac, 'pattern': pattern, 'method': method}
                    rows.append({**base, 'nmae': err, 'mae_mg_l': err * float(scales[ch]),
                                 **event_errors(pred, y, lo, hi)})
                    if pattern != 'all_hidden':
                        contexts.append({**base, 'context_nmae': err,
                            'all_hidden_nmae': float(np.abs(full[method] - y).mean())})
    def avg(rs, field):
        return float(np.mean([r[field] for r in rs]))
    def station_scores(pattern, method, fraction=None):
        return {s: avg([r for r in rows if r['station'] == s and r['pattern'] == pattern
                         and r['method'] == method and (fraction is None or r['fraction'] == fraction)], 'nmae')
                for s in m['stations']}
    if not m['stations']:
        raise ValueError('Empty cohort')
    a = station_scores('target_only', 'interpolation'); b = station_scores('target_only', 'equal_four')
    av = np.array(list(a.values())); bv = np.array(list(b.values())); delta = av - bv
    rng = np.random.default_rng(cfg['seed'])
    samples = rng.integers(0, len(delta), size=(cfg['bootstrap_replicates'], len(delta)))
    ci = np.quantile(delta[samples].mean(axis=1), [.025, .975])
    gain = float(delta.mean() / av.mean()) if av.mean() else 0.0
    wins = float(np.mean(delta > 0))
    passed = bool(m['support_passed'] and len(delta) >= cfg['minimum_stations']
                  and len({w['huc2'] for w in m['windows']}) >= cfg['minimum_huc2']
                  and gain >= cfg['minimum_relative_nmae_gain']
                  and wins >= cfg['minimum_station_win_fraction'] and ci[0] > 0)
    aggregates = []
    for pattern in cfg['patterns']:
        for frac in cfg['fractions']:
            for method in ['interpolation', *v7.v5.KINDS, 'equal_four']:
                subset = [r for r in rows if r['pattern'] == pattern and r['fraction'] == frac and r['method'] == method]
                fields = ['nmae', 'mae_mg_l', 'peak_error', 'dip_error', 'peak_time_error_hours',
                          'dip_time_error_hours', 'high_duration_error_hours', 'low_duration_error_hours', 'std_error']
                aggregates.append({'pattern': pattern, 'fraction': frac, 'method': method,
                                   **{k: avg(subset, k) for k in fields}})
    primary = {'interpolation_nmae': float(av.mean()), 'equal_four_nmae': float(bv.mean()),
               'relative_gain': gain, 'station_win_fraction': wins, 'paired_station_bootstrap_95': ci.tolist(),
               'station_interpolation': a, 'station_equal_four': b, 'preregistered_success': passed}
    exposure_summary = {}
    for exposure in sorted({w['exposure'] for w in m['windows']}):
        stations = sorted({w['station'] for w in m['windows'] if w['exposure'] == exposure})
        aa = float(np.mean([a[s] for s in stations])); bb = float(np.mean([b[s] for s in stations]))
        exposure_summary[exposure] = {'stations': stations, 'interpolation_nmae': aa, 'equal_four_nmae': bb,
                                      'relative_gain': (aa-bb)/aa if aa else 0.0}
    save(OUT / 'scores.json', {'primary': primary, 'rows': rows, 'contexts': contexts, 'aggregates': aggregates,
         'exposure_summary': exposure_summary,
         'support_passed': m['support_passed'], 'independence_certified': False,
         'interpretation': 'Spatial dependence may remain. Bootstrap is descriptive; no calibration or selection on this cohort.'})
    save(OUT / 'verification.json', {'status': 'passed', 'scores_sha256': sha(OUT / 'scores.json'),
         'forecast_hashes_sha256': sha(OUT / 'forecast_hashes.json'), 'matched_masks': True,
         'bundle_unchanged': True, 'rows': len(rows)})
    print(json.dumps(primary, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare', 'infer', 'evaluate'])
    stage = p.parse_args().stage
    {'prepare': prepare, 'infer': infer, 'evaluate': evaluate}[stage]()
