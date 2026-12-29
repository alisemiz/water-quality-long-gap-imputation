"""Matched partial-outage context and cross-fitted residual-path pilot."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

import physical_event_hybrid_v5 as v5
from verify_hybrid_development_v3 import longest_run

ROOT = v5.ROOT
CFG = ROOT / 'configs/modeling/partial_context_distribution_v7.json'
OUT = ROOT / 'data/interim/modeling/reports/partial_context_distribution_v7'
SOURCE = v5.OUT
read, save, digest = v5.read, v5.save, v5.digest
PATTERNS = ('target_only', 'paired', 'all_hidden')


def source_inputs():
    return {name: digest(SOURCE / name) for name in ['manifest.json', 'development_hashes.json', 'check_hashes.json']}


def prepare(cfg):
    manifest = read(SOURCE / 'manifest.json'); stations = sorted({w['station'] for w in manifest['windows']})
    selected = []
    for sid in stations:
        options = [w for w in manifest['windows'] if w['station'] == sid and w['days'] == cfg['window_days']]
        options.sort(key=lambda w: hashlib.sha256(f'{cfg["seed"]}|{w["id"]}'.encode()).digest())
        if len(options) < cfg['windows_per_station']:
            raise ValueError(f'Insufficient 30-day blocks for {sid}')
        selected.extend(options[:cfg['windows_per_station']])
    assert len(stations) >= cfg['minimum_donor_stations'] + 1
    for w in selected:
        assert digest(SOURCE / 'windows' / f'{w["id"]}.npz') == w['sha256']
    save(OUT / 'manifest.json', {'config_sha256': digest(CFG), 'script_sha256': digest(Path(__file__)),
         'source_inputs': source_inputs(), 'bundle_sha256': digest(v5.v4.v3.BUNDLE / 'bundle_manifest.json'),
         'stations': stations, 'windows': selected, 'independent_final': False})


def verify():
    m = read(OUT / 'manifest.json')
    assert m['config_sha256'] == digest(CFG) and m['script_sha256'] == digest(Path(__file__))
    assert m['source_inputs'] == source_inputs() and m['bundle_sha256'] == digest(v5.v4.v3.BUNDLE / 'bundle_manifest.json')
    return m


def environment():
    cfg = read(v5.v4.v3.BUNDLE / 'config/model_bundle.json')
    return cfg, np.array([cfg['scaler_parameters'][c]['center'] for c in v5.CODES]), np.array([cfg['scaler_parameters'][c]['scale'] for c in v5.CODES])


def infer(cfg):
    m = verify(); config, centers, scales = environment()
    bundle = read(v5.v4.v3.BUNDLE / 'bundle_manifest.json')
    for name, h in bundle['file_sha256'].items():
        assert digest(v5.v4.v3.BUNDLE / name) == h
    # Match the V5 all-hidden diffusion noise seed for paired context comparisons.
    inference_seed = read(v5.CFG)['seed']
    torch.set_num_threads(2); torch.manual_seed(inference_seed)
    models = v5.v4.v3.runtime.load_models(torch, v5.v4.v3.BUNDLE, config, 'cpu'); hashes = {}
    for w in m['windows']:
        path = SOURCE / 'windows' / f'{w["id"]}.npz'; assert digest(path) == w['sha256']
        with np.load(path, allow_pickle=False) as f:
            z = (f['values'] - centers) / scales
        for target in cfg['targets']:
            ch = target['channel']
            for frac in cfg['fractions']:
                n = round(len(z) * frac); left = (len(z) - n) // 2
                for pattern, channels in target['patterns'].items():
                    mask = np.zeros_like(z, dtype=bool); mask[left:left+n, channels] = True
                    visible = ~mask; ti = np.arange(left, left+n)
                    planes = np.concatenate([np.where(visible, z, 0), visible, mask,
                                             np.zeros_like(mask), np.zeros_like(mask)], axis=1)
                    cond = torch.from_numpy(planes.T[None].astype('float32')); pred = {}
                    print('Inference', w['id'], ch, frac, pattern, flush=True)
                    with torch.inference_mode():
                        for kind in v5.KINDS:
                            if kind == 'anchor_v':
                                draws = models[kind].sample(cond, num_samples=cfg['diffusion_draws'], sample_chunk_size=1,
                                    generator=torch.Generator().manual_seed(inference_seed))[0].numpy().transpose(0, 2, 1)
                                pred[kind] = np.median(draws[:, ti, ch], axis=0)
                            else:
                                pred[kind] = models[kind](cond)[0].numpy().T[ti, ch]
                    observed = np.flatnonzero(visible[:, ch]); anchor = np.interp(ti, observed, z[observed, ch])
                    name = f'forecasts/{w["id"]}_{ch}_{frac:.1f}_{pattern}.npz'; out = OUT / name
                    v5.v4.v3.save_npz(out, experts=np.stack([pred[k] for k in v5.KINDS]), anchor=anchor, target=z[ti, ch], time=ti)
                    hashes[name] = digest(out)
    save(OUT / 'forecast_hashes.json', hashes)


def load(cfg, m):
    _, centers, scales = environment(); hashes = read(OUT / 'forecast_hashes.json')
    source_hashes = {**read(SOURCE / 'development_hashes.json'), **read(SOURCE / 'check_hashes.json')}
    records = {}
    for w in m['windows']:
        assert digest(SOURCE / 'windows' / f'{w["id"]}.npz') == w['sha256']
        with np.load(SOURCE / 'windows' / f'{w["id"]}.npz', allow_pickle=False) as f:
            z = (f['values'] - centers) / scales
        for target in cfg['targets']:
            ch = target['channel']
            for frac in cfg['fractions']:
                full = f'forecasts/{w["id"]}_{frac:.1f}.npz'; assert digest(SOURCE / full) == source_hashes[full]
                with np.load(SOURCE / full, allow_pickle=False) as f:
                    sel = f['channel'] == ch
                    full_record = {'experts': f['experts'][:, sel], 'anchor': f['anchor'][sel],
                                   'target': f['target'][sel], 'time': f['time'][sel]}
                for pattern in PATTERNS:
                    if pattern == 'all_hidden':
                        r = full_record
                    else:
                        name = f'forecasts/{w["id"]}_{ch}_{frac:.1f}_{pattern}.npz'; assert digest(OUT / name) == hashes[name]
                        with np.load(OUT / name, allow_pickle=False) as f:
                            r = {k: f[k] for k in f.files}
                    assert np.array_equal(r['time'], full_record['time']) and np.allclose(r['target'], full_record['target'])
                    assert np.allclose(r['anchor'], full_record['anchor']) and np.allclose(r['target'], z[r['time'], ch])
                    records[(w['station'], ch, frac, pattern)] = r
    return records, centers, scales


def project(p, ch, centers, scales, cfg):
    return np.maximum(p, -centers[ch] / scales[ch]) if ch in cfg['hard_nonnegative_channels'] else p


def candidates(r, ch, centers, scales, cfg):
    x, a = r['experts'], r['anchor']; equal = x.mean(axis=0)
    raw = {'interpolation': a, **dict(zip(v5.KINDS, x)), 'equal_four': equal}
    for s in cfg['mix_strengths']:
        if s != 1:
            raw[f'mix_{s}'] = a + s * (equal - a)
    return {k: project(p, ch, centers, scales, cfg) for k, p in raw.items()}


def crps(samples, target):
    x = np.asarray(samples); y = np.asarray(target)
    return float(np.mean(np.abs(x - y)) - 0.5 * np.mean(np.abs(x[:, None] - x[None, :])))


def distribution_metrics(samples, target, levels, lo, hi):
    med = np.median(samples, axis=0); score = 0.5 * np.abs(target - med); coverage, width = {}, {}
    for level in levels:
        alpha = 1 - level
        lower, upper = np.quantile(samples, [alpha / 2, 1 - alpha / 2], axis=0)
        interval = upper - lower + 2 / alpha * np.maximum(lower - target, 0) + 2 / alpha * np.maximum(target - upper, 0)
        score = score + alpha / 2 * interval
        coverage[str(level)] = float(np.mean((target >= lower) & (target <= upper)))
        width[str(level)] = float(np.mean(upper - lower))
    def events(a):
        return [float(a.max()), float(a.min()), float(a.argmax() / 4), float(a.argmin() / 4),
                longest_run(a > hi) / 4, longest_run(a < lo) / 4, float(np.std(a))]
    event_y = events(target); event_x = np.array([events(a) for a in samples])
    return {'crps': crps(samples, target), 'wis': float(np.mean(score / (len(levels) + 0.5))),
        'median_nmae': float(np.abs(med - target).mean()), 'coverage': coverage, 'width': width,
        'event_crps': {name: crps(event_x[:, i], event_y[i]) for i, name in enumerate(
            ['peak', 'dip', 'peak_time_hours', 'dip_time_hours', 'high_longest_hours', 'low_longest_hours', 'std'])}}


def evaluate(cfg):
    m = verify(); records, centers, scales = load(cfg, m); stations = m['stations']
    point_rows, distribution_rows, selections, context_rows = [], [], [], []
    points = {key: candidates(r, key[1], centers, scales, cfg) for key, r in records.items()}
    def choose(train, ch, frac, pattern):
        names = list(points[(train[0], ch, frac, pattern)])
        return min(names, key=lambda name: np.mean([np.abs(points[(s, ch, frac, pattern)][name] -
                        records[(s, ch, frac, pattern)]['target']).mean() for s in train]))
    for outer in stations:
        train = [s for s in stations if s != outer]
        for target in cfg['targets']:
            ch = target['channel']; threshold_data = np.concatenate([records[(s, ch, .6, 'all_hidden')]['target'] for s in train])
            lo, hi = np.quantile(threshold_data, [.1, .9])
            for frac in cfg['fractions']:
                for pattern in PATTERNS:
                    key = (outer, ch, frac, pattern); y = records[key]['target']; selected = choose(train, ch, frac, pattern)
                    donor_names = {s: choose([t for t in train if t != s], ch, frac, pattern) for s in train}
                    selections.append({'outer': outer, 'channel': v5.CODES[ch], 'fraction': frac, 'pattern': pattern,
                        'selected': selected, 'donor_crossfit_candidates': donor_names, 'thresholds_normalized': [float(lo), float(hi)]})
                    for name, p in {**points[key], 'selected': points[key][selected]}.items():
                        point_rows.append({'station': outer, 'channel': v5.CODES[ch], 'fraction': frac, 'pattern': pattern,
                            'method': name, 'nmae': float(np.abs(p - y).mean()), 'mae': float(np.abs(p - y).mean() * scales[ch])})
                        if pattern != 'all_hidden':
                            full = (outer, ch, frac, 'all_hidden')
                            context_rows.append({'station': outer, 'channel': v5.CODES[ch], 'fraction': frac, 'pattern': pattern,
                                'method': name, 'nmae': float(np.abs(p - y).mean()),
                                'all_hidden_nmae': float(np.abs(points[full][name] - y).mean())})
                    selected_point = points[key][selected]; anchor = points[key]['interpolation']
                    selected_residuals = np.stack([records[(s, ch, frac, pattern)]['target'] -
                        points[(s, ch, frac, pattern)][donor_names[s]] for s in train])
                    anchor_residuals = np.stack([records[(s, ch, frac, pattern)]['target'] -
                        points[(s, ch, frac, pattern)]['interpolation'] for s in train])
                    distributions = {'selected_point': selected_point[None], 'interpolation_point': anchor[None],
                        'selected_empirical': project(selected_point + selected_residuals, ch, centers, scales, cfg),
                        'interpolation_empirical': project(anchor + anchor_residuals, ch, centers, scales, cfg)}
                    for name, samples in distributions.items():
                        distribution_rows.append({'station': outer, 'channel': v5.CODES[ch], 'fraction': frac,
                            'pattern': pattern, 'method': name, 'members': len(samples),
                            **distribution_metrics(samples, y, cfg['interval_levels'], lo, hi)})
    aggregate = []
    for ch in [v5.CODES[t['channel']] for t in cfg['targets']]:
        for frac in cfg['fractions']:
            for pattern in PATTERNS:
                for method in ['selected_point', 'interpolation_point', 'selected_empirical', 'interpolation_empirical']:
                    subset = [r for r in distribution_rows if r['channel'] == ch and r['fraction'] == frac and r['pattern'] == pattern and r['method'] == method]
                    aggregate.append({'channel': ch, 'fraction': frac, 'pattern': pattern, 'method': method,
                        'crps': float(np.mean([r['crps'] for r in subset])), 'wis': float(np.mean([r['wis'] for r in subset])),
                        'median_nmae': float(np.mean([r['median_nmae'] for r in subset])),
                        'coverage': {str(q): float(np.mean([r['coverage'][str(q)] for r in subset])) for q in cfg['interval_levels']},
                        'width': {str(q): float(np.mean([r['width'][str(q)] for r in subset])) for q in cfg['interval_levels']},
                        'event_crps': {k: float(np.mean([r['event_crps'][k] for r in subset])) for k in subset[0]['event_crps']}})
    save(OUT / 'scores.json', {'point_rows': point_rows, 'context_rows': context_rows, 'distribution_rows': distribution_rows,
        'distribution_aggregate': aggregate, 'selections': selections, 'independent_final': False,
        'limitations': 'Four exposed stations, one block each; three donor paths per outer fold. Intervals are exploratory and not guaranteed calibrated.'})
    save(OUT / 'verification.json', {'status': 'passed', 'stations': len(stations), 'point_rows': len(point_rows),
        'distribution_rows': len(distribution_rows), 'context_rows': len(context_rows), 'target_masks_matched': True,
        'outer_excluded_from_selection_and_calibration': True, 'scores_sha256': digest(OUT / 'scores.json'), 'independent_final': False})
    print('Scored', len(point_rows), 'point and', len(distribution_rows), 'distribution rows', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['prepare', 'infer', 'evaluate'])
    args = parser.parse_args(); cfg = read(CFG)
    {'prepare': prepare, 'infer': infer, 'evaluate': evaluate}[args.stage](cfg)
