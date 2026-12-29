"""Frozen V7 calibration and oxygen transfer to newly scored V8 stations."""
import argparse
from pathlib import Path

import numpy as np
import torch

import audit_oxygen_transfer_v8 as audit
import partial_context_distribution_v7 as v7

ROOT, CFG, OUT = audit.ROOT, audit.CFG, audit.OUT
read, save, digest = audit.read, audit.save, audit.digest
METHODS = ('interpolation', 'equal_four')


def protocol():
    m = read(OUT / 'manifest.json')
    assert m['config_sha256'] == digest(CFG) and m['audit_script_sha256'] == digest(ROOT / 'src/modeling/audit_oxygen_transfer_v8.py')
    for w in m['windows']:
        assert digest(OUT / 'windows' / f'{w["id"]}.npz') == w['sha256']
    return {'config_sha256': digest(CFG), 'script_sha256': digest(Path(__file__)),
        'audit_manifest_sha256': digest(OUT / 'manifest.json'), 'v7_manifest_sha256': digest(v7.OUT / 'manifest.json'),
        'v7_forecast_hashes_sha256': digest(v7.OUT / 'forecast_hashes.json'),
        'v7_source_inputs': v7.source_inputs(), 'bundle_sha256': digest(v7.v5.v4.v3.BUNDLE / 'bundle_manifest.json')}


def old_records():
    cfg = read(v7.CFG); m = v7.verify(); records, centers, scales = v7.load(cfg, m)
    ch = read(CFG)['target_channel']; result = {}
    for (sid, c, frac, pat), r in records.items():
        if c == ch:
            result[(sid, frac, pat)] = {'target': r['target'],
                'interpolation': v7.project(r['anchor'], ch, centers, scales, {'hard_nonnegative_channels': [ch]}),
                'equal_four': v7.project(r['experts'].mean(axis=0), ch, centers, scales, {'hard_nonnegative_channels': [ch]})}
    return result, m['stations'], centers, scales


def constrain(x, centers, scales, cfg):
    ch = cfg['target_channel']; return np.maximum(x, -centers[ch] / scales[ch])


def thresholds(records, stations):
    return np.quantile(np.concatenate([records[(s, .6, 'all_hidden')]['target'] for s in stations]), [.1, .9])


def event_vector(x, lo, hi):
    return np.array([x.max(), x.min(), v7.np.argmax(x) / 4, v7.np.argmin(x) / 4,
                     v7.longest_run(x > hi) / 4, v7.longest_run(x < lo) / 4, np.std(x)])


def objective(samples, y, lo, hi):
    e = v7.distribution_metrics(samples, y, [.5, .8], lo, hi)['event_crps']
    return v7.crps(samples, y) + .05 * (e['peak'] + e['dip']) / 2 + .05 * (
        e['high_longest_hours'] + e['low_longest_hours']) / 2 / (len(y) / 4)


def calibrate(cfg):
    binding = protocol(); records, stations, centers, scales = old_records(); history, selected = [], {}
    for method in METHODS:
        for spread in cfg['spread_scales']:
            station_scores = {}
            for held in stations:
                donors = [s for s in stations if s != held]; lo, hi = thresholds(records, donors); vals = []
                for frac in cfg['fractions']:
                    for pattern in cfg['patterns']:
                        r = records[(held, frac, pattern)]; residuals = np.stack([
                            records[(s, frac, pattern)]['target'] - records[(s, frac, pattern)][method] for s in donors])
                        samples = constrain(r[method] + spread * residuals, centers, scales, cfg)
                        vals.append(objective(samples, r['target'], lo, hi))
                station_scores[held] = float(np.mean(vals))
            history.append({'method': method, 'spread': spread, 'station_scores': station_scores,
                            'mean_objective': float(np.mean(list(station_scores.values())))})
        choices = [r for r in history if r['method'] == method]
        selected[method] = min(choices, key=lambda r: (r['mean_objective'], abs(r['spread']-1)))['spread']
    lo, hi = thresholds(records, stations)
    save(OUT / 'calibration.json', {'bindings': binding, 'donor_stations': stations, 'selected_spread': selected,
        'thresholds_normalized': [float(lo), float(hi)], 'history': history, 'new_station_targets_used': False})
    print('Frozen spread calibration', selected, flush=True)


def frozen():
    c = read(OUT / 'calibration.json'); assert c['bindings'] == protocol()
    return c


def infer(cfg):
    calibration = frozen(); m = read(OUT / 'manifest.json'); config, centers, scales = v7.environment()
    bundle = read(v7.v5.v4.v3.BUNDLE / 'bundle_manifest.json')
    for name, h in bundle['file_sha256'].items():
        assert digest(v7.v5.v4.v3.BUNDLE / name) == h
    seed = read(v7.v5.CFG)['seed']; torch.set_num_threads(2); torch.manual_seed(seed)
    models = v7.v5.v4.v3.runtime.load_models(torch, v7.v5.v4.v3.BUNDLE, config, 'cpu')
    hashes = {}
    for w in m['windows']:
        with np.load(OUT / 'windows' / f'{w["id"]}.npz', allow_pickle=False) as f:
            z = (f['values'] - centers) / scales
        ch = cfg['target_channel']
        for frac in cfg['fractions']:
            n = round(len(z)*frac); left = (len(z)-n)//2; ti = np.arange(left, left+n)
            for pattern, channels in cfg['patterns'].items():
                mask = np.zeros_like(z, dtype=bool); mask[left:left+n, channels] = True; visible = ~mask
                planes = np.concatenate([np.where(visible, z, 0), visible, mask, np.zeros_like(mask), np.zeros_like(mask)], axis=1)
                cond = torch.from_numpy(planes.T[None].astype('float32')); pred = {}
                print('Inference', w['id'], frac, pattern, flush=True)
                with torch.inference_mode():
                    for kind in v7.v5.KINDS:
                        if kind == 'anchor_v':
                            draws = models[kind].sample(cond, num_samples=cfg['diffusion_draws'], sample_chunk_size=1,
                                generator=torch.Generator().manual_seed(seed))[0].numpy().transpose(0, 2, 1)
                            pred[kind] = np.median(draws[:, ti, ch], axis=0)
                        else:
                            pred[kind] = models[kind](cond)[0].numpy().T[ti, ch]
                obs = np.flatnonzero(visible[:, ch]); anchor = np.interp(ti, obs, z[obs, ch])
                name = f'forecasts/{w["id"]}_{frac:.1f}_{pattern}.npz'
                v7.v5.v4.v3.save_npz(OUT / name, experts=np.stack([pred[k] for k in v7.v5.KINDS]),
                    anchor=anchor, target=z[ti, ch], time=ti)
                hashes[name] = digest(OUT / name)
    save(OUT / 'forecast_hashes.json', {'calibration_sha256': digest(OUT / 'calibration.json'), 'files': hashes})


def evaluate(cfg):
    cal = frozen(); m = read(OUT / 'manifest.json'); hashes = read(OUT / 'forecast_hashes.json')
    assert hashes['calibration_sha256'] == digest(OUT / 'calibration.json')
    old, donors, centers, scales = old_records(); lo, hi = cal['thresholds_normalized']; ch = cfg['target_channel']
    point_rows, dist_rows, context_rows = [], [], []
    for w in m['windows']:
        for frac in cfg['fractions']:
            predictions = {}
            for pattern in cfg['patterns']:
                name = f'forecasts/{w["id"]}_{frac:.1f}_{pattern}.npz'; assert digest(OUT / name) == hashes['files'][name]
                with np.load(OUT / name, allow_pickle=False) as f:
                    x, anchor, y, ti = (f[k] for k in ('experts', 'anchor', 'target', 'time'))
                p = {'interpolation': constrain(anchor, centers, scales, cfg),
                     **{k: constrain(v, centers, scales, cfg) for k, v in zip(v7.v5.KINDS, x)},
                     'equal_four': constrain(x.mean(axis=0), centers, scales, cfg)}
                predictions[pattern] = (p, y, ti)
            for pattern, (p, y, ti) in predictions.items():
                full, full_y, full_t = predictions['all_hidden']
                assert np.array_equal(ti, full_t) and np.allclose(y, full_y)
                assert np.allclose(p['interpolation'], full['interpolation'])
                for method, pred in p.items():
                    point_rows.append({'station': w['station'], 'window': w['id'], 'fraction': frac, 'pattern': pattern,
                        'method': method, 'nmae': float(np.abs(pred-y).mean()), 'mae': float(np.abs(pred-y).mean()*scales[ch])})
                    if pattern != 'all_hidden':
                        context_rows.append({'station': w['station'], 'window': w['id'], 'fraction': frac, 'pattern': pattern,
                            'method': method, 'nmae': float(np.abs(pred-y).mean()), 'all_hidden_nmae': float(np.abs(full[method]-y).mean())})
                for method in METHODS:
                    residuals = np.stack([old[(s, frac, pattern)]['target'] - old[(s, frac, pattern)][method] for s in donors])
                    distributions = {f'{method}_point': p[method][None],
                        f'{method}_raw_paths': constrain(p[method] + residuals, centers, scales, cfg),
                        f'{method}_calibrated_paths': constrain(p[method] + cal['selected_spread'][method]*residuals, centers, scales, cfg)}
                    for name, samples in distributions.items():
                        dist_rows.append({'station': w['station'], 'window': w['id'], 'fraction': frac, 'pattern': pattern,
                            'method': name, 'members': len(samples), **v7.distribution_metrics(samples, y, [.5, .8], lo, hi)})
    aggregate = []
    for pattern in cfg['patterns']:
        for method in sorted({r['method'] for r in dist_rows}):
            rr = [r for r in dist_rows if r['pattern'] == pattern and r['method'] == method]
            aggregate.append({'pattern': pattern, 'method': method, 'crps': float(np.mean([r['crps'] for r in rr])),
                'wis': float(np.mean([r['wis'] for r in rr])), 'median_nmae': float(np.mean([r['median_nmae'] for r in rr])),
                'coverage_80': float(np.mean([r['coverage']['0.8'] for r in rr])),
                'event_crps': {k: float(np.mean([r['event_crps'][k] for r in rr])) for k in rr[0]['event_crps']}})
    save(OUT / 'scores.json', {'point_rows': point_rows, 'context_rows': context_rows, 'distribution_rows': dist_rows,
        'distribution_aggregate': aggregate, 'calibration_sha256': digest(OUT / 'calibration.json'), 'independent_final': False})
    print('Scored', len(point_rows), 'point and', len(dist_rows), 'distribution rows', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['calibrate', 'infer', 'evaluate'])
    args = parser.parse_args(); {'calibrate': calibrate, 'infer': infer, 'evaluate': evaluate}[args.stage](read(CFG))
