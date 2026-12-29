"""Nested station validation of a context-adaptive four-expert gate."""
import argparse
import hashlib
import itertools
from pathlib import Path

import numpy as np
import torch
from torch import nn

import physical_event_hybrid_v5 as v5

ROOT = v5.ROOT
CFG = ROOT / 'configs/modeling/context_adaptive_hybrid_v6.json'
OUT = ROOT / 'data/interim/modeling/reports/context_adaptive_hybrid_v6'
SOURCE = v5.OUT
read, save, digest = v5.read, v5.save, v5.digest
CODES, KINDS = v5.CODES, v5.KINDS
FEATURES = (['position', 'edge_proximity', 'fraction'] + [f'expert_delta_{k}' for k in KINDS] +
            [f'abs_expert_delta_{k}' for k in KINDS] + ['expert_spread'] +
            [f'pre_mean_{c}' for c in CODES] + [f'post_mean_{c}' for c in CODES] +
            [f'context_std_{c}' for c in CODES] + ['anchor'])


def inputs():
    names = ['manifest.json', 'development_hashes.json', 'check_hashes.json', 'replay_verification.json', 'scores.json']
    return {n: digest(SOURCE / n) for n in names}


def prepare(cfg):
    m = read(SOURCE / 'manifest.json'); files = {**read(SOURCE / 'development_hashes.json'), **read(SOURCE / 'check_hashes.json')}
    bundle = read(v5.v4.v3.BUNDLE / 'bundle_manifest.json')
    for name, h in bundle['file_sha256'].items():
        assert digest(v5.v4.v3.BUNDLE / name) == h
    for name, h in files.items():
        assert digest(SOURCE / name) == h
    for w in m['windows']:
        assert digest(SOURCE / 'windows' / f'{w["id"]}.npz') == w['sha256']
    stations = sorted({w['station'] for w in m['windows']})
    assert len(stations) >= 4
    save(OUT / 'manifest.json', {'config_sha256': digest(CFG), 'script_sha256': digest(Path(__file__)),
        'source_inputs': inputs(), 'bundle_sha256': digest(v5.v4.v3.BUNDLE / 'bundle_manifest.json'),
        'stations': stations, 'feature_order': FEATURES, 'source_windows': m['windows'],
        'independent_final': False})


def verify():
    m = read(OUT / 'manifest.json')
    assert m['config_sha256'] == digest(CFG) and m['script_sha256'] == digest(Path(__file__))
    assert m['source_inputs'] == inputs()
    assert m['bundle_sha256'] == digest(v5.v4.v3.BUNDLE / 'bundle_manifest.json')
    return m


def features(z, expert, anchor, time, fraction, context_steps):
    """Full-channel gap only. Context is read exclusively outside its boundaries."""
    left, right = int(time.min()), int(time.max()) + 1
    pre = z[max(0, left-context_steps):left]; post = z[right:min(len(z), right+context_steps)]
    if not len(pre) or not len(post):
        raise ValueError('Two-sided context required')
    pos = 2 * (time - left) / max(1, right - left - 1) - 1
    delta = np.clip(expert.T - anchor[:, None], -4, 4)
    spread = np.clip(np.std(expert, axis=0), 0, 4)
    context_std = np.clip(np.std(np.concatenate([pre, post]), axis=0), 0, 4)
    context = np.r_[np.clip(pre.mean(axis=0), -4, 4), np.clip(post.mean(axis=0), -4, 4), context_std]
    f = np.column_stack([pos, np.abs(pos), np.full(len(time), fraction), delta, np.abs(delta), spread,
                         np.broadcast_to(context, (len(time), len(context))), np.clip(anchor, -4, 4)])
    assert f.shape[1] == len(FEATURES)
    return f.astype('float32')


def load_groups(cfg, manifest):
    config = read(v5.v4.v3.BUNDLE / 'config/model_bundle.json')
    centers = np.array([config['scaler_parameters'][c]['center'] for c in CODES])
    scales = np.array([config['scaler_parameters'][c]['scale'] for c in CODES])
    hashes = {**read(SOURCE / 'development_hashes.json'), **read(SOURCE / 'check_hashes.json')}
    groups = []
    for w in manifest['source_windows']:
        path = SOURCE / 'windows' / f'{w["id"]}.npz'; assert digest(path) == w['sha256']
        with np.load(path, allow_pickle=False) as f:
            z = (f['values'] - centers) / scales
        for frac in cfg['mask_fractions']:
            name = f'forecasts/{w["id"]}_{frac:.1f}.npz'; path = SOURCE / name
            assert digest(path) == hashes[name]
            with np.load(path, allow_pickle=False) as f:
                x, a, y, c, t = (f[k] for k in ('experts', 'anchor', 'target', 'channel', 'time'))
            assert np.allclose(y, z[t, c])
            n = round(len(z) * frac); left = (len(z) - n) // 2
            assert np.array_equal(t, np.repeat(np.arange(left, left+n), 5))
            assert np.array_equal(c, np.tile(np.arange(5), n))
            feat = features(z, x, a, t, frac, cfg['context_steps_each_side'])
            for ch in range(5):
                sel = c == ch
                groups.append({'station': w['station'], 'window': w['id'], 'fraction': frac, 'channel': ch,
                    'features': feat[sel], 'experts': x[:, sel].T.copy(), 'anchor': a[sel], 'target': y[sel]})
    return groups, centers, scales


class Gate(nn.Module):
    def __init__(self, adaptive):
        super().__init__(); self.adaptive = adaptive
        init = torch.zeros(5, 5); init[:, 4] = -1.5
        self.channel_bias = nn.Parameter(init)
        if adaptive:
            self.context = nn.Linear(len(FEATURES), 5, bias=False)
            nn.init.zeros_(self.context.weight)

    def forward(self, features, channel):
        logits = self.channel_bias[channel]
        if self.adaptive:
            logits = logits + self.context(features)
        return torch.softmax(logits[..., :4], dim=-1), torch.sigmoid(logits[..., 4])

    def penalty(self):
        initial = torch.zeros_like(self.channel_bias); initial[:, 4] = -1.5
        result = (self.channel_bias - initial).square().mean()
        if self.adaptive:
            result = result + self.context.weight.square().sum() / 5
        return result


def training_data(groups, stations, cfg):
    selected = [g for g in groups if g['station'] in stations]; pieces = []
    for g in selected:
        n = len(g['target']); k = min(n, cfg['sample_per_channel_block_mask'])
        seed = int.from_bytes(hashlib.sha256(f'{cfg["seed"]}|{g["window"]}|{g["fraction"]}|{g["channel"]}'.encode()).digest()[:8], 'little')
        rng = np.random.default_rng(seed)
        idx = np.array([rng.integers(lo, hi) for lo, hi in zip(np.linspace(0, n, k+1, dtype=int)[:-1],
                                                                 np.linspace(0, n, k+1, dtype=int)[1:])])
        pieces.append((g['features'][idx], g['experts'][idx], g['anchor'][idx], g['target'][idx], g['channel']))
    return (torch.tensor(np.stack([p[0] for p in pieces]), dtype=torch.float32),
            torch.tensor(np.stack([p[1] for p in pieces]), dtype=torch.float32),
            torch.tensor(np.stack([p[2] for p in pieces]), dtype=torch.float32),
            torch.tensor(np.stack([p[3] for p in pieces]), dtype=torch.float32),
            torch.tensor([p[4] for p in pieces], dtype=torch.long)[:, None])


def fit(data, candidate, cfg, centers, scales):
    model = Gate(candidate['adaptive']); opt = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    f, x, anchor, y, c = data
    lower = torch.tensor(-centers / scales, dtype=torch.float32)
    constrained = torch.tensor([i in cfg['hard_nonnegative_channels'] for i in range(5)])
    for _ in range(cfg['steps']):
        opt.zero_grad(); weights, gate = model(f, c)
        raw = anchor + gate * ((weights * x).sum(dim=-1) - anchor)
        pred = torch.where(constrained[c], torch.maximum(raw, lower[c]), raw)
        point = (pred - y).abs().mean()
        extrema = ((pred.amax(1) - y.amax(1)).abs() + (pred.amin(1) - y.amin(1)).abs()).mean() / 2
        spread = (pred.std(1, unbiased=False) - y.std(1, unbiased=False)).abs().mean()
        loss = point + cfg['event_extrema_weight'] * extrema + cfg['event_spread_weight'] * spread
        loss = loss + candidate['regularization'] * model.penalty()
        loss.backward(); opt.step()
    return model.eval()


def serialize(model):
    return {'adaptive': model.adaptive, 'state': {k: v.detach().numpy().tolist() for k, v in model.state_dict().items()}}


def restore(obj):
    model = Gate(obj['adaptive']); model.load_state_dict({k: torch.tensor(v) for k, v in obj['state'].items()})
    return model.eval()


def project(p, channel, centers, scales, cfg):
    if channel in cfg['hard_nonnegative_channels']:
        return np.maximum(p, -centers[channel] / scales[channel])
    return p


def prediction(model, g, strength, centers, scales, cfg, ablate_cross=False):
    f = g['features'].copy(); ch = g['channel']
    if ablate_cross:
        for other in range(5):
            if other != ch:
                f[:, [12+other, 17+other, 22+other]] = 0
    with torch.inference_mode():
        weights, gate = model(torch.from_numpy(f), torch.tensor(ch))
        weights, gate = weights.numpy(), gate.numpy()
    weights = np.broadcast_to(weights, (len(f), 4)); gate = np.broadcast_to(gate, (len(f),))
    correction = gate * ((weights * g['experts']).sum(axis=1) - g['anchor'])
    return project(g['anchor'] + strength * correction, ch, centers, scales, cfg), weights, strength * gate


def station_score(model, groups, station, strength, centers, scales, cfg):
    return float(np.mean([np.abs(prediction(model, g, strength, centers, scales, cfg)[0] - g['target']).mean()
                          for g in groups if g['station'] == station]))


def run(cfg):
    manifest = verify(); torch.set_num_threads(2); torch.manual_seed(cfg['seed'])
    groups, centers, scales = load_groups(cfg, manifest); stations = manifest['stations']
    pair_scores = {}; inner_models = {}
    for pair in itertools.combinations(stations, len(stations)-2):
        # Four stations give two-station inner training sets.
        data = training_data(groups, pair, cfg)
        for candidate in cfg['candidates']:
            model = fit(data, candidate, cfg, centers, scales)
            key = '|'.join(pair) + '|' + candidate['name']; inner_models[key] = serialize(model)
            for val in stations:
                if val not in pair:
                    pair_scores[(pair, candidate['name'], val)] = {str(a): station_score(model, groups, val, a, centers, scales, cfg)
                                                                    for a in cfg['strengths']}
            print('Inner fit', pair, candidate['name'], flush=True)
    folds = []
    for outer in stations:
        training = [s for s in stations if s != outer]; choices = []
        for candidate in cfg['candidates']:
            for a in cfg['strengths']:
                vals = []
                for val in training:
                    pair = tuple(s for s in training if s != val)
                    vals.append(pair_scores[(pair, candidate['name'], val)][str(a)])
                choices.append({'candidate': candidate['name'], 'strength': a, 'mean_inner_nmae': float(np.mean(vals)),
                                'station_scores': dict(zip(training, vals))})
        by_name = {c['name']: c for c in cfg['candidates']}
        chosen = min(choices, key=lambda q: (q['mean_inner_nmae'], q['strength'],
                     by_name[q['candidate']]['adaptive'], -by_name[q['candidate']]['regularization']))
        model = fit(training_data(groups, training, cfg), by_name[chosen['candidate']], cfg, centers, scales)
        folds.append({'outer_station': outer, 'training_stations': training, 'selection': chosen,
                      'inner_choices': choices, 'model': serialize(model)})
        print('Outer frozen', outer, chosen['candidate'], chosen['strength'], flush=True)
    save(OUT / 'folds.json', {'manifest_sha256': digest(OUT / 'manifest.json'), 'folds': folds,
                              'inner_models': inner_models, 'independent_final': False})
    evaluate(cfg, groups, centers, scales, folds)


def evaluate(cfg, groups, centers, scales, folds):
    from verify_hybrid_development_v3 import longest_run
    thresholds = v5.v4.environment()[4]
    historical = read(SOURCE / 'scores.json')['rows']
    old = {(r['window'], r['fraction'], r['channel'], r['method']): r for r in historical}
    rows, gate_rows = [], []
    for fold in folds:
        model = restore(fold['model']); strength = fold['selection']['strength']; station = fold['outer_station']
        assert station not in fold['training_stations']
        for g in (q for q in groups if q['station'] == station):
            ch = g['channel']; yy = g['target']; scale = scales[ch]; center = centers[ch]
            pred, weights, gate = prediction(model, g, strength, centers, scales, cfg)
            ablated = prediction(model, g, strength, centers, scales, cfg, ablate_cross=True)[0]
            anchor = project(g['anchor'], ch, centers, scales, cfg)
            historical_anchor = old[(g['window'], g['fraction'], CODES[ch], 'interpolation')]
            methods = {'v6': pred, 'v6_cross_context_ablated': ablated, 'projected_interpolation': anchor}
            lo, hi = (thresholds[:, ch] - center) / scale; var = float(np.var(yy))
            for name, pp in methods.items():
                rows.append({'station': station, 'window': g['window'], 'fraction': g['fraction'], 'channel': CODES[ch],
                    'method': name, 'cells': len(yy), 'nmae': float(np.abs(pp - yy).mean()),
                    'mae': float(np.abs(pp - yy).mean() * scale),
                    'peak_error': float(abs(pp.max() - yy.max()) * scale), 'dip_error': float(abs(pp.min() - yy.min()) * scale),
                    'peak_time_error_hours': abs(int(pp.argmax()) - int(yy.argmax())) / 4,
                    'dip_time_error_hours': abs(int(pp.argmin()) - int(yy.argmin())) / 4,
                    'high_duration_error_hours': abs(int(np.sum(pp > hi)) - int(np.sum(yy > hi))) / 4,
                    'low_duration_error_hours': abs(int(np.sum(pp < lo)) - int(np.sum(yy < lo))) / 4,
                    'high_longest_error_hours': abs(longest_run(pp > hi) - longest_run(yy > hi)) / 4,
                    'low_longest_error_hours': abs(longest_run(pp < lo) - longest_run(yy < lo)) / 4,
                    'variance_ratio': float(np.var(pp) / var) if var > 1e-12 else None,
                    'negative_count': int(np.sum(pp * scale + center < -1e-8)) if ch in cfg['hard_nonnegative_channels'] else 0,
                    'ph_screen_count': int(np.sum((pp * scale + center < 0) | (pp * scale + center > 14))) if ch == 3 else 0})
            gate_rows.append({'station': station, 'window': g['window'], 'fraction': g['fraction'], 'channel': CODES[ch],
                'mean_expert_weights': weights.mean(axis=0).tolist(), 'mean_effective_gate': float(gate.mean())})
            assert np.isclose(np.abs(g['anchor'] - yy).mean(), historical_anchor['nmae'], atol=1e-9)
    # Historical scores are comparators only and never enter inner selection.
    summary = []
    historical_methods = ['interpolation', 'anchor_tcn', 'anchor_v', 'anchor_bigru', 'anchor_patch_transformer',
                          'equal_four', 'v1_long_weights_transfer', 'v3', 'v4', 'v5']
    stations = sorted({g['station'] for g in groups})
    windows_by_station = {s: {g['window'] for g in groups if g['station'] == s} for s in stations}
    for station in stations:
        for frac in cfg['mask_fractions']:
            for method in historical_methods + ['v6', 'v6_cross_context_ablated', 'projected_interpolation']:
                if method in historical_methods:
                    subset = [r for r in historical if r['window'] in windows_by_station[station]
                              and r['fraction'] == frac and r['method'] == method]
                else:
                    subset = [r for r in rows if r['station'] == station and r['fraction'] == frac and r['method'] == method]
                assert len(subset) == len(windows_by_station[station]) * 5
                summary.append({'station': station, 'fraction': frac, 'method': method,
                                'mean_channel_nmae': float(np.mean([r['nmae'] for r in subset]))})
    aggregate = []
    for frac in cfg['mask_fractions']:
        for method in sorted({r['method'] for r in summary}):
            subset = [r['mean_channel_nmae'] for r in summary if r['fraction'] == frac and r['method'] == method]
            aggregate.append({'fraction': frac, 'method': method, 'equal_station_nmae': float(np.mean(subset))})
    save(OUT / 'scores.json', {'outer_station_scores': summary, 'aggregate': aggregate, 'rows': rows,
        'gate_statistics': gate_rows, 'expert_order': list(KINDS), 'independent_final': False,
        'historical_comparators': 'Prior V3/V4/V5 fits are not nested out-of-fold for every station; historical reference only',
        'thresholds': 'V3 fit-only physical p10/p90, used for reporting only',
        'context_ablation': 'Other channels pre/post mean and spread set to zero at inference; descriptive distribution shift'})
    save(OUT / 'verification.json', {'status': 'passed', 'outer_folds': len(folds),
        'outer_station_exclusion_verified': True, 'inner_station_selection_only': True,
        'historical_interpolation_replayed': True, 'channel_score_rows': len(rows),
        'folds_sha256': digest(OUT / 'folds.json'), 'scores_sha256': digest(OUT / 'scores.json'), 'independent_final': False})
    print('Scored', len(folds), 'outer stations and', len(rows), 'channel rows', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['prepare', 'run'])
    args = parser.parse_args(); cfg = read(CFG)
    {'prepare': prepare, 'run': run}[args.stage](cfg)
