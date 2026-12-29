"""Nested station validation of an oxygen interpolation/four-model selector."""
import argparse
from pathlib import Path

import numpy as np

import oxygen_transfer_distribution_v8 as v8
import partial_context_distribution_v7 as v7

ROOT = v8.ROOT
CFG = ROOT / 'configs/modeling/oxygen_context_selector_v9.json'
OUT = ROOT / 'data/interim/modeling/reports/oxygen_context_selector_v9'
read, save, digest = v8.read, v8.save, v8.digest


def bindings():
    return {'config': digest(CFG), 'script': digest(Path(__file__)),
        'v7_manifest': digest(v7.OUT / 'manifest.json'), 'v7_forecasts': digest(v7.OUT / 'forecast_hashes.json'),
        'v8_manifest': digest(v8.OUT / 'manifest.json'), 'v8_forecasts': digest(v8.OUT / 'forecast_hashes.json'),
        'v8_calibration': digest(v8.OUT / 'calibration.json'),
        'bundle': digest(v7.v5.v4.v3.BUNDLE / 'bundle_manifest.json')}


def context_features(z, time, hidden_channels, experts, anchor, fraction, steps):
    """Only observed context enters features; all target-gap values are masked first."""
    left, right = int(time.min()), int(time.max()) + 1
    visible = np.ones_like(z, dtype=bool); visible[left:right, hidden_channels] = False
    observed = np.where(visible, z, np.nan)
    pre, post = observed[max(0, left-steps):left], observed[right:min(len(z), right+steps)]
    if not len(pre) or not len(post):
        raise ValueError('Two-sided context required')
    ch = 2; a, b = pre[:, ch], post[:, ch]
    features = {'fraction': fraction, 'gap_days': len(time)/96, 'pre_do_mean': a.mean(), 'post_do_mean': b.mean(),
        'pre_do_std': a.std(), 'post_do_std': b.std(), 'do_boundary_change': b.mean()-a.mean(),
        'pre_do_trend': a[-1]-a[0], 'post_do_trend': b[-1]-b[0], 'do_edge_jump': b[0]-a[-1]}
    equal = experts.mean(axis=0); delta = experts - anchor[None, :]
    for j, kind in enumerate(v7.v5.KINDS):
        features[f'{kind}_mean_delta'] = delta[j].mean()
        features[f'{kind}_abs_delta'] = np.abs(delta[j]).mean()
    features.update({'four_abs_delta': np.abs(equal-anchor).mean(), 'four_signed_delta': (equal-anchor).mean(),
                     'expert_spread': np.std(experts, axis=0).mean()})
    both = np.concatenate([pre, post], axis=0)
    for c in (0, 1, 3, 4):
        inside = observed[time, c]; avail = np.isfinite(inside).all()
        x, y = both[:, c], both[:, ch]
        corr = np.corrcoef(x, y)[0, 1] if min(x.std(), y.std()) > 1e-8 else 0.
        features.update({f'{c}_visible': float(avail), f'{c}_pre_mean': pre[:, c].mean(),
            f'{c}_post_mean': post[:, c].mean(), f'{c}_context_std': x.std(), f'{c}_do_corr': corr,
            f'{c}_gap_mean': inside.mean() if avail else 0., f'{c}_gap_std': inside.std() if avail else 0.})
    names = list(features); values = np.array(list(features.values()), dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite observable feature')
    return names, np.clip(values, -8, 8)


def load(cfg):
    v7m = v7.verify(); old, centers, scales = v7.load(v7.read(v7.CFG), v7m)
    cal = v8.frozen(); new_m = read(v8.OUT / 'manifest.json'); new_hash = read(v8.OUT / 'forecast_hashes.json')
    assert new_hash['calibration_sha256'] == digest(v8.OUT / 'calibration.json')
    assert new_hash['calibration_sha256'] == digest(v8.OUT / 'calibration.json')
    ch = cfg['target_channel']; groups, names = [], None
    windows = [(w, v7.SOURCE / 'windows' / f'{w["id"]}.npz', 'v7') for w in v7m['windows']]
    windows += [(w, v8.OUT / 'windows' / f'{w["id"]}.npz', 'v8') for w in new_m['windows']]
    for w, path, origin in windows:
        assert digest(path) == w['sha256']
        with np.load(path, allow_pickle=False) as f:
            z = (f['values'] - centers) / scales
        assert len(z) == 30*96
        for frac in cfg['fractions']:
            for pattern in cfg['patterns']:
                if origin == 'v7':
                    r = old[(w['station'], ch, frac, pattern)]
                else:
                    name = f'forecasts/{w["id"]}_{frac:.1f}_{pattern}.npz'
                    assert digest(v8.OUT / name) == new_hash['files'][name]
                    with np.load(v8.OUT / name, allow_pickle=False) as f:
                        r = {k: f[k] for k in f.files}
                t, x, a, y = (r[k] for k in ('time', 'experts', 'anchor', 'target'))
                assert np.allclose(y, z[t, ch]) and len(t) == round(len(z)*frac)
                hidden = read(v8.CFG)['patterns'][pattern]
                feature_names, f = context_features(z, t, hidden, x, a, frac, cfg['context_steps'])
                if names is None: names = feature_names
                assert names == feature_names
                floor = -centers[ch]/scales[ch]; anchor = np.maximum(a, floor); hybrid = np.maximum(x.mean(axis=0), floor)
                errors = [float(np.abs(anchor-y).mean()), float(np.abs(hybrid-y).mean())]
                groups.append({'station': w['station'], 'window': w['id'], 'fraction': frac, 'pattern': pattern,
                    'origin': origin, 'features': f, 'anchor': anchor, 'hybrid': hybrid, 'target': y,
                    'anchor_nmae': errors[0], 'hybrid_nmae': errors[1], 'gain': errors[0]-errors[1]})
    assert len({g['station'] for g in groups}) >= 5
    return groups, names, centers, scales


def prepare(cfg):
    groups, names, _, _ = load(cfg)
    save(OUT / 'manifest.json', {'bindings': bindings(), 'feature_order': names,
        'stations': sorted({g['station'] for g in groups}),
        'windows': sorted({g['window'] for g in groups}), 'groups': len(groups), 'independent_final': False})


def verify():
    m = read(OUT / 'manifest.json'); assert m['bindings'] == bindings(); return m


def fit(groups, penalty):
    stations = sorted({g['station'] for g in groups}); counts = {s: sum(g['station'] == s for g in groups) for s in stations}
    weights = np.array([1/counts[g['station']] for g in groups]); weights /= weights.sum()
    x = np.stack([g['features'] for g in groups]); y = np.array([g['gain'] for g in groups])
    mean = np.sum(weights[:, None]*x, axis=0); std = np.maximum(np.sqrt(np.sum(weights[:, None]*(x-mean)**2, axis=0)), .1)
    z = (x-mean)/std; intercept = float(weights@y)
    coef = np.linalg.solve(z.T@(weights[:, None]*z)+penalty*np.eye(z.shape[1]), z.T@(weights*(y-intercept)))
    return {'mean': mean.tolist(), 'std': std.tolist(), 'coef': coef.tolist(), 'intercept': intercept}


def decide(model, group, margin, ood):
    z = (group['features']-np.array(model['mean']))/np.array(model['std'])
    gain = float(model['intercept'] + z@np.array(model['coef'])); distance = float(np.max(np.abs(z)))
    return int(gain > margin and (ood is None or distance <= ood)), gain, distance


def score_station(groups, rule, model=None):
    vals = []
    for g in groups:
        if rule['kind'] == 'constant':
            alpha = rule['alpha']
        else:
            alpha = decide(model, g, rule['margin'], rule['ood'])[0]
        pred = g['anchor'] + alpha*(g['hybrid']-g['anchor'])
        vals.append(float(np.abs(pred-g['target']).mean()))
    return float(np.mean(vals))


def run(cfg):
    m = verify(); groups, _, _, _ = load(cfg); stations = m['stations']; folds = []
    rules = [{'kind': 'constant', 'alpha': a} for a in cfg['constant_blends']]
    rules += [{'kind': 'ridge', 'penalty': p, 'margin': t, 'ood': o} for p in cfg['ridge_penalties']
              for t in cfg['gain_margins'] for o in cfg['ood_limits']]
    cache = {}
    def trained(train, penalty):
        key = (tuple(sorted(train)), penalty)
        if key not in cache:
            cache[key] = fit([g for g in groups if g['station'] in train], penalty)
        return cache[key]
    for outer in stations:
        train = [s for s in stations if s != outer]; choices = []
        for rule in rules:
            values = {}
            for val in train:
                inner = [s for s in train if s != val]
                model = trained(inner, rule['penalty']) if rule['kind'] == 'ridge' else None
                values[val] = score_station([g for g in groups if g['station'] == val], rule, model)
            choices.append({'rule': rule, 'station_scores': values, 'mean_nmae': float(np.mean(list(values.values())))})
        def order(q):
            r = q['rule']
            return (q['mean_nmae'], 0 if r['kind']=='constant' else 1, r.get('alpha', 1), -r.get('penalty', 0), -r.get('margin', 0), r.get('ood') is None)
        selected = min(choices, key=order); rule = selected['rule']
        model = trained(train, rule['penalty']) if rule['kind'] == 'ridge' else None
        folds.append({'outer': outer, 'training_stations': train, 'selected': selected, 'model': model, 'inner_choices': choices})
        print('Frozen outer', outer, rule, flush=True)
    save(OUT / 'folds.json', {'manifest_sha256': digest(OUT / 'manifest.json'), 'folds': folds, 'independent_final': False})
    evaluate(cfg, groups, folds)


def evaluate(cfg, groups, folds):
    from verify_hybrid_development_v3 import longest_run
    _, centers, scales = v7.environment(); ch = cfg['target_channel']; floor = -centers[ch]/scales[ch]
    rows = []
    for fold in folds:
        thresholds = np.quantile(np.concatenate([g['target'] for g in groups if g['station'] != fold['outer']
            and g['fraction'] == .6 and g['pattern'] == 'all_hidden']), [.1, .9])
        for g in (x for x in groups if x['station'] == fold['outer']):
            rule = fold['selected']['rule']; gain = distance = None
            if rule['kind'] == 'constant': alpha = rule['alpha']
            else: alpha, gain, distance = decide(fold['model'], g, rule['margin'], rule['ood'])
            for method, a in {'interpolation': 0., 'equal_four': 1., 'v9': alpha,
                              'oracle_binary': float(g['gain'] > 0)}.items():
                p = g['anchor'] + a*(g['hybrid']-g['anchor']); y = g['target']
                rows.append({'station': g['station'], 'window': g['window'], 'fraction': g['fraction'],
                    'pattern': g['pattern'], 'method': method, 'alpha': a, 'predicted_gain': gain,
                    'ood_distance': distance, 'nmae': float(np.abs(p-y).mean()), 'peak_error': float(abs(p.max()-y.max())),
                    'dip_error': float(abs(p.min()-y.min())), 'peak_time_error_hours': abs(int(p.argmax())-int(y.argmax()))/4,
                    'dip_time_error_hours': abs(int(p.argmin())-int(y.argmin()))/4,
                    'high_longest_error_hours': abs(longest_run(p>thresholds[1])-longest_run(y>thresholds[1]))/4,
                    'low_longest_error_hours': abs(longest_run(p<thresholds[0])-longest_run(y<thresholds[0]))/4,
                    'negative_count': int(np.sum(p < floor - 1e-8)),
                    'variance_ratio': float(np.var(p)/np.var(y)) if np.var(y)>1e-12 else None})
    summary = []
    for pattern in cfg['patterns']:
        for frac in cfg['fractions'] + ['all']:
            for method in ('interpolation', 'equal_four', 'v9', 'oracle_binary'):
                rr = [r for r in rows if r['pattern']==pattern and r['method']==method and (frac=='all' or r['fraction']==frac)]
                station_scores = {s: float(np.mean([r['nmae'] for r in rr if r['station']==s])) for s in sorted({r['station'] for r in rr})}
                summary.append({'pattern': pattern, 'fraction': frac, 'method': method,
                    'mean_nmae': float(np.mean(list(station_scores.values()))), 'station_scores': station_scores})
    save(OUT / 'scores.json', {'rows': rows, 'summary': summary, 'independent_final': False,
        'oracle': 'Uses target errors and is an unattainable binary upper bound',
        'scope': 'Previously exposed V7/V8 stations; station-nested selection is exploratory'})
    print('Scored', len(rows), 'outer method rows', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['prepare', 'run'])
    args = parser.parse_args(); cfg = read(CFG); {'prepare': prepare, 'run': run}[args.stage](cfg)
