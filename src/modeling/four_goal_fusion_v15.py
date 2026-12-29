"""Station-balanced convex fusion with frozen expert ablations."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse
import itertools
from pathlib import Path

import numpy as np

import evaluate_four_goals_v13 as ev

ROOT = ev.ROOT
OUT = ROOT / 'data/interim/modeling/reports/four_goal_fusion_v15'
CFG = ROOT / 'configs/modeling/four_goal_fusion_v15.json'
EXPERTS = tuple(ev.KINDS)
COMPONENTS = ('interpolation', 'daily_median', *EXPERTS)
SUBSETS = {'full': tuple(range(4))}
SUBSETS.update({f'without_{k}': tuple(i for i in range(4) if i != j) for j, k in enumerate(EXPERTS)})
SUBSETS.update({f'only_{k}': (j,) for j, k in enumerate(EXPERTS)})


def bindings():
    return {'script': ev.sha(Path(__file__)), 'config': ev.sha(CFG),
            'source_scores': ev.sha(ev.OUT / 'scores.json'),
            'source_forecasts': ev.sha(ev.OUT / 'forecast_hashes.json'),
            'bundle': ev.sha(ev.forecast.v7.v5.v4.v3.BUNDLE / 'bundle_manifest.json')}


def prepare():
    ev.save(OUT / 'plan.json', {'bindings': bindings(), 'subsets': SUBSETS,
        'components': COMPONENTS, 'selection': 'Full fusion is the primary candidate. All ablations are reported.'})
    print('V15 plan frozen', flush=True)


def quadratic(g, b, lower):
    """Exact constrained quadratic on a simplex using active-set enumeration."""
    d = len(b); rhs = b - g @ lower; mass = 1 - lower.sum()
    best, value = None, np.inf
    for size in range(1, d+1):
        for active in itertools.combinations(range(d), size):
            ix = np.array(active)
            mat = np.empty((size+1, size+1))
            mat[:size, :size] = g[np.ix_(ix, ix)]
            mat[:size, size] = 1.; mat[size, :size] = 1.; mat[size, size] = 0.
            u = np.linalg.solve(mat, np.r_[rhs[ix], mass])[:size]
            if np.min(u) < -1e-9: continue
            w = lower.copy(); w[ix] += np.maximum(u, 0.)
            score = .5*w @ g @ w - b @ w
            if score < value: best, value = w, score
    if best is None: raise ValueError('No feasible fusion')
    return best


def fit(groups, subset, tail=False):
    cfg = ev.read(CFG); cols = [0, 1, *[i+2 for i in subset]]
    x = np.concatenate([g['x'][g['valid']][:, cols] for g in groups])
    y = np.concatenate([g['y'][g['valid']] for g in groups])
    counts = {s: sum(g['station'] == s for g in groups) for s in {g['station'] for g in groups}}
    mass = []
    for g in groups:
        emphasis = 1. + (g['tail'][g['valid']].astype(float) if tail else np.zeros(int(g['valid'].sum())))
        mass.append(emphasis / (emphasis.sum()*len(counts)*counts[g['station']]))
    mass = np.concatenate(mass)
    # Center on the daily prior to improve numerical conditioning on the simplex.
    y = y - x[:, 1]; x = x - x[:, 1:2]
    prior = np.full(len(cols), 1/len(cols))
    lower = np.array([0., 0., *([cfg['minimum_expert_weight']]*len(subset))])
    w = prior.copy(); change = float('inf')
    for iteration in range(1, cfg['maximum_irls_iterations']+1):
        robust = mass / np.maximum(cfg['huber_delta'], np.abs(x @ w - y))
        gram = x.T @ (robust[:, None]*x) + 2*cfg['ridge_penalty']*np.eye(len(cols))
        rhs = x.T @ (robust*y) + 2*cfg['ridge_penalty']*prior
        new = quadratic(gram, rhs, lower); change = float(np.max(np.abs(new-w))); w = new
        if change < cfg['weight_tolerance']: break
    full = np.zeros(6); full[cols] = w
    return full, {'iterations': iteration, 'last_change': change, 'converged': change < cfg['weight_tolerance']}


def load_groups(cohort, windows, forecast_dir, hash_file):
    _, centers, scales = ev.forecast.v7.environment()
    hashes = ev.read(hash_file)['files']
    groups = []
    for window in windows:
        path = cohort / 'windows' / (window['id'] + '.npz'); assert ev.sha(path) == window['sha256']
        with np.load(path, allow_pickle=False) as f: z = (f['values']-centers)/scales
        for frac in ev.read(CFG)['fractions']:
            for label in [f'single_{c}' for c in range(5)] + ['all_hidden']:
                name = f'forecasts/{window["id"]}_{frac:.1f}_{label}.npz'
                assert ev.sha(forecast_dir/name) == hashes[name]
                with np.load(forecast_dir/name, allow_pickle=False) as f:
                    expert, a, y, ti, channels = (f[k] for k in ('experts', 'anchor', 'target', 'time', 'channels'))
                for j, ch in enumerate(channels):
                    visible = np.ones(len(z), bool); visible[ti] = False
                    lo, hi = np.quantile(z[visible & np.isfinite(z[:, ch]), ch], [.1, .9])
                    daily = ev.daily(z, ch, ti); daily = np.where(np.isfinite(daily), daily, a[:, j])
                    valid = np.isfinite(y[:, j]) & np.isfinite(a[:, j]) & np.all(np.isfinite(expert[:, :, j]), axis=0)
                    x = np.column_stack([a[:, j], daily, expert[:, :, j].T])
                    truth = y[:, j]
                    groups.append({'station': window['station'], 'window': window['id'], 'fraction': frac,
                        'scenario': 'single' if label.startswith('single') else 'all_hidden',
                        'channel': int(ch), 'x': x, 'y': truth, 'valid': valid, 'lo': lo, 'hi': hi, 'scales': scales[ch],
                        'tail': (truth < lo) | (truth > hi)})
    return groups


def dev_groups():
    cfg = ev.read(ev.forecast.CFG)
    return load_groups(ROOT/cfg['cohort'], ev.read(ev.OUT/'plan.json')['windows'],
                       ev.OUT, ev.OUT/'forecast_hashes.json')


def evaluate(groups, weights_by_group):
    _, centers, scales = ev.forecast.v7.environment(); floor = -centers/scales
    rows = []
    for g in groups:
        ch = g['channel']
        preds = {k: g['x'][:, i] for i, k in enumerate(COMPONENTS)}
        preds['equal_four'] = g['x'][:, 2:].mean(axis=1)
        preds.update({k: g['x'] @ np.array(w) for k, w in weights_by_group[(ch, g['scenario'])].items()})
        for method, raw in preds.items():
            p = ev.project(raw, ch, floor)
            met = ev.metric(p, g['y'], g['lo'], g['hi'], scales[ch])
            rows.append({'station': g['station'], 'window': g['window'], 'fraction': g['fraction'],
                'scenario': g['scenario'], 'channel': ev.CODES[ch], 'method': method, **met})
    return rows


def summarize(rows):
    fields = ('nmae', 'mae_raw', 'peak_error', 'dip_error', 'peak_time_hours', 'dip_time_hours',
              'high_duration_hours', 'low_duration_hours', 'variance_error', 'variance_ratio')
    return ev.summarize(rows, ('scenario', 'channel', 'method'), fields)


def run():
    assert ev.read(OUT/'plan.json')['bindings'] == bindings()
    groups = dev_groups(); stations = sorted({g['station'] for g in groups})
    folds, rows, frozen = [], [], {}
    for ch in range(5):
        for scenario in ('single', 'all_hidden'):
            selected = [g for g in groups if g['channel'] == ch and g['scenario'] == scenario]
            for held in [*stations, None]:
                train = [g for g in selected if g['station'] != held]
                weights, info = {}, {}
                for name, subset in SUBSETS.items():
                    w, stat = fit(train, subset); weights['fit_'+name] = w.tolist(); info[name] = stat
                folds.append({'heldout': held, 'training_stations': sorted({g['station'] for g in train}),
                    'channel': ch, 'scenario': scenario, 'weights': weights, 'optimization': info})
                if held is None:
                    frozen[f'{ch}|{scenario}'] = weights
                else:
                    test = [g for g in selected if g['station'] == held]
                    rows.extend(evaluate(test, {(ch, scenario): weights}))
            print('V15 fit', ch, scenario, flush=True)
    ev.save(OUT/'frozen_weights.json', {'plan_sha256': ev.sha(OUT/'plan.json'), 'weights': frozen,
        'training_stations': stations, 'scope': 'All V13 development stations only.'})
    ev.save(OUT/'scores.json', {'plan_sha256': ev.sha(OUT/'plan.json'), 'folds': folds, 'rows': rows,
        'summary': summarize(rows), 'scope': 'Exploratory station holdouts on exposed development data.'})
    print('V15 complete', len(rows), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare', 'run'])
    {'prepare': prepare, 'run': run}[p.parse_args().stage]()
