"""Exploratory, station-cross-fitted convex fusion of four frozen experts and interpolation."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse
import itertools
from pathlib import Path

import numpy as np

import evaluate_four_goals_v13 as ev

OUT = ev.ROOT / 'data/interim/modeling/reports/four_goal_stacking_v13b'
PRIOR = np.full(5, .2)
LOWER = np.array([0., .01, .01, .01, .01])
DELTA, PENALTY, ITERATIONS = .03, .01, 30


def bindings():
    return {'script': ev.sha(Path(__file__)), 'source_plan': ev.sha(ev.OUT / 'plan.json'),
            'forecast_manifest': ev.sha(ev.OUT / 'forecast_manifest.json'),
            'analysis_plan': ev.sha(ev.OUT / 'analysis_plan.json')}


def prepare():
    ev.save(OUT / 'plan.json', {'bindings': bindings(), 'prior': PRIOR.tolist(),
        'lower_bounds': LOWER.tolist(), 'huber_delta': DELTA, 'penalty': PENALTY,
        'max_irls_iterations': ITERATIONS, 'tail_multiplier': 2,
        'scope': 'Exploratory leave-one-station-out. Separate channel and outage pattern fits. '
                 'Two fixed objectives, point Huber and tail-weighted Huber. No model selection.'})
    print('Cross-fit plan frozen')


def simplex_quadratic(g, b):
    """Exact five-variable constrained quadratic solve by active-set enumeration."""
    best, best_value = None, np.inf
    mass = 1 - LOWER.sum()
    rhs = b - g @ LOWER
    for size in range(1, 6):
        for active in itertools.combinations(range(5), size):
            ix = np.array(active)
            mat = np.zeros((size + 1, size + 1))
            mat[:size, :size] = g[np.ix_(ix, ix)]
            mat[:size, size] = 1; mat[size, :size] = 1
            sol = np.linalg.solve(mat, np.r_[rhs[ix], mass])[:size]
            if np.min(sol) < -1e-9:
                continue
            u = np.zeros(5); u[ix] = np.maximum(sol, 0)
            w = LOWER + u
            value = .5 * w @ g @ w - b @ w
            if value < best_value:
                best, best_value = w, value
    if best is None:
        raise ValueError('No feasible simplex solution')
    return best


def fit(groups, tail):
    # Each station contributes equal mass, then each window/fraction within station.
    counts = {s: sum(g['station'] == s for g in groups) for s in {g['station'] for g in groups}}
    x = np.concatenate([g['x'] for g in groups])
    y = np.concatenate([g['y'] for g in groups])
    masses = []
    for g in groups:
        emphasis = 1 + (g['tail'].astype(float) if tail else np.zeros(len(g['y'])))
        masses.append(emphasis / (emphasis.sum() * len(counts) * counts[g['station']]))
    mass = np.concatenate(masses)
    w = PRIOR.copy()
    for iteration in range(1, ITERATIONS + 1):
        residual = x @ w - y
        robust = mass / np.maximum(DELTA, np.abs(residual))
        gram = x.T @ (robust[:, None] * x) + 2 * PENALTY * np.eye(5)
        rhs = x.T @ (robust * y) + 2 * PENALTY * PRIOR
        new = simplex_quadratic(gram, rhs)
        change = float(np.max(np.abs(new - w)))
        if change < 1e-7:
            w = new
            break
        w = new
    assert np.isclose(w.sum(), 1) and np.all(w >= LOWER - 1e-9)
    return w, {'iterations': iteration, 'last_weight_change': change, 'converged': change < 1e-7}


def run():
    assert ev.read(OUT / 'plan.json')['bindings'] == bindings()
    hashes = ev.read(ev.OUT / 'forecast_hashes.json')['files']
    cfg = ev.read(ev.forecast.CFG)
    _, centers, scales = ev.forecast.v7.environment()
    floor = -centers / scales
    groups = []
    for window in ev.read(ev.OUT / 'plan.json')['windows']:
        path = ev.ROOT / cfg['cohort'] / 'windows' / (window['id'] + '.npz')
        assert ev.sha(path) == window['sha256']
        with np.load(path, allow_pickle=False) as f:
            z = (f['values'] - centers) / scales
        for frac in cfg['fractions']:
            for scenario in [f'single_{c}' for c in range(5)] + ['all_hidden']:
                name = f'forecasts/{window["id"]}_{frac:.1f}_{scenario}.npz'
                assert ev.sha(ev.OUT / name) == hashes[name]
                with np.load(ev.OUT / name, allow_pickle=False) as f:
                    experts, anchor, truth, ti, channels = (f[k] for k in
                        ('experts', 'anchor', 'target', 'time', 'channels'))
                for j, ch in enumerate(channels):
                    outside = np.ones(len(z), bool); outside[ti] = False
                    lo, hi = np.quantile(z[outside & np.isfinite(z[:, ch]), ch], [.1, .9])
                    valid = np.isfinite(truth[:, j]) & np.isfinite(anchor[:, j]) & np.all(np.isfinite(experts[:, :, j]), axis=0)
                    a, y = anchor[valid, j], truth[valid, j]
                    x = np.column_stack([a, experts[:, valid, j].T])
                    groups.append({'station': window['station'], 'window': window['id'], 'fraction': frac,
                        'scenario': 'single' if scenario.startswith('single') else 'all_hidden',
                        'channel': int(ch), 'x': x, 'y': y, 'lo': lo, 'hi': hi,
                        'tail': (y < lo) | (y > hi)})
    stations = sorted({g['station'] for g in groups})
    folds, rows = [], []
    for held in stations:
        for ch in range(5):
            for scenario in ('single', 'all_hidden'):
                selected = [g for g in groups if g['channel'] == ch and g['scenario'] == scenario]
                train = [g for g in selected if g['station'] != held]
                fitted = {'point_huber': fit(train, False), 'tail_huber': fit(train, True)}
                models = {k: v[0] for k, v in fitted.items()}
                folds.append({'heldout': held, 'training_stations': sorted({g['station'] for g in train}),
                              'channel': ev.CODES[ch], 'scenario': scenario,
                              'weights': {k: v.tolist() for k, v in models.items()},
                              'optimization': {k: v[1] for k, v in fitted.items()}})
                for g in (g for g in selected if g['station'] == held):
                    predictions = {'interpolation': g['x'][:, 0], 'equal_four': g['x'][:, 1:].mean(axis=1),
                                   **{k: g['x'] @ w for k, w in models.items()}}
                    for method, p in predictions.items():
                        met = ev.metric(ev.project(p, ch, floor), g['y'], g['lo'], g['hi'], scales[ch])
                        rows.append({'station': held, 'window': g['window'], 'fraction': g['fraction'],
                                     'channel': ev.CODES[ch], 'scenario': scenario, 'method': method, **met})
    fields = ('nmae', 'mae_raw', 'peak_error', 'dip_error', 'peak_time_hours', 'dip_time_hours',
              'high_duration_hours', 'low_duration_hours', 'variance_error', 'variance_ratio')
    summary = ev.summarize(rows, ('scenario', 'channel', 'method'), fields)
    ev.save(OUT / 'scores.json', {'plan_sha256': ev.sha(OUT / 'plan.json'),
            'forecast_hashes_sha256': ev.sha(ev.OUT / 'forecast_hashes.json'),
            'folds': folds, 'rows': rows, 'summary': summary,
            'scope': 'Exploratory station cross-fit on exposed V10d stations; no independent final.'})
    print('Cross-fit score rows', len(rows), 'folds', len(folds))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare', 'run'])
    {'prepare': prepare, 'run': run}[p.parse_args().stage]()
