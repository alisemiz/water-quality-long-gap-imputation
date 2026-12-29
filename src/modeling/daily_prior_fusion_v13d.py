"""Post-score exploratory fusion using a visible daily-median prior."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse
from pathlib import Path

import numpy as np

import crossfit_fusion_v13b as cf

ev = cf.ev
OUT = ev.ROOT / 'data/interim/modeling/reports/daily_prior_fusion_v13d'


def bindings():
    return {'script': ev.sha(Path(__file__)), 'optimizer': ev.sha(Path(cf.__file__)),
            'forecast_hashes': ev.sha(ev.OUT / 'forecast_hashes.json'),
            'diagnostics': ev.sha(ev.ROOT / 'data/interim/modeling/reports/four_goal_diagnostics_v13c/scores.json')}


def prepare():
    ev.save(OUT / 'plan.json', {'bindings': bindings(), 'prior': cf.PRIOR.tolist(),
        'lower_bounds': cf.LOWER.tolist(), 'delta': cf.DELTA, 'penalty': cf.PENALTY,
        'iterations': cf.ITERATIONS,
        'scope': 'Post-score exploratory. Substitute visible daily median for interpolation as the '
                 'fifth component. Same two fixed objectives and station holdouts as V13b. '
                 'Report interpolation and daily median separately. No independent final.'})
    print('Daily-prior plan frozen')


def run():
    assert ev.read(OUT / 'plan.json')['bindings'] == bindings()
    hashes = ev.read(ev.OUT / 'forecast_hashes.json')['files']
    cfg = ev.read(ev.forecast.CFG)
    _, centers, scales = ev.forecast.v7.environment()
    floor = -centers / scales
    groups = []
    for w in ev.read(ev.OUT / 'plan.json')['windows']:
        path = ev.ROOT / cfg['cohort'] / 'windows' / (w['id'] + '.npz')
        assert ev.sha(path) == w['sha256']
        with np.load(path, allow_pickle=False) as f:
            z = (f['values'] - centers) / scales
        for frac in cfg['fractions']:
            for scenario in [f'single_{c}' for c in range(5)] + ['all_hidden']:
                name = f'forecasts/{w["id"]}_{frac:.1f}_{scenario}.npz'
                assert ev.sha(ev.OUT / name) == hashes[name]
                with np.load(ev.OUT / name, allow_pickle=False) as f:
                    x, anchor, truth, ti, channels = (f[k] for k in
                        ('experts', 'anchor', 'target', 'time', 'channels'))
                for j, ch in enumerate(channels):
                    outside = np.ones(len(z), bool); outside[ti] = False
                    lo, hi = np.quantile(z[outside & np.isfinite(z[:, ch]), ch], [.1, .9])
                    daily = ev.daily(z, ch, ti)
                    daily = np.where(np.isfinite(daily), daily, anchor[:, j])
                    valid = np.isfinite(truth[:, j]) & np.isfinite(daily) & np.all(np.isfinite(x[:, :, j]), axis=0)
                    y = truth[valid, j]
                    groups.append({'station': w['station'], 'window': w['id'], 'fraction': frac,
                        'scenario': 'single' if scenario.startswith('single') else 'all_hidden',
                        'channel': int(ch), 'x': np.column_stack([daily[valid], x[:, valid, j].T]),
                        'anchor': anchor[valid, j], 'y': y, 'lo': lo, 'hi': hi, 'tail': (y < lo) | (y > hi)})
    stations = sorted({g['station'] for g in groups}); folds, rows = [], []
    for held in stations:
        for ch in range(5):
            for scenario in ('single', 'all_hidden'):
                selected = [g for g in groups if g['channel'] == ch and g['scenario'] == scenario]
                train = [g for g in selected if g['station'] != held]
                fitted = {'daily_point_huber': cf.fit(train, False), 'daily_tail_huber': cf.fit(train, True)}
                folds.append({'heldout': held, 'training_stations': sorted({g['station'] for g in train}),
                    'channel': ev.CODES[ch], 'scenario': scenario,
                    'weights': {k: v[0].tolist() for k, v in fitted.items()},
                    'optimization': {k: v[1] for k, v in fitted.items()}})
                for g in (g for g in selected if g['station'] == held):
                    predictions = {'interpolation': g['anchor'], 'daily_median': g['x'][:, 0],
                        'equal_four': g['x'][:, 1:].mean(axis=1),
                        **{k: g['x'] @ v[0] for k, v in fitted.items()}}
                    for method, p in predictions.items():
                        met = ev.metric(ev.project(p, ch, floor), g['y'], g['lo'], g['hi'], scales[ch])
                        rows.append({'station': held, 'window': g['window'], 'fraction': g['fraction'],
                            'channel': ev.CODES[ch], 'scenario': scenario, 'method': method, **met})
    fields = ('nmae', 'mae_raw', 'peak_error', 'dip_error', 'peak_time_hours', 'dip_time_hours',
              'high_duration_hours', 'low_duration_hours', 'variance_error', 'variance_ratio')
    ev.save(OUT / 'scores.json', {'plan_sha256': ev.sha(OUT / 'plan.json'), 'folds': folds, 'rows': rows,
        'summary': ev.summarize(rows, ('scenario', 'channel', 'method'), fields),
        'scope': 'Post-score exploratory station cross-fit; no independent final.'})
    print('Daily-prior rows', len(rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare', 'run'])
    {'prepare': prepare, 'run': run}[p.parse_args().stage]()
