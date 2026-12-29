"""Post-score diagnostics for V13, including representation-aware physical flags."""
from collections import defaultdict
from pathlib import Path

import numpy as np

import evaluate_four_goals_v13 as ev

OUT = ev.ROOT / 'data/interim/modeling/reports/four_goal_diagnostics_v13c'


def paired(values):
    a = np.array(list(values.values()), dtype=float)
    rng = np.random.default_rng(20270101)
    samples = rng.integers(0, len(a), size=(10000, len(a)))
    return {'stations': len(a), 'mean_delta': float(a.mean()), 'positive_stations': int(np.sum(a > 0)),
            'descriptive_bootstrap_95': np.quantile(a[samples].mean(axis=1), [.025, .975]).tolist(),
            'station_deltas': values}


def station_average(rows, field):
    by = defaultdict(list)
    for r in rows: by[r['station']].append(r[field])
    return {k: float(np.mean(v)) for k, v in sorted(by.items())}


def run():
    scores = ev.read(ev.OUT / 'scores.json')
    extras = ev.read(ev.OUT / 'relations_and_ablation.json')
    methods = ('interpolation', 'daily_median', 'equal_four', 'v1_long_weights',
               'anchor_tcn', 'anchor_v', 'anchor_bigru', 'anchor_patch_transformer')
    contrasts = []
    for ch, code in enumerate(ev.CODES):
        for fraction in (None, .4, .5, .6):
            subset = [r for r in scores['rows'] if r['scenario'] == f'single_{ch}' and r['channel'] == code
                      and (fraction is None or r['fraction'] == fraction)]
            averages = {m: station_average([r for r in subset if r['method'] == m], 'nmae') for m in methods}
            for method in methods:
                for baseline in ('interpolation', 'daily_median'):
                    if method == baseline: continue
                    a, b = averages[baseline], averages[method]
                    delta = {s: a[s] - b[s] for s in sorted(a.keys() & b.keys())}
                    contrasts.append({'channel': code, 'fraction': fraction, 'method': method,
                        'baseline': baseline, 'relative_gain': float(np.mean(list(delta.values())) / np.mean(list(a.values()))),
                        **paired(delta)})
    relation = {}
    for r in extras['relations']:
        if r['method'] in ('interpolation', 'equal_four', 'v1_long_weights'):
            key = tuple(r[k] for k in ('station', 'window', 'fraction', 'pair', 'lag'))
            relation.setdefault(key, {})[r['method']] = r['correlation_error']
    common = [(k, v) for k, v in relation.items() if len(v) == 3]
    relation_results = []
    for lag in (None, 0, -4, -1, 1, 4):
        selected = [(k, v) for k, v in common if lag is None or k[-1] == lag]
        for method in ('equal_four', 'v1_long_weights'):
            by = defaultdict(list); baseline = defaultdict(list); model = defaultdict(list)
            for key, v in selected:
                by[key[0]].append(v['interpolation'] - v[method])
                baseline[key[0]].append(v['interpolation']); model[key[0]].append(v[method])
            delta = {s: float(np.mean(v)) for s, v in sorted(by.items())}
            if delta:
                relation_results.append({'lag': lag, 'method': method, 'common_checks': len(selected),
                    'baseline_error': float(np.mean([np.mean(v) for v in baseline.values()])),
                    'method_error': float(np.mean([np.mean(v) for v in model.values()])), **paired(delta)})
    ablations = []
    for channel in ('00010', '00095', '00400', '63680'):
        rows = [r for r in extras['ablation'] if r['method'] == 'equal_four' and r['removed_channel'] == channel]
        ablations.append({'removed_channel': channel, **paired(station_average(rows, 'removal_delta'))})

    _, centers, scales = ev.forecast.v7.environment()
    model = ev.forecast.v7.environment()[0]
    weights = {g['parameter_code']: np.array([g['weights'][k] for k in ev.KINDS])
               for g in model['fusion_rules']['groups'] if g['window_family'] == 'long'}
    hashes = ev.read(ev.OUT / 'forecast_hashes.json')['files']
    counts = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    tolerance = 8 * np.finfo(np.float32).eps * np.maximum.reduce([np.abs(centers), scales, np.ones(5)])
    for w in ev.read(ev.OUT / 'plan.json')['windows']:
        for frac in (.4, .5, .6):
            for label in [f'single_{ch}' for ch in range(5)] + ['all_hidden']:
                name = f'forecasts/{w["id"]}_{frac:.1f}_{label}.npz'
                assert ev.sha(ev.OUT / name) == hashes[name]
                with np.load(ev.OUT / name, allow_pickle=False) as f:
                    x, a, y, channels = (f[k] for k in ('experts', 'anchor', 'target', 'channels'))
                for j, ch in enumerate(channels):
                    candidates = {'interpolation': a[:, j], 'equal_four': x[:, :, j].mean(axis=0),
                                  'v1_long_weights': weights[ev.CODES[ch]] @ x[:, :, j]}
                    for method, raw in candidates.items():
                        valid = np.isfinite(y[:, j])
                        physical = raw[valid].astype(float) * scales[ch] + centers[ch]
                        tol = tolerance[ch]
                        if ch in (1, 2, 4):
                            flags = int(np.sum(physical < -tol))
                            projected = int(np.sum(np.maximum(physical, 0) < -tol))
                        elif ch == 3:
                            flags = int(np.sum((physical < -tol) | (physical > 14 + tol)))
                            projected = flags
                        else: continue
                        counts[(label if label == 'all_hidden' else 'single', ev.CODES[ch], method)] += [len(physical), flags, projected]
    physical = [dict(zip(('scenario', 'channel', 'method'), key), n=int(v[0]),
                     raw_flags=int(v[1]), projected_flags=int(v[2])) for key, v in sorted(counts.items())]
    ev.save(OUT / 'scores.json', {'scope': 'Post-score diagnostics. Physical tolerance addresses float32 rounding only. '
            'Correlation comparisons use common defined cases. Bootstrap intervals are descriptive.',
            'source_scores_sha256': ev.sha(ev.OUT / 'scores.json'),
            'source_relations_sha256': ev.sha(ev.OUT / 'relations_and_ablation.json'),
            'physical_tolerance_raw_units': tolerance.tolist(), 'physical': physical,
            'point_contrasts': contrasts, 'relations': relation_results, 'ablations': ablations})
    print('Diagnostics complete', len(contrasts), len(physical))


if __name__ == '__main__':
    run()
