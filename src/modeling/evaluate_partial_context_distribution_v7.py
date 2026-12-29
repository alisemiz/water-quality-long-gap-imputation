"""V7 scoring entry point with matched selected-model context comparisons.

The original frozen inference script remains unchanged after its scoring-key error.
"""
import numpy as np

import partial_context_distribution_v7 as e


def main():
    cfg = e.read(e.CFG); m = e.verify(); records, centers, scales = e.load(cfg, m); stations = m['stations']
    point_rows, distribution_rows, selections, context_rows = [], [], [], []
    points = {key: e.candidates(r, key[1], centers, scales, cfg) for key, r in records.items()}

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
                for pattern in e.PATTERNS:
                    key = (outer, ch, frac, pattern); y = records[key]['target']; selected = choose(train, ch, frac, pattern)
                    donor_names = {s: choose([t for t in train if t != s], ch, frac, pattern) for s in train}
                    selections.append({'outer': outer, 'channel': e.v5.CODES[ch], 'fraction': frac, 'pattern': pattern,
                        'selected': selected, 'donor_crossfit_candidates': donor_names, 'thresholds_normalized': [float(lo), float(hi)]})
                    for name, p in {**points[key], 'selected': points[key][selected]}.items():
                        point_rows.append({'station': outer, 'channel': e.v5.CODES[ch], 'fraction': frac, 'pattern': pattern,
                            'method': name, 'nmae': float(np.abs(p - y).mean()), 'mae': float(np.abs(p - y).mean() * scales[ch])})
                        if pattern != 'all_hidden':
                            full = (outer, ch, frac, 'all_hidden')
                            # Hold the method fixed for the paired context contrast.
                            full_name = selected if name == 'selected' else name
                            context_rows.append({'station': outer, 'channel': e.v5.CODES[ch], 'fraction': frac, 'pattern': pattern,
                                'method': name, 'matched_full_method': full_name, 'nmae': float(np.abs(p - y).mean()),
                                'all_hidden_nmae': float(np.abs(points[full][full_name] - y).mean())})
                    selected_point = points[key][selected]; anchor = points[key]['interpolation']
                    selected_residuals = np.stack([records[(s, ch, frac, pattern)]['target'] -
                        points[(s, ch, frac, pattern)][donor_names[s]] for s in train])
                    anchor_residuals = np.stack([records[(s, ch, frac, pattern)]['target'] -
                        points[(s, ch, frac, pattern)]['interpolation'] for s in train])
                    distributions = {'selected_point': selected_point[None], 'interpolation_point': anchor[None],
                        'selected_empirical': e.project(selected_point + selected_residuals, ch, centers, scales, cfg),
                        'interpolation_empirical': e.project(anchor + anchor_residuals, ch, centers, scales, cfg)}
                    for name, samples in distributions.items():
                        distribution_rows.append({'station': outer, 'channel': e.v5.CODES[ch], 'fraction': frac,
                            'pattern': pattern, 'method': name, 'members': len(samples),
                            **e.distribution_metrics(samples, y, cfg['interval_levels'], lo, hi)})
    aggregate = []
    for ch in [e.v5.CODES[t['channel']] for t in cfg['targets']]:
        for frac in cfg['fractions']:
            for pattern in e.PATTERNS:
                for method in ['selected_point', 'interpolation_point', 'selected_empirical', 'interpolation_empirical']:
                    subset = [r for r in distribution_rows if r['channel'] == ch and r['fraction'] == frac and r['pattern'] == pattern and r['method'] == method]
                    aggregate.append({'channel': ch, 'fraction': frac, 'pattern': pattern, 'method': method,
                        'crps': float(np.mean([r['crps'] for r in subset])), 'wis': float(np.mean([r['wis'] for r in subset])),
                        'median_nmae': float(np.mean([r['median_nmae'] for r in subset])),
                        'coverage': {str(q): float(np.mean([r['coverage'][str(q)] for r in subset])) for q in cfg['interval_levels']},
                        'width': {str(q): float(np.mean([r['width'][str(q)] for r in subset])) for q in cfg['interval_levels']},
                        'event_crps': {k: float(np.mean([r['event_crps'][k] for r in subset])) for k in subset[0]['event_crps']}})
    e.save(e.OUT / 'scores.json', {'point_rows': point_rows, 'context_rows': context_rows, 'distribution_rows': distribution_rows,
        'distribution_aggregate': aggregate, 'selections': selections, 'independent_final': False,
        'limitations': 'Four exposed stations, one block each; three donor paths per outer fold. Intervals are exploratory and not guaranteed calibrated.'})
    e.save(e.OUT / 'verification.json', {'status': 'passed', 'stations': len(stations), 'point_rows': len(point_rows),
        'distribution_rows': len(distribution_rows), 'context_rows': len(context_rows), 'target_masks_matched': True,
        'outer_excluded_from_selection_and_calibration': True, 'scores_sha256': e.digest(e.OUT / 'scores.json'),
        'evaluation_script_sha256': e.digest(e.Path(__file__)), 'independent_final': False})
    print('Scored', len(point_rows), 'point and', len(distribution_rows), 'distribution rows', flush=True)


if __name__ == '__main__':
    main()
