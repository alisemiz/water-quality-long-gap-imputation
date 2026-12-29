"""Independent replay of V7 event-distribution scores and context contrasts."""
from itertools import groupby

import numpy as np

import partial_context_distribution_v7 as e
from verify_partial_context_distribution_v7 import empirical_crps


def longest(values):
    return max((sum(1 for _ in run) for value, run in groupby(values) if value), default=0) / 4


def events(x, lo, hi):
    return [np.max(x), np.min(x), np.argmax(x) / 4, np.argmin(x) / 4,
            longest(x > hi), longest(x < lo), np.std(x)]


def main():
    cfg = e.read(e.CFG); manifest = e.verify(); records, centers, scales = e.load(cfg, manifest)
    scores = e.read(e.OUT / 'scores.json'); stations = manifest['stations']
    points = {k: e.candidates(r, k[1], centers, scales, cfg) for k, r in records.items()}
    rows = {(r['station'], r['channel'], r['fraction'], r['pattern'], r['method']): r for r in scores['distribution_rows']}
    names = ['peak', 'dip', 'peak_time_hours', 'dip_time_hours', 'high_longest_hours', 'low_longest_hours', 'std']
    maximum, count = 0., 0
    for sel in scores['selections']:
        outer, frac, pat = sel['outer'], sel['fraction'], sel['pattern']; ch = e.v5.CODES.index(sel['channel'])
        train = [s for s in stations if s != outer]; key = (outer, ch, frac, pat)
        y = records[key]['target']; selected = points[key][sel['selected']]; anchor = points[key]['interpolation']
        lo, hi = np.quantile(np.concatenate([records[(s, ch, .6, 'all_hidden')]['target'] for s in train]), [.1, .9])
        sr = np.stack([records[(s, ch, frac, pat)]['target'] - points[(s, ch, frac, pat)][sel['donor_crossfit_candidates'][s]] for s in train])
        ar = np.stack([records[(s, ch, frac, pat)]['target'] - points[(s, ch, frac, pat)]['interpolation'] for s in train])
        for name, samples in {'selected_point': selected[None], 'interpolation_point': anchor[None],
                'selected_empirical': e.project(selected + sr, ch, centers, scales, cfg),
                'interpolation_empirical': e.project(anchor + ar, ch, centers, scales, cfg)}.items():
            row = rows[(outer, sel['channel'], frac, pat, name)]
            actual = events(y, lo, hi); simulated = np.array([events(x, lo, hi) for x in samples])
            for i, event in enumerate(names):
                value = empirical_crps(simulated[:, i], actual[i]); error = abs(value - row['event_crps'][event])
                maximum = max(maximum, error); assert error < 1e-9
            count += 1
    for row in scores['context_rows']:
        ch = e.v5.CODES.index(row['channel']); key = (row['station'], ch, row['fraction'], 'all_hidden')
        p = points[key][row['matched_full_method']]; y = records[key]['target']
        assert abs(float(np.abs(p-y).mean()) - row['all_hidden_nmae']) < 1e-12
    e.save(e.OUT / 'event_verification.json', {'status': 'passed', 'event_distribution_rows_replayed': count,
        'context_contrasts_verified': len(scores['context_rows']), 'max_event_crps_difference': maximum,
        'scores_sha256': e.digest(e.OUT / 'scores.json'), 'script_sha256': e.digest(e.Path(__file__))})
    print('Verified', count, 'event distributions and', len(scores['context_rows']), 'context contrasts')


if __name__ == '__main__':
    main()
