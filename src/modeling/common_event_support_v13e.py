"""Compare event F1 on the same truth-event-positive blocks for each method."""
from collections import defaultdict

import numpy as np

import daily_prior_fusion_v13d as daily
from event_detection_v13 import detection

ev = daily.ev
OUT = ev.ROOT / 'data/interim/modeling/reports/daily_convergence_v13e'


def run():
    scores = ev.read(OUT / 'scores.json')
    folds = {(r['heldout'], r['channel'], r['scenario']): r for r in scores['folds']}
    hashes = ev.read(ev.OUT / 'forecast_hashes.json')['files']
    cfg = ev.read(ev.forecast.CFG)
    _, centers, scales = ev.forecast.v7.environment()
    floor = -centers / scales
    rows = []
    for w in ev.read(ev.OUT / 'plan.json')['windows']:
        path = ev.ROOT / cfg['cohort'] / 'windows' / (w['id'] + '.npz')
        assert ev.sha(path) == w['sha256']
        with np.load(path, allow_pickle=False) as f: z = (f['values'] - centers) / scales
        for frac in cfg['fractions']:
            for ch in (2, 3):
                name = f'forecasts/{w["id"]}_{frac:.1f}_single_{ch}.npz'
                assert ev.sha(ev.OUT / name) == hashes[name]
                with np.load(ev.OUT / name, allow_pickle=False) as f:
                    x, a, y, ti = (f[k] for k in ('experts', 'anchor', 'target', 'time'))
                prior = ev.daily(z, ch, ti)
                prior = np.where(np.isfinite(prior), prior, a[:, 0])
                outside = np.ones(len(z), bool); outside[ti] = False
                lo, hi = np.quantile(z[outside & np.isfinite(z[:, ch]), ch], [.1, .9])
                design = np.column_stack([prior, x[:, :, 0].T])
                fold = folds[(w['station'], ev.CODES[ch], 'single')]
                methods = {'interpolation': a[:, 0], 'daily_median': prior, 'equal_four': x[:, :, 0].mean(axis=0),
                           **{k: design @ np.array(v) for k, v in fold['weights'].items()}}
                for tail, threshold in [('low', lo), ('high', hi)]:
                    for method, pred in methods.items():
                        metric = detection(ev.project(pred, ch, floor), y[:, 0], threshold, tail == 'high')
                        rows.append({'station': w['station'], 'window': w['id'], 'fraction': frac,
                            'channel': ev.CODES[ch], 'tail': tail, 'method': method, **metric})
    positive = [r for r in rows if r['true_events'] > 0]
    summary = ev.summarize(positive, ('channel', 'tail', 'method'),
                           ('event_f1', 'point_f1', 'true_events', 'predicted_events', 'matched_events'))
    counts = defaultdict(set)
    for r in positive: counts[(r['channel'], r['tail'])].add((r['station'], r['window'], r['fraction']))
    ev.save(OUT / 'common_event_support.json', {'scores_sha256': ev.sha(OUT / 'scores.json'),
        'support': [{'channel': k[0], 'tail': k[1], 'conditions': len(v)} for k, v in sorted(counts.items())],
        'summary': summary, 'rows': rows,
        'scope': 'Post-score comparison on identical conditions with at least one true event. '
                 'False alarms in event-free conditions remain in rows and require separate assessment.'})
    print('Common event support', {str(k): len(v) for k, v in counts.items()})


if __name__ == '__main__':
    run()
