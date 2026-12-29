"""Replay daily-prior OOF scores and measure paired gains and event detection."""
from collections import defaultdict

import numpy as np

import daily_prior_fusion_v13d as daily
import diagnostics_four_goals_v13c as diag
from event_detection_v13 import detection

ev, OUT = daily.ev, daily.OUT


def run():
    score = ev.read(OUT / 'scores.json')
    assert score['plan_sha256'] == ev.sha(OUT / 'plan.json')
    assert ev.read(OUT / 'plan.json')['bindings'] == daily.bindings()
    folds = {(r['heldout'], r['channel'], r['scenario']): r for r in score['folds']}
    rows = {(r['window'], r['fraction'], r['channel'], r['scenario'], r['method']): r for r in score['rows']}
    hashes = ev.read(ev.OUT / 'forecast_hashes.json')['files']
    cfg = ev.read(ev.forecast.CFG)
    _, centers, scales = ev.forecast.v7.environment()
    floor = -centers / scales
    events, replayed = [], 0
    for fold in folds.values():
        assert fold['heldout'] not in fold['training_stations']
        for weight in fold['weights'].values():
            assert np.isclose(sum(weight), 1) and np.all(np.array(weight) >= daily.cf.LOWER - 1e-9)
    for w in ev.read(ev.OUT / 'plan.json')['windows']:
        path = ev.ROOT / cfg['cohort'] / 'windows' / (w['id'] + '.npz')
        assert ev.sha(path) == w['sha256']
        with np.load(path, allow_pickle=False) as f:
            z = (f['values'] - centers) / scales
        for frac in cfg['fractions']:
            for label in [f'single_{c}' for c in range(5)] + ['all_hidden']:
                scenario = 'single' if label.startswith('single') else label
                name = f'forecasts/{w["id"]}_{frac:.1f}_{label}.npz'
                assert ev.sha(ev.OUT / name) == hashes[name]
                with np.load(ev.OUT / name, allow_pickle=False) as f:
                    x, a, y, ti, channels = (f[k] for k in ('experts', 'anchor', 'target', 'time', 'channels'))
                for j, ch in enumerate(channels):
                    outside = np.ones(len(z), bool); outside[ti] = False
                    sample = z[outside & np.isfinite(z[:, ch]), ch]
                    lo, hi = np.quantile(sample, [.1, .9])
                    prior = np.empty(len(ti))
                    for slot_id in np.unique(ti % 96):
                        slot = np.arange(len(z)) % 96 == slot_id
                        vals = z[outside & slot & np.isfinite(z[:, ch]), ch]
                        selected = ti % 96 == slot_id
                        prior[selected] = np.median(vals) if len(vals) else a[selected, j]
                    valid = np.isfinite(y[:, j]) & np.isfinite(prior) & np.all(np.isfinite(x[:, :, j]), axis=0)
                    design = np.column_stack([prior[valid], x[:, valid, j].T])
                    fold = folds[(w['station'], ev.CODES[ch], scenario)]
                    predictions = {'interpolation': a[valid, j], 'daily_median': design[:, 0],
                        'equal_four': design[:, 1:].mean(axis=1),
                        **{k: design @ np.array(v) for k, v in fold['weights'].items()}}
                    truth = y[valid, j]
                    # Preserve original grid for event runs, including missing truth.
                    for method, pred in predictions.items():
                        pred = ev.project(pred, ch, floor)
                        ref = rows[(w['id'], frac, ev.CODES[ch], scenario, method)]
                        actual = float(np.abs(pred - truth).mean())
                        assert np.isclose(actual, ref['nmae'], rtol=1e-8, atol=1e-10)
                        replayed += 1
                        full = np.full(len(ti), np.nan); full[valid] = pred
                        for side, threshold in [('low', lo), ('high', hi)]:
                            events.append({'station': w['station'], 'window': w['id'], 'fraction': frac,
                                'channel': ev.CODES[ch], 'scenario': scenario, 'method': method, 'tail': side,
                                **detection(full, y[:, j], threshold, side == 'high')})
    contrasts = []
    for ch in ev.CODES:
        for scenario in ('single', 'all_hidden'):
            for frac in (None, .4, .5, .6):
                subset = [r for r in score['rows'] if r['channel'] == ch and r['scenario'] == scenario
                          and (frac is None or r['fraction'] == frac)]
                avg = {m: diag.station_average([r for r in subset if r['method'] == m], 'nmae')
                       for m in ('interpolation', 'daily_median', 'equal_four', 'daily_point_huber', 'daily_tail_huber')}
                for method in ('daily_point_huber', 'daily_tail_huber'):
                    for baseline in ('interpolation', 'daily_median', 'equal_four'):
                        delta = {s: avg[baseline][s] - avg[method][s] for s in sorted(avg[baseline])}
                        contrasts.append({'channel': ch, 'scenario': scenario, 'fraction': frac, 'method': method,
                            'baseline': baseline, 'relative_gain': float(np.mean(list(delta.values())) /
                            np.mean(list(avg[baseline].values()))), **diag.paired(delta)})
    event_fields = ('point_f1', 'event_f1', 'point_precision', 'point_recall', 'event_precision',
                    'event_recall', 'matched_duration_error_hours')
    ev.save(OUT / 'audit_and_diagnostics.json', {'status': 'passed', 'score_replays': replayed,
        'scores_sha256': ev.sha(OUT / 'scores.json'), 'contrasts': contrasts,
        'event_summary': ev.summarize(events, ('scenario', 'channel', 'method', 'tail'), event_fields),
        'scope': 'Post-score diagnostics. Bootstrap intervals are descriptive on previously exposed stations.'})
    print('Daily-prior score replays', replayed, 'event rows', len(events))


if __name__ == '__main__':
    run()
