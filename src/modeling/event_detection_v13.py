"""Supplementary V13 tail detection on matched, frozen forecasts."""
import argparse
from pathlib import Path

import numpy as np

import evaluate_four_goals_v13 as ev

OUT = ev.OUT


def bindings():
    return {'script': ev.sha(Path(__file__)), 'analysis': ev.sha(OUT / 'analysis_plan.json'),
            'forecast_manifest': ev.sha(OUT / 'forecast_manifest.json')}


def intervals(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def detection(pred, truth, threshold, high):
    valid = np.isfinite(pred) & np.isfinite(truth)
    pm = valid & ((pred > threshold) if high else (pred < threshold))
    tm = valid & ((truth > threshold) if high else (truth < threshold))
    pp, tt = intervals(pm), intervals(tm)
    overlaps = []
    for i, (a, b) in enumerate(pp):
        for j, (c, d) in enumerate(tt):
            overlap = max(0, min(b, d) - max(a, c))
            if overlap:
                iou = overlap / (max(b, d) - min(a, c))
                if iou >= 0.1:
                    overlaps.append((iou, i, j))
    used_p, used_t, durations = set(), set(), []
    for _, i, j in sorted(overlaps, reverse=True):
        if i not in used_p and j not in used_t:
            used_p.add(i); used_t.add(j)
            durations.append(abs((pp[i][1] - pp[i][0]) - (tt[j][1] - tt[j][0])) / 4)
    tp = int(np.sum(pm & tm)); n_p = int(pm.sum()); n_t = int(tm.sum())
    return {'point_precision': tp / n_p if n_p else None,
            'point_recall': tp / n_t if n_t else None,
            'point_f1': 2 * tp / (n_p + n_t) if n_p + n_t else None,
            'event_precision': len(used_p) / len(pp) if pp else None,
            'event_recall': len(used_t) / len(tt) if tt else None,
            'event_f1': 2 * len(used_p) / (len(pp) + len(tt)) if pp or tt else None,
            'matched_duration_error_hours': float(np.mean(durations)) if durations else None,
            'true_events': len(tt), 'predicted_events': len(pp), 'matched_events': len(used_p)}


def prepare():
    ev.save(OUT / 'event_detection_plan.json', {'bindings': bindings(),
        'rule': 'Visible same-channel p10/p90. Contiguous runs on the 15-minute grid; greedy one-to-one IoU >= 0.1. Missing truth breaks events.'})
    print('Event detection plan frozen')


def run():
    assert ev.read(OUT / 'event_detection_plan.json')['bindings'] == bindings()
    hashes = ev.read(OUT / 'forecast_hashes.json')['files']
    cfg = ev.read(ev.forecast.CFG)
    model, centers, scales = ev.forecast.v7.environment()
    floor = -centers / scales
    weights = {g['parameter_code']: np.array([g['weights'][k] for k in ev.KINDS])
               for g in model['fusion_rules']['groups'] if g['window_family'] == 'long'}
    rows = []
    for w in ev.read(OUT / 'plan.json')['windows']:
        path = ev.ROOT / cfg['cohort'] / 'windows' / (w['id'] + '.npz')
        assert ev.sha(path) == w['sha256']
        with np.load(path, allow_pickle=False) as f:
            z = (f['values'] - centers) / scales
        for frac in cfg['fractions']:
            for scenario in [f'single_{ch}' for ch in range(5)] + ['all_hidden']:
                name = f'forecasts/{w["id"]}_{frac:.1f}_{scenario}.npz'
                assert ev.sha(OUT / name) == hashes[name]
                with np.load(OUT / name, allow_pickle=False) as f:
                    x, a, y, ti, channels = (f[k] for k in ('experts', 'anchor', 'target', 'time', 'channels'))
                for j, ch in enumerate(channels):
                    visible = np.ones(len(z), dtype=bool); visible[ti] = False
                    sample = z[visible & np.isfinite(z[:, ch]), ch]
                    lo, hi = np.quantile(sample, [.1, .9])
                    methods = {'interpolation': a[:, j], 'equal_four': x[:, :, j].mean(axis=0),
                               'v1_long_weights': weights[ev.CODES[ch]] @ x[:, :, j],
                               **dict(zip(ev.KINDS, x[:, :, j]))}
                    for method, raw in methods.items():
                        p = ev.project(raw, ch, floor)
                        for side, threshold in [('low', lo), ('high', hi)]:
                            rows.append({'station': w['station'], 'window': w['id'], 'fraction': frac,
                                'scenario': scenario, 'channel': ev.CODES[ch], 'method': method, 'tail': side,
                                **detection(p, y[:, j], threshold, side == 'high')})
    fields = ('point_precision', 'point_recall', 'point_f1', 'event_precision', 'event_recall',
              'event_f1', 'matched_duration_error_hours', 'true_events', 'predicted_events', 'matched_events')
    ev.save(OUT / 'event_detection_scores.json', {'plan_sha256': ev.sha(OUT / 'event_detection_plan.json'),
            'rows': rows, 'summary': ev.summarize(rows, ('scenario', 'channel', 'method', 'tail'), fields)})
    print('Event detection rows', len(rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare', 'run'])
    {'prepare': prepare, 'run': run}[p.parse_args().stage]()
