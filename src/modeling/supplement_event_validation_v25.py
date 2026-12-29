"""Post hoc descriptive single-expert comparisons from frozen V25 predictions."""
from pathlib import Path

import numpy as np

import event_validation_v25 as m
from report_event_validation_v25 import FIELDS, event_pair
from report_expert_sensor_v22 import paired
from evaluate_four_goal_final_v18 import event_f1

ev = m.ev
OUT = m.OUT.parent / 'event_validation_v25_supplement'


def run():
    plan = m.check()
    scores = ev.read(m.OUT / 'scores.json')
    hashes = ev.read(m.OUT / 'final/feature_hashes.json')
    assert scores['features'] == ev.sha(m.OUT / 'final/feature_hashes.json')
    _, centers, scales = ev.forecast.v7.environment()
    floor = -centers / scales
    rows = []
    for w in ev.read(m.COHORT / 'cohort_freeze.json')['windows']:
        source = m.COHORT / 'windows' / (w['id'] + '.npz')
        assert ev.sha(source) == w['sha256']
        with np.load(source, allow_pickle=False) as f:
            z = (f['values'] - centers) / scales
        for frac, scenario, ti, _ in m.cases(w):
            name = f"features/{w['id']}_{frac:.1f}_{scenario}.npz"
            path = m.OUT / 'final' / name
            assert ev.sha(path) == hashes['files'][name]
            with np.load(path, allow_pickle=False) as f:
                raw, bounds, time = f['x'], f['bounds'], f['time']
            assert np.array_equal(time, ti)
            x = m.v24.v.projected(raw, 2, floor)
            y = z[ti, 2]
            for i, method in enumerate(m.a.v23.NAMES[1:], 3):
                met = ev.metric(x[:, i], y, *bounds, scales[2])
                assert met is not None
                met['high_event_f1'] = event_f1(x[:, i], y, bounds[1], True)
                met['low_event_f1'] = event_f1(x[:, i], y, bounds[0], False)
                rows.append({'station': w['station'], 'window': w['id'], 'fraction': frac,
                             'scenario': scenario, 'method': method, **met})
    combined = scores['rows'] + rows
    cfg = ev.read(m.CFG)
    contrasts = {name: paired(combined, ('single', name), ('single', 'event'), cfg)
                 for name in m.a.v23.NAMES[1:]}
    events = {name: {metric: event_pair(combined, 'event', name, metric, cfg)
                     for metric in ('high_event_f1', 'low_event_f1')}
              for name in m.a.v23.NAMES[1:]}
    ev.save(OUT / 'scores.json', {'source_scores': ev.sha(m.OUT / 'scores.json'),
        'source_features': ev.sha(m.OUT / 'final/feature_hashes.json'), 'script': ev.sha(Path(__file__)),
        'rows': rows, 'summary': ev.summarize(rows, ('scenario', 'method'), FIELDS),
        'by_fraction': ev.summarize(rows, ('scenario', 'fraction', 'method'), FIELDS),
        'point_contrasts': contrasts, 'events': events,
        'scope': 'Post hoc descriptive analysis of existing frozen predictions. No refitting or model selection.'})
    assert ev.sha(m.OUT / 'scores.json') == ev.read(OUT / 'scores.json')['source_scores']
    print('V25 supplementary comparisons', len(rows), flush=True)


if __name__ == '__main__':
    run()
