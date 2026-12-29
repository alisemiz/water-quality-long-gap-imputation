"""Verify combined V25/V25d cohort without using model predictions."""
from datetime import datetime
from pathlib import Path

import numpy as np
import four_goal_discovery_v25d as m


def run():
    p = m.checked()
    dest = m.R / 'four_goal_stations_v25d'
    c = m.read(dest / 'cohort_freeze.json')
    f = m.read(dest / 'candidate_freeze.json')
    assert c['plan'] == m.sha(dest / 'candidate_freeze.json')
    assert f['sources'] == [m.sha(m.SOURCE / 'candidate_freeze.json'), m.sha(m.OUT / 'candidate_freeze.json')]
    assert c['sources'] == [m.sha(m.SOURCE / 'cohort_freeze.json'), m.sha(m.OUT / 'cohort_freeze.json')]
    assert c['supplement_plan'] == m.sha(m.OUT / 'plan.json')
    ids = {r['station'] for r in c['accepted']}
    candidates = {r['station_id']: r for r in f['candidates']}
    first_ids = {r['station'] for r in m.read(m.SOURCE / 'cohort_freeze.json')['accepted']}
    old_plan = m.read(m.SOURCE / 'plan.json')
    assert ids and ids <= set(candidates) and not ids & set(old_plan['excluded_ids'])
    assert not (ids - first_ids) & set(p['excluded_ids'])
    hucs = {candidates[s]['huc12'][:8] for s in ids}
    assert len(hucs) == len(ids) and not hucs & set(old_plan['excluded_huc8'])
    assert all(not set(candidates[s]['links']) & ids for s in ids)
    coverage = []
    for sid in ids:
        windows = sorted((w for w in c['windows'] if w['station'] == sid), key=lambda w: w['start_utc'])
        assert len(windows) == 2
        gap = (datetime.fromisoformat(windows[1]['start_utc']) -
               datetime.fromisoformat(windows[0]['start_utc'])).total_seconds()
        assert gap >= 37 * 86400
        for w in windows:
            path = dest / 'windows' / (w['id'] + '.npz')
            assert m.sha(path) == w['sha256']
            with np.load(path, allow_pickle=False) as fz:
                x = fz['values']
            assert x.shape == (2880, 5)
            cov = float(np.isfinite(x).mean(axis=0).min())
            assert cov >= .9
            coverage.append(cov)
    m.save(dest / 'verification.json', {'status': 'passed', 'script': m.sha(Path(__file__)),
        'cohort': m.sha(dest / 'cohort_freeze.json'), 'stations': len(ids), 'windows': len(c['windows']),
        'minimum_channel_coverage': min(coverage), 'prior_huc8_overlap': 0, 'bounded_network_links': 0,
        'independence_certified': False})
    print('V25 combined cohort verified', len(ids), flush=True)


if __name__ == '__main__':
    run()
