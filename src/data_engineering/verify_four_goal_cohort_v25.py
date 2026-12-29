"""Verify V25 availability, provenance and bounded watershed screening."""
from datetime import datetime
from pathlib import Path

import numpy as np
import four_goal_discovery_v25 as m


def run():
    p = m.checked()
    c = m.read(m.OUT / 'cohort_freeze.json')
    f = m.read(m.OUT / 'candidate_freeze.json')
    assert f['plan'] == m.sha(m.OUT / 'plan.json')
    assert f['network'] == m.sha(m.OUT / 'network_screen.json')
    assert c['plan'] == m.sha(m.OUT / 'candidate_freeze.json')
    candidates = {r['station_id']: r for r in f['candidates']}
    ids = {r['station'] for r in c['accepted']}
    assert ids and ids <= set(candidates) and not ids & set(p['excluded_ids'])
    hucs = {candidates[s]['huc12'][:8] for s in ids}
    assert len(hucs) == len(ids) and not hucs & set(p['excluded_huc8'])
    assert all(not set(candidates[s]['links']) & ids for s in ids)
    for receipt in c['quality_audit']:
        path = m.OUT / 'station_quality' / (receipt['station'] + '.json')
        assert m.sha(path) == receipt['sha256']
        assert m.read(path)['accepted'] == receipt['accepted']
    coverage = []
    for sid in ids:
        windows = sorted((w for w in c['windows'] if w['station'] == sid),
                         key=lambda w: w['start_utc'])
        assert len(windows) == 2
        gap = (datetime.fromisoformat(windows[1]['start_utc']) -
               datetime.fromisoformat(windows[0]['start_utc'])).total_seconds()
        assert gap >= 37 * 86400
        for w in windows:
            path = m.OUT / 'windows' / (w['id'] + '.npz')
            assert m.sha(path) == w['sha256']
            with np.load(path, allow_pickle=False) as fz:
                x = fz['values']
            assert x.shape == (2880, 5)
            cov = float(np.isfinite(x).mean(axis=0).min())
            assert cov >= .9
            coverage.append(cov)
    m.save(m.OUT / 'verification.json', {
        'status': 'passed', 'script': m.sha(Path(__file__)),
        'cohort': m.sha(m.OUT / 'cohort_freeze.json'), 'stations': len(ids),
        'windows': len(c['windows']), 'minimum_channel_coverage': min(coverage),
        'prior_huc8_overlap': 0, 'bounded_network_links': 0,
        'independence_certified': False})
    print('V25 cohort verified', len(ids), flush=True)


if __name__ == '__main__':
    run()
