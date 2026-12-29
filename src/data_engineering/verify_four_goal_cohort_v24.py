"""Verify the fresh V24 cohort, source hashes and station/watershed exclusions."""
from datetime import datetime
from pathlib import Path

import numpy as np
import four_goal_discovery_v24b as d


def run():
    c=d.d.read(d.OUT/'cohort_freeze.json');f=d.d.read(d.OUT/'candidate_freeze.json')
    p=d.v24.checked()
    assert c['plan']==d.d.sha(d.OUT/'candidate_freeze.json')
    assert f['network_sha256']==d.d.sha(d.OUT/'network_screen.json')
    assert f['script_sha256']==d.d.sha(Path(d.v24.__file__))
    candidates={r['station_id']:r for r in f['candidates']}
    ids={r['station'] for r in c['accepted']}
    assert ids<=set(candidates) and not ids&set(p['excluded_stations'])
    hucs={candidates[s]['huc12'][:8] for s in ids}
    assert len(hucs)==len(ids) and not hucs&set(p['excluded_huc8'])
    assert all(not set(candidates[s]['links'])&ids for s in ids)
    coverage=[]
    for sid in ids:
        ww=sorted((w for w in c['windows'] if w['station']==sid),key=lambda w:w['start_utc'])
        assert len(ww)==2
        assert (datetime.fromisoformat(ww[1]['start_utc'])-datetime.fromisoformat(ww[0]['start_utc'])).total_seconds()>=37*86400
        for w in ww:
            path=d.OUT/'windows'/(w['id']+'.npz');assert d.d.sha(path)==w['sha256']
            with np.load(path,allow_pickle=False) as fz:x=fz['values']
            assert x.shape==(2880,5)
            cov=float(np.isfinite(x).mean(axis=0).min());assert cov>=.9;coverage.append(cov)
    d.d.save(d.OUT/'verification.json',{'status':'passed','script':d.d.sha(Path(__file__)),
        'cohort':d.d.sha(d.OUT/'cohort_freeze.json'),'stations':len(ids),'windows':len(c['windows']),
        'minimum_channel_coverage':min(coverage) if coverage else None,'prior_huc8_overlap':0,
        'bounded_network_links':0,'independence_certified':False})
    print('V24 cohort verified',len(ids),flush=True)


if __name__=='__main__':run()
