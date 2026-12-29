"""Audit the combined V24b/V24c availability-only cohort."""
from datetime import datetime
from pathlib import Path

import numpy as np
import supplement_four_goal_cohort_v24c as m


def run():
    c=m.read(m.OUT/'cohort_freeze.json');f=m.read(m.OUT/'candidate_freeze.json')
    assert m.read(m.OUT/'plan.json')['bindings']==m.bindings()
    assert c['plan']==m.sha(m.OUT/'candidate_freeze.json')
    assert f['source_candidates']==m.sha(m.SOURCE/'candidate_freeze.json')
    p=m.read(m.SOURCE/'plan.json');candidates={r['station_id']:r for r in f['candidates']}
    ids={r['station'] for r in c['accepted']}
    assert ids<=set(candidates) and not ids&set(p['excluded_stations'])
    hucs={candidates[s]['huc12'][:8] for s in ids}
    assert len(hucs)==len(ids) and not hucs&set(f['excluded_huc8'])
    assert all(not set(candidates[s]['links'])&ids for s in ids)
    coverage=[]
    for sid in ids:
        ww=sorted((w for w in c['windows'] if w['station']==sid),key=lambda w:w['start_utc'])
        assert len(ww)==2
        assert (datetime.fromisoformat(ww[1]['start_utc'])-datetime.fromisoformat(ww[0]['start_utc'])).total_seconds()>=37*86400
        for w in ww:
            path=m.OUT/'windows'/(w['id']+'.npz');assert m.sha(path)==w['sha256']
            with np.load(path,allow_pickle=False) as fz:x=fz['values']
            assert x.shape==(2880,5)
            cov=float(np.isfinite(x).mean(axis=0).min());assert cov>=.9;coverage.append(cov)
    m.save(m.OUT/'verification.json',{'status':'passed','script':m.sha(Path(__file__)),
        'cohort':m.sha(m.OUT/'cohort_freeze.json'),'stations':len(ids),'windows':len(c['windows']),
        'minimum_channel_coverage':min(coverage),'prior_huc8_overlap':0,'bounded_network_links':0,
        'independence_certified':False})
    print('V24c cohort verified',len(ids),flush=True)


if __name__=='__main__':run()
