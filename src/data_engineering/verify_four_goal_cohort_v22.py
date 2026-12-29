"""Audit V22 availability, embargo, provenance and prior watershed exclusions."""
from datetime import datetime

import numpy as np
import four_goal_discovery_v22 as d


def run():
    c=d.read(d.OUT/'cohort_freeze.json')
    frozen=d.read(d.OUT/'candidate_freeze.json')
    assert c['plan']==d.sha(d.OUT/'candidate_freeze.json')
    assert frozen['network_sha256']==d.sha(d.OUT/'network_screen.json')
    ids={r['station'] for r in c['accepted']}
    assert len(ids)==len(c['accepted'])
    candidates={r['station_id']:r for r in frozen['candidates']}
    assert ids<=set(candidates)
    assert not {candidates[s]['huc12'][:8] for s in ids}&set(frozen['excluded_huc8'])
    assert len({candidates[s]['huc12'][:8] for s in ids})==len(ids)
    assert all(not set(candidates[s]['links'])&ids for s in ids)
    minimum=1.
    for sid in ids:
        ww=sorted((w for w in c['windows'] if w['station']==sid),key=lambda w:w['start_utc'])
        assert len(ww)==2
        assert (datetime.fromisoformat(ww[1]['start_utc'])-datetime.fromisoformat(ww[0]['start_utc'])).total_seconds()>=(30+7)*86400
        for w in ww:
            p=d.OUT/'windows'/(w['id']+'.npz');assert d.sha(p)==w['sha256']
            with np.load(p,allow_pickle=False) as f:x=f['values']
            assert x.shape==(2880,5)
            cov=float(np.isfinite(x).mean(axis=0).min());assert cov>=.9
            minimum=min(minimum,cov)
    result={'status':'passed','cohort':d.sha(d.OUT/'cohort_freeze.json'),'script':d.sha(__file__),
            'stations':len(ids),'windows':len(c['windows']),'minimum_channel_coverage':minimum,
            'bounded_network_links':0,'prior_huc8_overlap':0,'independence_certified':False}
    d.save(d.OUT/'verification.json',result)
    print('V22 cohort verified',len(ids),flush=True)


if __name__=='__main__':run()
