"""Audit the combined V21 cohort before final inference."""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
R=ROOT/'data/interim/modeling/reports'
C=R/'four_goal_stations_v21_combined'


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def run():
    c=read(C/'cohort_freeze.json');ids={r['station'] for r in c['accepted']}
    assert len(ids)==len(c['accepted'])==len({w['huc8'] for w in c['windows']})
    prior=[R/'four_goal_stations_v14f/cohort_freeze.json',R/'four_goal_stations_v20/cohort_freeze.json']
    prior_ids=set();prior_huc=set()
    for path in prior:
        q=read(path);prior_ids.update(w['station'] for w in q['windows']);prior_huc.update(w['huc8'] for w in q['windows'])
    assert not ids&prior_ids and not {w['huc8'] for w in c['windows']}&prior_huc
    screens={r['station_id']:r for version in ('v21_discovery','v21b_discovery')
             for r in read(R/('four_goal_stations_'+version)/'network_screen.json')['candidates']}
    for sid in ids:
        assert screens[sid]['status']=='candidate' and not screens[sid]['prior_links']
        assert not set(screens[sid]['links'])&ids
    coverage=[]
    for sid in sorted(ids):
        ww=sorted((w for w in c['windows'] if w['station']==sid),key=lambda w:w['start_utc'])
        assert len(ww)==2
        assert (datetime.fromisoformat(ww[1]['start_utc'])-datetime.fromisoformat(ww[0]['start_utc'])).total_seconds()>=(30+7)*86400
        for w in ww:
            path=C/'windows'/(w['id']+'.npz');assert sha(path)==w['sha256']
            with np.load(path,allow_pickle=False) as f:x=f['values']
            assert x.shape==(30*96,5)
            cv=np.isfinite(x).mean(axis=0);assert np.all(cv>=.9)
            coverage.append(float(cv.min()))
    out={'status':'passed','cohort':sha(C/'cohort_freeze.json'),'script':sha(Path(__file__)),
        'stations':len(ids),'windows':len(c['windows']),'minimum_channel_coverage':min(coverage),
        'prior_station_overlap':0,'prior_huc8_overlap':0,'bounded_network_selected_links':0,
        'independence_certified':False}
    path=C/'verification.json';body=(json.dumps(out,indent=2)+'\n').encode()
    if path.exists():assert path.read_bytes()==body
    else:path.write_bytes(body)
    print('V21b cohort verification passed',len(ids))


if __name__=='__main__':run()
