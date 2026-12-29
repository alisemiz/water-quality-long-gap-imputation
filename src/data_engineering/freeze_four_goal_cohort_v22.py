"""Exclude previously sampled watersheds and freeze V22 network-screened candidates."""
from pathlib import Path

import four_goal_discovery_v22 as d


def run():
    plan=d.checked_plan()
    net=d.read(d.OUT/'network_screen.json')
    assert net['plan_sha256']==d.sha(d.OUT/'plan.json')
    ids=set(plan['excluded_stations'])
    hucs=set(plan['excluded_huc8'])
    sources={}
    for path in sorted(d.R.glob('four_goal_stations_*/cohort_freeze.json')):
        if path.parent==d.OUT:continue
        c=d.read(path);sources[str(path.relative_to(d.ROOT))]=d.sha(path)
        for w in c.get('windows',[]):
            ids.add(w['station'])
            if w.get('huc8'):hucs.add(w['huc8'])
        audit={a['station'] for a in c.get('quality_audit',[]) if isinstance(a,dict) and 'station' in a}
        pp=path.parent/'plan.json'
        if pp.exists():
            for row in d.read(pp).get('candidates',[]):
                sid=row.get('station_id',row.get('station'))
                if sid in audit:
                    ids.add(sid)
                    if row.get('huc12'):hucs.add(row['huc12'][:8])
    # V21 and V21b candidate plans include rejected quality attempts.
    for version in ('v21','v21b'):
        p=d.R/('four_goal_stations_'+version)
        audit={a['station'] for a in d.read(p/'cohort_freeze.json')['quality_audit']}
        for r in d.read(p/'plan.json')['candidates']:
            if r['station_id'] in audit:
                ids.add(r['station_id']);hucs.add(r['huc12'][:8])
    chosen=[];selected=set();watersheds=set()
    for r in sorted((r for r in net['candidates'] if r['status']=='candidate'),
                    key=lambda r:d.rank(r['station_id'])):
        sid,h=r['station_id'],r['huc12'][:8]
        if sid in ids or h in hucs or h in watersheds or set(r['links'])&selected:continue
        if any(sid in a['links'] for a in chosen):continue
        chosen.append(r);selected.add(sid);watersheds.add(h)
    d.save(d.OUT/'candidate_freeze.json',{'plan_sha256':d.sha(d.OUT/'plan.json'),
           'network_sha256':d.sha(d.OUT/'network_screen.json'),'script_sha256':d.sha(Path(__file__)),
           'prior_cohort_hashes':sources,'excluded_huc8':sorted(hucs),'candidates':chosen,
           'target_statistics_used':False})
    print('V22 network and prior-watershed screened',len(chosen),flush=True)


if __name__=='__main__':run()
