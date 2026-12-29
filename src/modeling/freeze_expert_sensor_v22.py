"""Freeze V22 final evaluation using the configured minimum_huc2 field."""
from pathlib import Path

import expert_sensor_v22 as m


def run():
    ev=m.ev
    assert ev.read(m.OUT/'dev_plan.json')['bindings']==m.bindings()
    c=ev.read(m.COHORT/'cohort_freeze.json');cfg=ev.read(m.CFG)
    audit=ev.read(m.COHORT/'verification.json')
    assert audit['status']=='passed' and audit['cohort']==ev.sha(m.COHORT/'cohort_freeze.json')
    stations={w['station'] for w in c['windows']}
    dev=set(ev.read(m.OUT/'frozen_weights.json')['stations'])
    old=set(ev.read(m.prior.OUT/'final_plan.json')['stations'])
    old.update(w['station'] for version in ('v14f','v20') for w in
               ev.read(m.ROOT/f'data/interim/modeling/reports/four_goal_stations_{version}/cohort_freeze.json')['windows'])
    assert stations and not stations&(dev|old)
    ev.save(m.OUT/'final_plan.json',{'bindings':m.bindings(),'weights':ev.sha(m.OUT/'frozen_weights.json'),
        'cohort':ev.sha(m.COHORT/'cohort_freeze.json'),'stations':sorted(stations),'scenarios':m.SCENARIOS,
        'adequate':len(stations)>=cfg['minimum_stations'] and len(c['huc2_regions'])>=cfg['minimum_huc2'],
        'freeze_script':ev.sha(Path(__file__)),'cohort_audit':ev.sha(m.COHORT/'verification.json'),
        'scope':'All scenarios share the same oxygen masks and frozen weights. New station evaluation only.'})
    print('V22 final frozen',len(stations),flush=True)


if __name__=='__main__':run()
