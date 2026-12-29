"""Run V21's frozen model on the combined, availability-only V21b cohort."""
import argparse
from pathlib import Path

import reliability_event_hybrid_v21 as m

ev=m.ev
ORIGINAL_BINDINGS=m.final_bindings
COMBINED=m.ROOT/'data/interim/modeling/reports/four_goal_stations_v21_combined'


def configure():
    m.COHORT=COMBINED
    def bindings():
        p=ev.read(m.OUT/'execution_v21b.json')
        assert p['adapter']==ev.sha(Path(__file__))
        return {**ORIGINAL_BINDINGS(),'adapter':p['adapter'],'execution':ev.sha(m.OUT/'execution_v21b.json')}
    m.final_bindings=bindings


def prepare():
    ev.save(m.OUT/'execution_v21b.json',{'adapter':ev.sha(Path(__file__)),
        'model':ev.sha(Path(m.__file__)),
        'materializer':ev.sha(m.ROOT/'src/data_engineering/materialize_four_goal_cohort_v21b.py'),
        'scope':'Additional stations were selected for availability before any V21 final scores. '
                'The V21 model and development parameters are unchanged.'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','freeze-final','infer','collect','evaluate','report'])
    p.add_argument('--shard',type=int,default=0);a=p.parse_args()
    if a.stage=='prepare':prepare()
    else:
        configure()
        if a.stage=='report':
            import report_reliability_event_v21a as report
            report.run()
        else:
            {'freeze-final':m.freeze_final,'infer':lambda:m.infer(a.shard),
             'collect':m.collect,'evaluate':m.evaluate}[a.stage]()
