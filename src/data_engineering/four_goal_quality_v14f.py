"""Extend the frozen V14d cohort using the remaining V14e network candidates."""
import argparse
from pathlib import Path

import four_goal_quality_v14d as quality

base=quality.base
ROOT=quality.ROOT
PRIOR=quality.OUT
SOURCE=ROOT/'data/interim/modeling/reports/four_goal_stations_v14e'
OUT=ROOT/'data/interim/modeling/reports/four_goal_stations_v14f'
RAW=ROOT/'data/raw/four_goal_stations_v14f'
BASE_CFG=quality.CFG
EXT_CFG=ROOT/'configs/data_engineering/four_goal_quality_v14f.json'


def configure():
    quality.OUT=OUT;quality.SOURCE=SOURCE;quality.ORIGINAL=PRIOR;base.RAW=RAW
    prior=base.read(PRIOR/'cohort_freeze.json')
    cfg=base.read(BASE_CFG)
    cfg['version']='four_goal_quality_v14f'
    cfg['preferred_stations']=max(1,cfg['preferred_stations']-len(prior['accepted']))
    cfg['scope']='Extend V14d toward the combined preferred station count using remaining V14e candidates.'
    base.write(EXT_CFG,cfg)
    quality.CFG=EXT_CFG
    quality.bindings=lambda: {'wrapper':base.sha(Path(__file__)),
        'quality_script':base.sha(Path(quality.__file__)),'config':base.sha(quality.CFG),
        'national_candidates':base.sha(SOURCE/'candidate_freeze.json'),
        'original_cohort':base.sha(PRIOR/'cohort_freeze.json'),
        'fetch_script':base.sha(Path(base.__file__))}


if __name__=='__main__':
    configure()
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','acquire'])
    {'prepare':quality.prepare,'acquire':quality.acquire}[p.parse_args().stage]()
