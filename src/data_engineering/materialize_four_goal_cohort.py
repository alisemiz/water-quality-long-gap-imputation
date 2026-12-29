"""Copy hash-verified windows into the combined V14f cohort directory."""
import hashlib
import json
import shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'data/interim/modeling/reports'
DEST=BASE/'four_goal_stations_v14f'
SOURCES=[BASE/'four_goal_stations_v14f',BASE/'four_goal_stations_v14d',BASE/'four_goal_stations_v14']


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def run():
    cohort=json.loads((DEST/'cohort_freeze.json').read_text(encoding='utf-8'))
    for w in cohort['windows']:
        target=DEST/'windows'/(w['id']+'.npz')
        if target.exists():
            assert sha(target)==w['sha256'];continue
        source=next((p/'windows'/(w['id']+'.npz') for p in SOURCES
                     if (p/'windows'/(w['id']+'.npz')).exists()),None)
        assert source and sha(source)==w['sha256'],w['id']
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target);assert sha(target)==w['sha256']
    print('Materialized',len(cohort['windows']),'verified windows')


if __name__=='__main__':run()
