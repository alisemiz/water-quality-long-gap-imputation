"""Combine two availability-selected cohorts before any V21 final scoring."""
import hashlib
import json
import shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
REPORTS=ROOT/'data/interim/modeling/reports'
SOURCES=[REPORTS/'four_goal_stations_v21',REPORTS/'four_goal_stations_v21b']
OUT=REPORTS/'four_goal_stations_v21_combined'


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    data=(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
    if p.exists():assert p.read_bytes()==data
    else:p.write_bytes(data)


def run():
    cohorts=[read(s/'cohort_freeze.json') for s in SOURCES]
    plan={'script':sha(Path(__file__)),'sources':[sha(s/'cohort_freeze.json') for s in SOURCES],
          'scope':'Combine availability-only cohorts before V21 final inference. One station per HUC8.'}
    write(OUT/'plan.json',plan)
    windows=[];accepted=[];audit=[];ids=set();hucs=set()
    for source,c in zip(SOURCES,cohorts):
        for a in c['accepted']:
            sid=a['station'];h=a['huc12'][:8]
            assert sid not in ids and h not in hucs
            ids.add(sid);hucs.add(h);accepted.append(a)
        for w in c['windows']:
            path=source/'windows'/(w['id']+'.npz');assert sha(path)==w['sha256']
            target=OUT/'windows'/(w['id']+'.npz');target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert sha(target)==w['sha256']
            else:shutil.copyfile(path,target)
            windows.append(w)
        audit.extend(c['quality_audit'])
    regions=sorted({w['huc2'] for w in windows})
    write(OUT/'cohort_freeze.json',{'plan_sha256':sha(OUT/'plan.json'),'accepted':accepted,
        'windows':windows,'quality_audit':audit,'huc2_regions':regions,
        'target_statistics_used':False,'independence_certified':False,
        'meets_station_goal':len(ids)>=12 and len(regions)>=3})
    print('V21b combined',len(ids),'stations',len(regions),'regions')


if __name__=='__main__':run()
