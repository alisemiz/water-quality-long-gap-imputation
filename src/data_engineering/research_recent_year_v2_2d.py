"""Prospective full-2025 availability extension for Colorado candidate."""
import argparse,csv,json,statistics
from collections import Counter
from datetime import timedelta
import research_station_expansion_v2_2 as e
from research_acquisition_v2_1 import np,count_support,flags,date

OUT=e.ROOT/'data/interim/modeling/reports/next_research_recent_year_v2_2d'
RAW=e.ROOT/'data/raw/research_v2_2d'
PLAN=e.ROOT/'configs/data_engineering/research_recent_year_v2_2d.json'
SRC=e.ROOT/'data/interim/modeling/reports/next_research_station_third_round_v2_2c'
SRC_RAW=e.ROOT/'data/raw/research_v2_2c'

def prepare():
    rows=list(csv.DictReader((SRC/'station_gate.csv').open()))
    allowed={r['station_id'] for r in rows if int(r['full5_18d'])>=15 and r['all_channels_source15']=='True'}
    candidates=[s for s in e.read(SRC/'full_acquisition_plan.json')['accepted'] if s['station_id'] in allowed
                and s['years'][-1]==2024 and date(s['common_end'])>date('2026-01-01T00:00:00Z')]
    # A geographically separate Colorado HUC4 is needed; eligibility selection only.
    inventory={r['station_id']:r for r in csv.DictReader((e.PREVIOUS/'station_metadata_inventory.csv').open())}
    candidates=[s for s in candidates if inventory[s['station_id']]['state']=='Colorado']
    e.write(PLAN,{'version':'V2.2d','status':'frozen_before_2025_observations',
        'rule':'from V2.2c candidates, Colorado, 2022-24 source15 in all5, >=15 embargo-packed 18d full-five windows, complete2025 inside common metadata interval; add exactly calendar2025',
        'base_gate_sha256':e.digest(SRC/'station_gate.csv'),'selected':candidates,
        'quality':'finite Approved unqualified matching unit, duplicate exclusion, no resampling',
        'target_values_policy':'sealed raw only, public availability/count flags; no magnitude statistics or scores',
        'new_final_role_assigned':False})
    print('2025 extension selected',len(candidates),[s['station_id'] for s in candidates],flush=True)

def fetch():
    e.RAW2=RAW
    tasks=[(s,c,'2025-01-01T00:00:00Z','2026-01-01T00:00:00Z','2025','recent_extension') for s in e.read(PLAN)['selected'] for c in e.CODES]
    from concurrent.futures import ThreadPoolExecutor,as_completed
    results=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        fs=[pool.submit(e.fetch_job,*t) for t in tasks]
        for f in as_completed(fs):
            r=f.result();results.append(r);print('2025',r['station_id'],r['code'],r['status'],flush=True)
    e.write(OUT/'acquisition.json',{'complete':sum(r['status']=='complete' for r in results),'total':len(tasks),'jobs':results},mutable=True)

def audit():
    if e.read(OUT/'acquisition.json')['complete']!=e.read(OUT/'acquisition.json')['total']:raise ValueError('Incomplete 2025 source')
    plan=e.read(PLAN);results=[];supports=[]
    for s in plan['selected']:
        sid=s['station_id'];start=date('2022-01-01T00:00:00Z');end=date('2026-01-01T00:00:00Z')
        n=int((end-start).total_seconds()/900);eligible=np.zeros((n,5),bool);cadences={}
        for ci,code in enumerate(e.CODES):
            seen=np.zeros(n,bool);dups=np.zeros(n,bool);times=[]
            for y in [2022,2023,2024,2025]:
                e.RAW2=SRC_RAW if y<2025 else RAW
                for v,t in e.observations(sid,code,str(y)):
                    times.append(t);delta=(t-start).total_seconds()
                    if delta%900:continue
                    ix=int(delta//900)
                    if seen[ix]:dups[ix]=True
                    seen[ix]=True;eligible[ix,ci]=all(flags(v).values()) and v['unit_of_measure']==s['series'][code]['unit_of_measure']
            eligible[:,ci]&=~dups
            unique=sorted(set(times));deltas=[(b-a).total_seconds()/60 for a,b in zip(unique,unique[1:])]
            cadences[code]=statistics.median(deltas) if deltas else None
        rows=count_support(eligible);minimum=min(r['plus_7d_embargo_windows'] for r in rows)
        full18=next(r for r in rows if r['pattern']=='full_five_channel_blackout' and r['days']==18)['plus_7d_embargo_windows']
        results.append({'station_id':sid,'years':'2022,2023,2024,2025','source15_all5':all(x==15 for x in cadences.values()),
            'full5_18d_packed':full18,'minimum49_strata':minimum,'passes20_every_stratum':all(x==15 for x in cadences.values()) and minimum>=20,
            'new_final_certified':False,'numeric_target_statistics_computed':False,'cadences':json.dumps(cadences)})
        for r in rows:supports.append({'station_id':sid,**r})
        print('2025 audit',sid,'18d',full18,'minimum',minimum,flush=True)
    e.csvwrite(OUT/'station_gate.csv',results);e.csvwrite(OUT/'block_support.csv',supports)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','fetch','audit']);a=p.parse_args()
    {'prepare':prepare,'fetch':fetch,'audit':audit}[a.stage]()
