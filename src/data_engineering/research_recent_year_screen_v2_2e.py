"""Predeclared 2025 availability screen for near-threshold stations."""
import argparse,csv,json,statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from research_acquisition_v2_1 import ROOT,RAW,OUT as OLDOUT,np,read,write,csvwrite,digest,date,flags,count_support
import research_station_expansion_v2_2 as e

OUT=ROOT/'data/interim/modeling/reports/next_research_recent_year_screen_v2_2e'
RAW2=ROOT/'data/raw/research_v2_2e'
PLAN=ROOT/'configs/data_engineering/research_recent_year_screen_v2_2e.json'
SOURCES=[('next_research_station_expansion_v2_2','research_v2_2'),('next_research_station_second_round_v2_2b','research_v2_2b'),('next_research_station_third_round_v2_2c','research_v2_2c')]

def prepare():
    selected=[]
    for report,raw in SOURCES:
        folder=ROOT/'data/interim/modeling/reports'/report
        rows=list(csv.DictReader((folder/'station_gate.csv').open()))
        metadata={r['station_id']:r for r in read(folder/'full_acquisition_plan.json')['accepted']}
        for row in rows:
            s=metadata[row['station_id']]
            if row['all_channels_source15']!='True' or not (11<=int(row['full5_18d'])<20):continue
            if s['years']!=[2022,2023,2024] or date(s['common_end'])<=date('2026-01-01T00:00:00Z'):continue
            if s['station_id'] in ['USGS-381142122015801','USGS-09070500','USGS-11510700']:continue
            selected.append({'station':s,'source_raw':raw,'base_18d':int(row['full5_18d']),
                             'base_gate_sha256':digest(folder/'station_gate.csv')})
    write(PLAN,{'version':'V2.2e','status':'frozen_before_2025_observation_fetch',
        'rule':'all V2.2 round candidates with source15 all5 in2022-24, 11..19 full5_18d packed, complete2025 metadata; exclude already extended 381142122015801/09070500/11510700',
        'selected':selected,'quality':'finite Approved unqualified correct units, no duplicate/no resampling',
        'candidate_values_policy':'sealed raw numerical observations, public time/quality/support only, no scores',
        'new_final_roles_assigned':False})
    print('Near-threshold2025',len(selected),flush=True)

def fetch():
    e.RAW2=RAW2;tasks=[]
    for entry in read(PLAN)['selected']:
        s=entry['station']
        for code in e.CODES:tasks.append((s,code,'2025-01-01T00:00:00Z','2026-01-01T00:00:00Z','2025','recent_extension'))
    results=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(e.fetch_job,*t) for t in tasks]
        for f in as_completed(futures):
            r=f.result();results.append(r);print('near2025',r['station_id'],r['code'],r['status'],flush=True)
    write(OUT/'acquisition.json',{'complete':sum(r['status']=='complete' for r in results),'total':len(tasks),'jobs':results},mutable=True)

def audit():
    acquisition=read(OUT/'acquisition.json')
    if acquisition['complete']!=acquisition['total']:raise ValueError('Incomplete 2025 acquisition')
    results=[];supports=[]
    for entry in read(PLAN)['selected']:
        s=entry['station'];sid=s['station_id'];start=date('2022-01-01T00:00:00Z');end=date('2026-01-01T00:00:00Z')
        n=int((end-start).total_seconds()/900);eligible=np.zeros((n,5),bool);cadences={}
        for ci,code in enumerate(e.CODES):
            seen=np.zeros(n,bool);duplicate=np.zeros(n,bool);times=[]
            for y in [2022,2023,2024,2025]:
                e.RAW2=ROOT/'data/raw'/entry['source_raw'] if y<2025 else RAW2
                for v,t in e.observations(sid,code,str(y)):
                    times.append(t);delta=(t-start).total_seconds()
                    if delta%900:continue
                    ix=int(delta//900)
                    if seen[ix]:duplicate[ix]=True
                    seen[ix]=True;eligible[ix,ci]=all(flags(v).values()) and v['unit_of_measure']==s['series'][code]['unit_of_measure']
            eligible[:,ci]&=~duplicate
            unique=sorted(set(times));deltas=[(b-a).total_seconds()/60 for a,b in zip(unique,unique[1:])]
            cadences[code]=statistics.median(deltas) if deltas else None
        rows=count_support(eligible);minimum=min(r['plus_7d_embargo_windows'] for r in rows)
        full18=next(r for r in rows if r['pattern']=='full_five_channel_blackout' and r['days']==18)['plus_7d_embargo_windows']
        results.append({'station_id':sid,'years':'2022,2023,2024,2025','source15_all5':all(v==15 for v in cadences.values()),
            'full5_18d_packed':full18,'minimum49_strata':minimum,'passes20_every_stratum':all(v==15 for v in cadences.values()) and minimum>=20,
            'numerical_target_statistics_computed':False,'new_final_certified':False,'cadences':json.dumps(cadences)})
        for r in rows:supports.append({'station_id':sid,**r})
        print('near2025 audit',sid,'18d',full18,'min',minimum,flush=True)
    csvwrite(OUT/'station_gate.csv',results);csvwrite(OUT/'block_support.csv',supports)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','fetch','audit']);a=p.parse_args()
    {'prepare':prepare,'fetch':fetch,'audit':audit}[a.stage]()
