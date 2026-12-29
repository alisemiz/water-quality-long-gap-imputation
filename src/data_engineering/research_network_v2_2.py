"""Bounded NLDI routing audit for historical extension candidates."""
import csv
import json
from research_acquisition_v2_1 import ROOT,read,write,csvwrite,digest,relative,source_file
from research_station_expansion_v2_2 import OUT,RAW2

def run():
    selected=read(OUT/'historical_extension_plan.json')['selected'];ids=[s['station_id'] for s in selected]
    prior=set(read(ROOT/'data/interim/modeling/reports/next_research_data_audit_v2_1/exposure_scope_audit.json')['prior_raw_station_ids'])
    old={r['station_id'] for r in read(ROOT/'configs/data_engineering/research_acquisition_protocol_v2_1.json')['candidates']}
    search_rounds=set()
    for name in ['research_station_expansion_v2_2.json','research_station_second_round_v2_2b.json','research_station_third_round_v2_2c.json']:
        search_rounds|={r['station_id'] for r in read(ROOT/'configs/data_engineering'/name)['stations']}
    known=prior|old|search_rounds|set(ids)|{'USGS-05586300'}
    results=[];features=[];routes=[]
    for sid in ids:
        url=f'https://api.water.usgs.gov/nldi/linked-data/nwissite/{sid}?f=json'
        p=RAW2/'network'/f'{sid}_feature.json'
        try:
            d=json.loads(source_file(url,p));f=d['features'][0]['properties']
            features.append({'station_id':sid,'status':'available','comid':f.get('comid'),'mainstem':f.get('mainstem'),'source_sha256':digest(p)})
        except Exception as exc:features.append({'station_id':sid,'status':type(exc).__name__,'comid':'','mainstem':'','source_sha256':''})
        for mode in ['UT','DD']:
            url=f'https://api.water.usgs.gov/nldi/linked-data/nwissite/{sid}/navigation/{mode}/nwissite?f=json&distance=2000&excludeGeometry=true'
            p=RAW2/'network'/f'{sid}_{mode}_2000km.json'
            try:
                d=json.loads(source_file(url,p));found={f['properties'].get('identifier') for f in d.get('features',[])}
                routes.append({'station_id':sid,'mode':mode,'status':'available','features_returned':len(found),'source':relative(p),'sha256':digest(p)})
                for other in sorted((found&known)-{sid}):
                    results.append({'station_id':sid,'other_station_id':other,'direction':mode,
                        'other_role':'prior_raw' if other in prior else 'V2.1_candidate' if other in old else 'V2.2_candidate',
                        'finding':'bounded NLDI catchment-indexed route link; exact stream/episode dependence needs review',
                        'source_sha256':digest(p)})
            except Exception as exc:routes.append({'station_id':sid,'mode':mode,'status':type(exc).__name__,'features_returned':'','source':url,'sha256':''})
            print('network',sid,mode,routes[-1]['status'],flush=True)
    csvwrite(OUT/'network_features.csv',features);csvwrite(OUT/'network_routes.csv',routes)
    if results:csvwrite(OUT/'network_connections.csv',results)
    write(OUT/'network_summary.json',{'candidates':ids,'previously_exposed_station_links':sum(r['other_role']=='prior_raw' for r in results),
          'candidate_links':sum(r['other_role']!='prior_raw' for r in results),'bounded_absence_proves_independence':False,
          'routes_all_available':all(r['status']=='available' for r in routes),'new_final_certified':0})

if __name__=='__main__':run()
