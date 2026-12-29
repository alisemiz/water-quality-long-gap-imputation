"""Public hydro-network metadata and TRAIN weather acquisition for V2.1."""
import argparse
import csv
import io
import json
import math
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from research_acquisition_v2_1 import ROOT,OUT,RAW,PLAN,PREVIOUS,read,write,csvwrite,digest,relative,source_file

def haversine(lat,lon,other_lat,other_lon):
    a,b=map(math.radians,[lat,other_lat]);dl=math.radians(other_lon-lon)
    h=math.sin((b-a)/2)**2+math.cos(a)*math.cos(b)*math.sin(dl/2)**2
    return 6371*2*math.asin(min(1,math.sqrt(h)))


def network():
    plan=read(PLAN);candidate_ids=[r['station_id'] for r in plan['candidates']]
    known_ids=[p.name for p in (ROOT/'data/raw/usgs').glob('USGS-*')]
    role={r['station_id']:r['role'] for r in read(ROOT/'data/processed/multistation_v1/manifest.json')['stations']}
    for sid in known_ids:role.setdefault(sid,'prior_pilot_EDA')
    feature_rows=[];connections=[];requests=[];features={}
    for sid in sorted(set(candidate_ids+known_ids+['USGS-05586300'])):
        p=RAW/'network'/f'{sid}_feature.json';url=f'https://api.water.usgs.gov/nldi/linked-data/nwissite/{sid}?f=json'
        try:
            data=json.loads(source_file(url,p));values=data.get('features',[])
            if len(values)!=1:raise ValueError('Expected one registered feature')
            f=values[0]['properties'];features[sid]=f
            feature_rows.append({'station_id':sid,'status':'available','name':f.get('name'),
                'comid':f.get('comid'),'reachcode':f.get('reachcode'),'mainstem':f.get('mainstem'),
                'source':relative(p),'sha256':digest(p)})
        except Exception as exc:
            feature_rows.append({'station_id':sid,'status':'needs_verification','name':'','comid':'','reachcode':'','mainstem':'','source':url,'sha256':''})
        print('network feature',sid,feature_rows[-1]['status'],flush=True)
    # Explicitly bounded routes; a missing match is not global disconnection.
    for sid in candidate_ids+['USGS-05586300']:
        for mode in ['UT','DD']:
            url=f'https://api.water.usgs.gov/nldi/linked-data/nwissite/{sid}/navigation/{mode}/nwissite?f=json&distance=2000&excludeGeometry=true'
            p=RAW/'network'/f'{sid}_{mode}_2000km.json'
            try:
                data=json.loads(source_file(url,p));ids={f['properties'].get('identifier') for f in data.get('features',[])}
                for other in sorted(ids&set(candidate_ids+known_ids+['USGS-05586300'])-{sid}):
                    connections.append({'station_id':sid,'other_station_id':other,'direction':mode,'distance_limit_km':2000,
                        'other_role':role.get(other,'new_candidate'),'finding':'NLDI catchment-indexed route link; exact reach/measurement dependence still review',
                        'source':relative(p),'sha256':digest(p)})
                requests.append({'station_id':sid,'mode':mode,'status':'available','returned_features':len(ids),'source':relative(p),'sha256':digest(p)})
            except Exception as exc:
                requests.append({'station_id':sid,'mode':mode,'status':'needs_verification','returned_features':None,'source':url,'sha256':'','error':type(exc).__name__})
            print('network route',sid,mode,requests[-1]['status'],flush=True)
    csvwrite(OUT/'network_features.csv',feature_rows)
    csvwrite(OUT/'network_connections.csv',connections)
    write(OUT/'network_audit.json',{'status':'completed_bounded_network_audit','routes':requests,
        'same_mainstem_pairs':[{'station_id':a,'other_station_id':b,'mainstem':features[a].get('mainstem')} for a in candidate_ids for b in sorted(features) if a<b and features[a].get('mainstem') and features[a].get('mainstem')==features[b].get('mainstem')],
        'absence_of_bounded_link_proves_independence':False,'source_of_synchronous_events':'not evaluated here'})


def listing(prefix,label,maxkeys=1000):
    token=None;keys=[];page=0
    while True:
        page+=1
        params={'list-type':2,'prefix':prefix,'max-keys':maxkeys}
        if token:params['continuation-token']=token
        url='https://www.ncei.noaa.gov/oa/global-historical-climatology-network?'+urllib.parse.urlencode(params)
        body=source_file(url,RAW/'weather'/f'{label}_{page:03d}.xml');root=ET.fromstring(body)
        def texts(name):return [x.text for x in root.iter() if x.tag.split('}')[-1]==name]
        keys+=texts('Key')
        if texts('IsTruncated')!=['true']:break
        next_tokens=texts('NextContinuationToken')
        if not next_tokens or next_tokens[0]==token:raise ValueError('Listing pagination stalled')
        token=next_tokens[0]
        if page>20:raise ValueError('Weather listing budget exceeded')
    return keys


def weather_plan():
    keys=listing('hourly/access/by-year/2024/psv/GHCNh_US','listing_2024_US')
    available={k.split('/')[-1].removeprefix('GHCNh_').removesuffix('_2024.psv'):k for k in keys}
    rows=list(csv.DictReader((RAW/'weather/ghcnh-station-list.csv').open(encoding='utf-8')))
    matches=[]
    for station in read(PLAN)['train_context']:
        sid=station['station_id'];d=read(PREVIOUS/'source_checks'/f'{sid}_location.json')
        lon,lat=d['geometry']['coordinates'];near=[]
        for r in rows:
            if r['ISO_CODE']!='US' or r['GHCN_ID'] not in available:continue
            try:dist=haversine(lat,lon,float(r['LATITUDE']),float(r['LONGITUDE']))
            except ValueError:continue
            if dist<=100:near.append((dist,r['GHCN_ID'],r))
        near.sort(key=lambda x:(x[0],x[1]))
        for rank,(distance,gid,r) in enumerate(near[:3],1):
            # USGS altitude uses an explicit datum and commonly feet; no conversion
            # is asserted without the source unit being verified.
            matches.append({'station_id':sid,'rank':rank,'weather_station_id':gid,'weather_name':r['NAME'],
                'distance_km':round(distance,3),'weather_latitude':r['LATITUDE'],'weather_longitude':r['LONGITUDE'],
                'weather_elevation_m':r['ELEVATION'],'usgs_altitude_source':d['properties'].get('altitude'),
                'usgs_vertical_datum':d['properties'].get('vertical_datum'),'altitude_unit_verified':False,
                'year':2024,'source_key':available[gid],'catchment_representativeness':'needs_verification',
                'pressure_transfer_to_water_surface':'not_applied','historical_available_at':'unknown'})
    csvwrite(OUT/'weather_station_candidates.csv',matches)
    write(OUT/'weather_acquisition_plan.json',{'status':'frozen_before_weather_values','year':2024,
        'selection':'three nearest stations with actual 2024 PSV objects within100km of each TRAIN station; rank by geodesic distance only',
        'station_list_sha256':digest(RAW/'weather/ghcnh-station-list.csv'),'rows':matches,
        'not_a_catchment_rainfall_estimate':True,'data_distribution_not_used_in_station_selection':True})
    print('weather plan:',len(matches),'station links',flush=True)


def weather_fetch():
    plan=read(OUT/'weather_acquisition_plan.json');records=[]
    unique={r['weather_station_id']:r for r in plan['rows']}
    def one(gid,r):
        p=RAW/'weather/data'/f'{gid}_2024.psv';url='https://www.ncei.noaa.gov/oa/global-historical-climatology-network/'+r['source_key']
        try:
            source_file(url,p)
            return {'weather_station_id':gid,'status':'available','path':relative(p),'sha256':digest(p),'bytes':p.stat().st_size}
        except Exception as exc:return {'weather_station_id':gid,'status':'missing','url':url,'error':type(exc).__name__}
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut={pool.submit(one,g,r):g for g,r in unique.items()}
        for f in as_completed(fut):
            r=f.result();records.append(r);print('weather',r['weather_station_id'],r['status'],r.get('bytes'),flush=True)
    write(OUT/'weather_acquisition.json',{'records':sorted(records,key=lambda r:r['weather_station_id'])})


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['network','weather-plan','weather-fetch']);args=ap.parse_args()
    {'network':network,'weather-plan':weather_plan,'weather-fetch':weather_fetch}[args.stage]()
