"""Availability-only supplemental USGS discovery before V25 scoring."""
import argparse
import hashlib
import shutil
import urllib.parse
from collections import defaultdict
from pathlib import Path

import four_goal_discovery_v25 as v

ROOT, R = v.ROOT, v.R
SOURCE = R / 'four_goal_stations_v25'
OUT = R / 'four_goal_stations_v25d_supplement'
RAW = ROOT / 'data/raw/four_goal_stations_v25d'
CFG = ROOT / 'configs/data_engineering/four_goal_discovery_v25d.json'
read, sha, save = v.read, v.sha, v.save


def bindings():
    return {'script': sha(Path(__file__)), 'config': sha(CFG),
            'source_script': sha(Path(v.__file__)), 'source_plan': sha(SOURCE / 'plan.json'),
            'source_cohort': sha(SOURCE / 'cohort_freeze.json'),
            'source_candidates': sha(SOURCE / 'candidate_freeze.json')}


def rank(s):
    return hashlib.sha256(f"{read(CFG)['seed']}|{s}".encode()).digest()


def checked():
    p = read(OUT / 'plan.json')
    assert p['bindings'] == bindings()
    return p


def prepare():
    cfg = read(CFG)
    old = read(SOURCE / 'plan.json')
    candidates = read(SOURCE / 'candidate_freeze.json')['candidates']
    excluded = set(old['excluded_ids']) | {r['station_id'] for r in old['candidates']}
    hucs = set(old['excluded_huc8']) | {r['huc12'][:8] for r in candidates}
    v.d.base.RAW = RAW
    v.d.acquisition.CFG = CFG
    pages, by = [], defaultdict(list)
    endpoint = 'https://api.waterdata.usgs.gov/ogcapi/v1/collections/combined-metadata/items'
    fields = ('id,monitoring_location_id,parameter_code,unit_of_measure,begin,end,computation_identifier,'
              'data_type,sublocation_identifier,hydrologic_unit_code,state_name,country_name,primary')
    for state in cfg['states']:
        for code in v.d.base.CODES:
            params = {'parameter_code': code, 'state_name': state, 'computation_identifier': 'Instantaneous',
                      'data_type': 'Continuous values', 'limit': 5000, 'f': 'json', 'properties': fields}
            url = endpoint + '?' + urllib.parse.urlencode(params)
            for page in range(cfg['maximum_metadata_pages']):
                if not url:
                    break
                data, receipt = v.d.base.fetch(url, f'metadata/{state}/{code}/page_{page:03d}')
                pages.append({'state': state, 'code': code, 'page': page, 'sha256': receipt['sha256']})
                for feature in data.get('features', []):
                    p = feature['properties']
                    sid, h = p.get('monitoring_location_id'), p.get('hydrologic_unit_code') or ''
                    if (p.get('state_name') != state or p.get('country_name') != 'United States of America'
                        or not sid or not sid.startswith('USGS-') or sid in excluded or len(h) < 8 or h[:8] in hucs
                        or p.get('parameter_code') != code or p.get('unit_of_measure') not in v.d.base.UNITS[code]
                        or not p.get('begin') or not p.get('end')):
                        continue
                    by[sid].append(dict(p, computation_period_identifier='Points'))
                url = next((l['href'] for l in data.get('links', []) if l.get('rel') == 'next'), None)
            if url:
                raise RuntimeError(f'Metadata pagination limit for {state} {code}')
        print('V25d metadata', state, flush=True)
    regions = defaultdict(list)
    for sid, ps in by.items():
        if v.d.acquisition.select_series({'features': [{'properties': p} for p in ps]}):
            p = ps[0]
            row = {'station_id': sid, 'state': p['state_name'], 'huc12': p['hydrologic_unit_code']}
            regions[row['huc12'][:2]].append(row)
    for rows in regions.values():
        rows.sort(key=lambda r: rank(r['station_id']))
    chosen, used = [], set(hucs)
    while len(chosen) < cfg['maximum_candidates'] and any(regions.values()):
        for region in sorted(regions):
            while regions[region]:
                row = regions[region].pop(0)
                h = row['huc12'][:8]
                if h in used:
                    continue
                chosen.append(row)
                used.add(h)
                break
            if len(chosen) >= cfg['maximum_candidates']:
                break
    save(OUT / 'plan.json', {'bindings': bindings(), 'pages': pages, 'candidates': chosen,
        'excluded_stations': sorted(excluded), 'excluded_ids': sorted(excluded), 'excluded_huc8': sorted(hucs),
        'target_statistics_used': False, 'scope': 'Supplement based on metadata, network and availability only.'})
    print('V25d metadata candidates', len(chosen), flush=True)


def configure():
    v.OUT, v.RAW, v.CFG = OUT, RAW, CFG
    v.bindings, v.rank, v.checked = bindings, rank, checked


def combine():
    p = checked()
    c = read(OUT / 'cohort_freeze.json')
    first = read(SOURCE / 'cohort_freeze.json')
    fc = read(OUT / 'candidate_freeze.json')
    sf = read(SOURCE / 'candidate_freeze.json')
    dest = R / 'four_goal_stations_v25d'
    assert not {r['station'] for r in first['accepted']} & {r['station'] for r in c['accepted']}
    windows = first['windows'] + c['windows']
    for w in windows:
        root = SOURCE if w in first['windows'] else OUT
        src = root / 'windows' / (w['id'] + '.npz')
        assert sha(src) == w['sha256']
        target = dest / 'windows' / src.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert sha(target) == w['sha256']
        else:
            shutil.copyfile(src, target)
    save(dest / 'candidate_freeze.json', {'candidates': sf['candidates'] + fc['candidates'],
         'sources': [sha(SOURCE / 'candidate_freeze.json'), sha(OUT / 'candidate_freeze.json')]})
    accepted = first['accepted'] + c['accepted']
    regions = sorted({r['huc12'][:2] for r in accepted})
    save(dest / 'cohort_freeze.json', {'plan': sha(dest / 'candidate_freeze.json'), 'accepted': accepted,
        'windows': windows, 'huc2_regions': regions, 'target_statistics_used': False,
        'independence_certified': False, 'sources': [sha(SOURCE / 'cohort_freeze.json'), sha(OUT / 'cohort_freeze.json')],
        'supplement_plan': sha(OUT / 'plan.json'),
        'meets_station_goal': len(accepted) >= read(CFG)['minimum_stations_goal'] and
                              len(regions) >= read(CFG)['minimum_huc2_goal']})
    print('V25 combined', len(accepted), 'stations', len(regions), 'regions', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'screen', 'freeze', 'acquire', 'combine'])
    stage = parser.parse_args().stage
    if stage == 'prepare':
        prepare()
    elif stage == 'combine':
        combine()
    else:
        configure()
        {'screen': v.screen, 'freeze': v.freeze, 'acquire': v.acquire}[stage]()
