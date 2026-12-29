"""Pre-score V10c candidate extension using only the archived inventory."""
import argparse
import csv
from collections import Counter, defaultdict

import independent_basins_v10c as base
import independent_basins_v10c_recovery as recovery

ORIGINAL = base.OUT
base.OUT = ORIGINAL.with_name('independent_basins_v10c_extended')


def prepare():
    original = base.read(ORIGINAL / 'plan.json')
    cfg = base.read(base.CFG); inventory = base.ROOT / cfg['source']
    rows = list(csv.DictReader(inventory.open(encoding='utf-8-sig')))
    excluded = set(original['known_stations']) | {r['station_id'] for r in original['candidates']}
    for path in (base.ROOT / 'configs/data_engineering').glob('research*.json'):
        data = base.read(path)
        excluded.update(r.get('station_id', r.get('id')) for k in ('stations', 'candidates')
                        for r in data.get(k, []) if isinstance(r, dict))
    used = {r['huc12'][:8] for r in original['candidates']}
    hucs = set(original['excluded_huc4']); regions = defaultdict(list)
    for r in sorted(rows, key=lambda q: (-float(q['metadata_common_days_upper_bound'] or 0), q['station_id'])):
        h = r['huc12']
        if (r['station_id'] in excluded or r['state'] == 'California' or r['prior_raw_archive_or_pilot'] != 'False'
            or r['same_huc4_as_known_station'] != 'False' or len(h) < 8 or h[:4] in hucs
            or h[:8] in used or float(r['metadata_common_days_upper_bound'] or 0) < 1095):
            continue
        regions[h[:2]].append(r)
    extra, counts = [], Counter()
    while len(extra) < 24:
        changed = False
        for region in sorted(regions, key=lambda k: (counts[k], k)):
            option = next((r for r in regions[region] if r['huc12'][:8] not in used), None)
            if option is None: continue
            used.add(option['huc12'][:8]); counts[region] += 1; changed = True
            extra.append({k: option[k] for k in ('station_id', 'state', 'huc12', 'metadata_common_days_upper_bound')})
            if len(extra) == 24: break
        if not changed: break
    base.write(base.OUT / 'plan.json', {**original, 'candidates': original['candidates'] + extra,
        'extension_script_sha256': base.sha(__file__), 'original_plan_sha256': base.sha(ORIGINAL / 'plan.json'),
        'extension_rule': 'Up to 24 new HUC8s, round-robin by HUC2 then metadata duration; no model scores used.'})
    print('Extended candidate pool', len(original['candidates']) + len(extra), flush=True)


def check():
    p = base.plan()
    assert p['extension_script_sha256'] == base.sha(__file__)
    assert p['original_plan_sha256'] == base.sha(ORIGINAL / 'plan.json')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare', 'screen', 'amend', 'acquire'])
    stage = p.parse_args().stage
    if stage == 'prepare': prepare()
    else:
        check()
        if stage == 'screen': base.screen()
        elif stage == 'amend': base.write(base.OUT / 'acquisition_amendment.json', recovery.amendment())
        else: recovery.acquire()
