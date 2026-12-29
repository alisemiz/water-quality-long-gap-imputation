"""Station-balanced, constrained shrinkage of four frozen experts."""
import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import partial_context_distribution_v7 as v7
import oxygen_transfer_distribution_v8 as v8

ROOT = v7.ROOT
CFG = ROOT / 'configs/modeling/oxygen_shrinkage_hybrid_v11.json'
OUT = ROOT / 'data/interim/modeling/reports/oxygen_shrinkage_hybrid_v11'
FLOOR_CHANNEL = 2


def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def save(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    b = (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n').encode()
    if p.exists() and p.read_bytes() != b: raise FileExistsError(p)
    if not p.exists(): p.write_bytes(b)


def bindings():
    v7.verify(); v8.frozen()
    return {'config': sha(CFG), 'script': sha(__file__), 'v7_manifest': sha(v7.OUT/'manifest.json'),
            'v7_forecasts': sha(v7.OUT/'forecast_hashes.json'), 'v8_manifest': sha(v8.OUT/'manifest.json'),
            'v8_forecasts': sha(v8.OUT/'forecast_hashes.json'), 'v8_calibration': sha(v8.OUT/'calibration.json'),
            'bundle': sha(v7.v5.v4.v3.BUNDLE/'bundle_manifest.json')}


def rules(cfg):
    weights = [('uniform', [.25]*4)]
    for i in range(4):
        w = [.2]*4; w[i] = .4; weights.append((f'single_{i}', w))
    for i, j in itertools.combinations(range(4), 2):
        w = [.15]*4; w[i] = w[j] = .35; weights.append((f'pair_{i}_{j}', w))
    result = [{'id': 'interpolation', 'alpha': 0., 'weights': [.25]*4}]
    result += [{'id': f'{name}_{a:g}', 'alpha': a, 'weights': w} for name, w in weights for a in cfg['alphas']]
    assert all(min(r['weights']) > 0 and np.isclose(sum(r['weights']), 1) for r in result)
    return result


def predict(g, rule, floor):
    mix = np.asarray(rule['weights']) @ g['experts']
    return np.maximum(g['anchor'] + rule['alpha']*(mix-g['anchor']), floor)


def metrics(p, y):
    return {'nmae': float(np.abs(p-y).mean()), 'peak_error': float(abs(p.max()-y.max())),
            'dip_error': float(abs(p.min()-y.min())), 'variance_error': float(abs(p.var()-y.var()))}


def old_groups(cfg):
    assert cfg['expert_order'] == v7.v5.KINDS
    m = v7.verify(); old, centers, scales = v7.load(read(v7.CFG), m)
    v8.frozen(); m8 = read(v8.OUT/'manifest.json'); h8 = read(v8.OUT/'forecast_hashes.json')
    assert h8['calibration_sha256'] == sha(v8.OUT/'calibration.json')
    ch = cfg['target_channel']; groups = []
    for w in m['windows']:
        for frac in cfg['fractions']:
            for pat in cfg['patterns']:
                r = old[(w['station'], ch, frac, pat)]
                groups.append({**r, 'station': w['station'], 'window': w['id'], 'fraction': frac, 'pattern': pat})
    for w in m8['windows']:
        path = v8.OUT/'windows'/(w['id']+'.npz'); assert sha(path) == w['sha256']
        with np.load(path, allow_pickle=False) as f: z = (f['values']-centers)/scales
        for frac in cfg['fractions']:
            for pat in cfg['patterns']:
                name = f'forecasts/{w["id"]}_{frac:.1f}_{pat}.npz'
                assert sha(v8.OUT/name) == h8['files'][name]
                with np.load(v8.OUT/name, allow_pickle=False) as f: r = {k: f[k] for k in f.files}
                assert np.allclose(r['target'], z[r['time'], ch])
                groups.append({**r, 'station': w['station'], 'window': w['id'], 'fraction': frac, 'pattern': pat})
    keys = [(g['station'], g['window'], g['fraction'], g['pattern']) for g in groups]
    assert len(keys) == len(set(keys))
    return groups, float(-centers[ch]/scales[ch])


def prepare(cfg):
    groups, _ = old_groups(cfg); stations = sorted({g['station'] for g in groups})
    save(OUT/'manifest.json', {'bindings': bindings(), 'stations': stations, 'groups': len(groups),
        'rules': rules(cfg), 'fit_sources': ['V7', 'V8'], 'v10d_used_for_fit': False, 'independent_final': False})
    print('Prepared', len(stations), 'development stations', flush=True)


def verify():
    m = read(OUT/'manifest.json'); assert m['bindings'] == bindings()
    return m


def station_table(groups, candidates, floor):
    table = {}
    for station in sorted({g['station'] for g in groups}):
        gs = [g for g in groups if g['station'] == station and g['pattern'] == 'target_only']
        assert gs
        table[station] = {}
        for rule in candidates:
            vals = [metrics(predict(g, rule, floor), g['target']) for g in gs]
            table[station][rule['id']] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
    return table


def choose(table, stations, candidates, cfg):
    def avg(rule, field):
        return float(np.mean([table[s][rule['id']][field] for s in stations]))
    base = candidates[0]
    bp, bd, bv = (avg(base, k) for k in ('peak_error', 'dip_error', 'variance_error'))
    feasible = [r for r in candidates if avg(r, 'peak_error') <= bp + cfg['peak_dip_tolerance']
        and avg(r, 'dip_error') <= bd + cfg['peak_dip_tolerance']
        and avg(r, 'variance_error') <= bv + cfg['variance_tolerance']]
    def key(r):
        return (avg(r, 'nmae'), r['alpha'], float(np.sum((np.array(r['weights'])-.25)**2)), r['id'])
    chosen = min(feasible, key=key)
    return chosen, {'feasible_count': len(feasible), 'nmae': avg(chosen, 'nmae'),
                    'interpolation_nmae': avg(base, 'nmae')}


def calibrate(cfg):
    m = verify(); groups, floor = old_groups(cfg); candidates = m['rules']
    table = station_table(groups, candidates, floor); folds = []
    for held in m['stations']:
        train = [s for s in m['stations'] if s != held]
        selected, info = choose(table, train, candidates, cfg)
        folds.append({'heldout': held, 'training_stations': train, 'rule': selected, **info})
    final, info = choose(table, m['stations'], candidates, cfg)
    save(OUT/'calibration.json', {'manifest_sha256': sha(OUT/'manifest.json'), 'station_metrics': table,
        'folds': folds, 'final_rule': final, 'final_fit_summary': info, 'v10d_used_for_fit': False})
    print('Frozen development rule', final, flush=True)


def summary(rows):
    result = []
    for pattern in sorted({r['pattern'] for r in rows}):
        for method in sorted({r['method'] for r in rows}):
            subset = [r for r in rows if r['pattern'] == pattern and r['method'] == method]
            stations = sorted({r['station'] for r in subset})
            vals = {s: {k: float(np.mean([r[k] for r in subset if r['station'] == s]))
                        for k in ('nmae', 'peak_error', 'dip_error', 'variance_error')} for s in stations}
            result.append({'pattern': pattern, 'method': method, 'stations': vals,
                           **{k: float(np.mean([v[k] for v in vals.values()])) for k in next(iter(vals.values()))}})
    return result


def evaluate(cfg):
    m = verify(); cal = read(OUT/'calibration.json')
    assert cal['manifest_sha256'] == sha(OUT/'manifest.json')
    groups, floor = old_groups(cfg); rows = []
    folds = {f['heldout']: f for f in cal['folds']}
    for g in groups:
        fold = folds[g['station']]; assert g['station'] not in fold['training_stations']
        methods = {'interpolation': m['rules'][0], 'equal_four': {'alpha': 1., 'weights': [.25]*4},
                   'nested_shrinkage': fold['rule']}
        for name, rule in methods.items():
            rows.append({k: g[k] for k in ('station', 'window', 'fraction', 'pattern')} |
                        {'method': name, 'rule_id': rule.get('id', 'equal_four')} |
                        metrics(predict(g, rule, floor), g['target']))
    save(OUT/'scores.json', {'calibration_sha256': sha(OUT/'calibration.json'), 'rows': rows,
         'summary': summary(rows), 'scope': 'Nested station holdout on previously exposed V7/V8 development data.'})
    print('Nested evaluation rows', len(rows), flush=True)


def diagnose(cfg):
    m = verify(); cal = read(OUT/'calibration.json')
    assert cal['manifest_sha256'] == sha(OUT/'manifest.json') and cal['v10d_used_for_fit'] is False
    source = ROOT/'data/interim/modeling/reports/independent_oxygen_validation_v10d'
    sm = read(source/'manifest.json'); h = read(source/'forecast_hashes.json')
    assert h['manifest_sha256'] == sha(source/'manifest.json')
    _, centers, scales = v7.environment(); floor = float(-centers[2]/scales[2]); rows = []
    methods = {'interpolation': m['rules'][0], 'equal_four': {'alpha': 1., 'weights': [.25]*4},
               'frozen_v11': cal['final_rule']}
    for w in sm['windows']:
        for frac in cfg['fractions']:
            for pat in cfg['patterns']:
                name = f'forecasts/{w["id"]}_{frac:.1f}_{pat}.npz'; assert sha(source/name) == h['files'][name]
                with np.load(source/name, allow_pickle=False) as f: g = {k: f[k] for k in f.files}
                for method, rule in methods.items():
                    rows.append({'station': w['station'], 'window': w['id'], 'fraction': frac, 'pattern': pat,
                                 'method': method, 'exposure': w['exposure'],
                                 **metrics(predict(g, rule, floor), g['target'])})
    save(OUT/'v10d_retrospective.json', {'calibration_sha256': sha(OUT/'calibration.json'),
         'source_forecasts_sha256': sha(source/'forecast_hashes.json'), 'rows': rows, 'summary': summary(rows),
         'scope': 'Post hoc diagnostic on already seen V10d. No independent validation or tuning.'})
    print('Retrospective diagnostic rows', len(rows), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare', 'calibrate', 'evaluate', 'diagnose'])
    stage = p.parse_args().stage
    {'prepare': prepare, 'calibrate': calibrate, 'evaluate': evaluate, 'diagnose': diagnose}[stage](read(CFG))
