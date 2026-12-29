"""Joint point/event calibration of frozen oxygen experts on V7/V8 only."""
import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import oxygen_shrinkage_hybrid_v11 as old
from verify_hybrid_development_v3 import longest_run

ROOT = old.ROOT
CFG = ROOT / 'configs/modeling/oxygen_event_joint_v12.json'
OUT = ROOT / 'data/interim/modeling/reports/oxygen_event_joint_v12'
read, save, sha = old.read, old.save, old.sha
FIELDS = ('nmae', 'peak_error', 'dip_error', 'std_error', 'peak_time_fraction',
          'dip_time_fraction', 'high_duration_fraction', 'low_duration_fraction')


def bindings():
    return {'config': sha(CFG), 'script': sha(__file__), 'v11_script': sha(old.__file__),
            'v11_calibration': sha(old.OUT/'calibration.json'), 'development': old.bindings()}


def prepare(cfg):
    groups, floor = old.old_groups(read(old.CFG)); stations = sorted({g['station'] for g in groups})
    assert cfg['target_channel'] == 2 and len(stations) >= 5
    save(OUT/'manifest.json', {'bindings': bindings(), 'stations': stations, 'groups': len(groups),
         'floor': floor, 'fit_pattern': 'target_only', 'v10d_used': False,
         'scope': 'Previously exposed V7/V8 development stations; no independent final.'})
    print('V12 protocol frozen', len(stations), 'stations', flush=True)


def verify():
    m = read(OUT/'manifest.json'); assert m['bindings'] == bindings()
    return m


def thresholds(groups, stations):
    gs = [g for g in groups if g['station'] in stations and g['pattern'] == 'target_only' and g['fraction'] == .6]
    count = Counter(g['station'] for g in gs)
    values = np.concatenate([g['target'] for g in gs])
    weights = np.concatenate([np.full(len(g['target']), 1/(len(stations)*count[g['station']]*len(g['target']))) for g in gs])
    order = np.argsort(values, kind='stable'); values, weights = values[order], weights[order]
    return np.interp([.1, .9], np.cumsum(weights)-weights/2, values).tolist()


def batches(groups, stations, cfg):
    gs = [g for g in groups if g['station'] in stations and g['pattern'] == 'target_only']
    count = Counter(g['station'] for g in gs)
    result = []
    for frac in cfg['fractions']:
        rows = [g for g in gs if g['fraction'] == frac]
        def tensor(a): return torch.as_tensor(np.asarray(a), dtype=torch.float64)
        result.append((tensor([g['experts'] for g in rows]), tensor([g['anchor'] for g in rows]),
                       tensor([g['target'] for g in rows]),
                       tensor([1/(len(stations)*count[g['station']]) for g in rows])))
    return result


def soft_metrics(p, y, lo, hi, cfg):
    time = torch.linspace(0, 1, p.shape[-1], dtype=p.dtype)
    temp = cfg['soft_time_temperature']; dur = cfg['soft_duration_temperature']
    def soft_time(x, sign): return (torch.softmax(sign*x/temp, dim=-1)*time).sum(dim=-1)
    def duration(x, threshold, sign): return torch.sigmoid(sign*(x-threshold)/dur).mean(dim=-1)
    return {'nmae': (p-y).abs().mean(dim=-1), 'peak_error': (p.amax(dim=-1)-y.amax(dim=-1)).abs(),
            'dip_error': (p.amin(dim=-1)-y.amin(dim=-1)).abs(),
            'std_error': (p.std(dim=-1, unbiased=False)-y.std(dim=-1, unbiased=False)).abs(),
            'peak_time_fraction': (soft_time(p, 1)-soft_time(y, 1)).abs(),
            'dip_time_fraction': (soft_time(p, -1)-soft_time(y, -1)).abs(),
            'high_duration_fraction': (duration(p, hi, 1)-duration(y, hi, 1)).abs(),
            'low_duration_fraction': (duration(p, lo, -1)-duration(y, lo, -1)).abs()}


def fit(groups, stations, floor, cfg, mode):
    lo, hi = thresholds(groups, stations); data = batches(groups, stations, cfg)
    logits = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    alpha_logit = torch.tensor(math.log(cfg['initial_alpha']/(1-cfg['initial_alpha'])),
                               dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([logits, alpha_logit], lr=cfg['learning_rate'])
    trace = []; minimum = cfg['minimum_expert_weight']
    def parameters():
        return minimum + (1-4*minimum)*torch.softmax(logits, dim=0), torch.sigmoid(alpha_logit)
    def objective():
        w, alpha = parameters(); total = torch.zeros((), dtype=torch.float64)
        for x, a, y, sw in data:
            p = torch.clamp(a + alpha*(torch.einsum('k,nkt->nt', w, x)-a), min=floor)
            if mode == 'point_only': loss = (p-y).abs().mean(dim=-1)
            else:
                terms = soft_metrics(p, y, lo, hi, cfg)
                loss = sum(cfg['loss_weights'][k]*terms[k] for k in FIELDS)
            total = total + (sw*loss).sum()
        return total + cfg['regularization']*((w-.25).square().sum()+alpha.square())
    for step in range(cfg['steps']):
        optimizer.zero_grad(); loss = objective(); loss.backward(); optimizer.step()
        if step % 25 == 0: trace.append([step, float(loss.detach())])
    with torch.no_grad():
        w, alpha = parameters(); trace.append([cfg['steps'], float(objective())])
    return {'weights': w.detach().tolist(), 'alpha': float(alpha.detach()), 'thresholds': [lo, hi],
            'training_stations': sorted(stations), 'trace': trace}


def train(cfg):
    m = verify(); groups, floor = old.old_groups(read(old.CFG))
    torch.set_num_threads(1); torch.manual_seed(cfg['seed']); torch.use_deterministic_algorithms(True)
    folds = []
    for held in m['stations']:
        stations = [s for s in m['stations'] if s != held]
        models = {mode: fit(groups, stations, floor, cfg, mode) for mode in ('point_only', 'joint')}
        folds.append({'heldout': held, 'models': models})
        print('Trained fold', held, flush=True)
    full = {mode: fit(groups, m['stations'], floor, cfg, mode) for mode in ('point_only', 'joint')}
    save(OUT/'calibration.json', {'manifest_sha256': sha(OUT/'manifest.json'), 'folds': folds,
         'full_development_models': full, 'v10d_used': False})
    print('V12 calibration frozen', flush=True)


def hard_metrics(p, y, lo, hi, cfg):
    n = len(y); denom = max(n-1, 1)
    result = {'nmae': float(np.abs(p-y).mean()), 'peak_error': float(abs(p.max()-y.max())),
        'dip_error': float(abs(p.min()-y.min())), 'std_error': float(abs(p.std()-y.std())),
        'variance_error': float(abs(p.var()-y.var())),
        'peak_time_fraction': float(abs(int(p.argmax())-int(y.argmax()))/denom),
        'dip_time_fraction': float(abs(int(p.argmin())-int(y.argmin()))/denom),
        'high_duration_fraction': float(abs(longest_run(p > hi)-longest_run(y > hi))/n),
        'low_duration_fraction': float(abs(longest_run(p < lo)-longest_run(y < lo))/n)}
    result['joint_score'] = float(sum(cfg['loss_weights'][k]*result[k] for k in FIELDS))
    return result


def predict(g, rule, floor):
    return np.maximum(g['anchor'] + rule['alpha']*(np.asarray(rule['weights'])@g['experts']-g['anchor']), floor)


def summarize(rows):
    fields = (*FIELDS, 'variance_error', 'joint_score'); result = []
    for pattern in sorted({r['pattern'] for r in rows}):
        for method in sorted({r['method'] for r in rows}):
            rs = [r for r in rows if r['pattern'] == pattern and r['method'] == method]
            stations = sorted({r['station'] for r in rs})
            by = {s: {k: float(np.mean([r[k] for r in rs if r['station'] == s])) for k in fields} for s in stations}
            result.append({'pattern': pattern, 'method': method, 'stations': by,
                **{k: float(np.mean([v[k] for v in by.values()])) for k in fields}})
    return result


def evaluate(cfg):
    m = verify(); cal = read(OUT/'calibration.json')
    assert cal['manifest_sha256'] == sha(OUT/'manifest.json') and cal['v10d_used'] is False
    groups, floor = old.old_groups(read(old.CFG)); v11 = read(old.OUT/'calibration.json')
    folds = {f['heldout']: f['models'] for f in cal['folds']}
    f11 = {f['heldout']: f['rule'] for f in v11['folds']}; rows = []
    for g in groups:
        sid = g['station']; models = folds[sid]
        assert all(sid not in r['training_stations'] for r in models.values())
        lo, hi = models['joint']['thresholds']
        assert [lo, hi] == models['point_only']['thresholds']
        methods = {'interpolation': {'alpha': 0., 'weights': [.25]*4},
                   'equal_four': {'alpha': 1., 'weights': [.25]*4}, 'v11_nested': f11[sid], **models}
        for name, rule in methods.items():
            rows.append({k: g[k] for k in ('station', 'window', 'fraction', 'pattern')} |
                        {'method': name} | hard_metrics(predict(g, rule, floor), g['target'], lo, hi, cfg))
    summary = summarize(rows); primary = {r['method']:r for r in summary if r['pattern'] == 'target_only'}
    a, b = primary['interpolation'], primary['joint']
    gain = (a['nmae']-b['nmae'])/a['nmae']
    wins = float(np.mean([b['stations'][s]['nmae'] < a['stations'][s]['nmae'] for s in m['stations']]))
    gate = {'relative_nmae_gain': gain, 'station_win_fraction': wins,
            'passed': bool(gain >= cfg['minimum_relative_nmae_gain'] and wins >= cfg['minimum_station_win_fraction']
                and all(b[k] <= a[k] for k in ('peak_error', 'dip_error', 'variance_error', 'joint_score'))
                and all(b[k] <= a[k]+cfg['duration_tolerance_fraction'] for k in
                        ('high_duration_fraction', 'low_duration_fraction')))}
    save(OUT/'scores.json', {'calibration_sha256': sha(OUT/'calibration.json'), 'rows': rows,
         'summary': summary, 'primary_gate': gate, 'independent_final': False, 'v10d_used': False,
         'scope': 'Station-held-out evaluation on previously exposed V7/V8; time and duration errors are fractions of gap length.'})
    print('V12 primary gate', gate, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare', 'train', 'evaluate'])
    stage = p.parse_args().stage
    {'prepare': prepare, 'train': train, 'evaluate': evaluate}[stage](read(CFG))
