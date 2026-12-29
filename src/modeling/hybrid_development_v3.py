"""Develop a small four-expert fusion on exposed stations without touching V1."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

import four_member_cpu_screen_v2_2 as previous

ROOT = previous.ROOT
CFG = ROOT / 'configs/modeling/hybrid_development_v3.json'
OUT = ROOT / 'data/interim/modeling/reports/hybrid_development_v3'
BUNDLE = previous.BUNDLE
runtime = previous.runtime
KINDS = list(runtime.MODELS)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, obj):
    previous.save(path, obj)


def save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            if set(old.files) != set(arrays) or any(not np.array_equal(old[k], v) for k, v in arrays.items()):
                raise FileExistsError(path)
        return
    np.savez_compressed(path, **arrays)


def prepare(cfg):
    embargo = cfg['embargo_days'] * 96
    old = read(previous.OUT / 'window_manifest.json')['windows']
    stations = {}
    chosen = []
    for request in cfg['windows']:
        length = request['days'] * 96
        sid = request['station']
        if sid not in stations:
            stations[sid] = previous.station_data(sid)
        start, x, sources = stations[sid]
        good = np.isfinite(x).all(axis=1)
        prefix = np.r_[0, np.cumsum(~good)]
        year_start = datetime(request['year'], 1, 1, tzinfo=timezone.utc)
        year_end = datetime(request['year'] + 1, 1, 1, tzinfo=timezone.utc)
        lo = int((year_start - start).total_seconds() / 900)
        hi = int((year_end - start).total_seconds() / 900)
        blocked = [(w['start_grid_index'], cfg['window_days'] * 96) for w in old if w['station_id'] == sid]
        blocked += [(w['index'], w['days'] * 96) for w in chosen if w['station'] == sid]
        for ordinal in range(request['count']):
            candidates = [i for i in range(max(0, lo), min(len(x), hi) - length + 1, 96)
                          if prefix[i + length] == prefix[i]
                          and all(i + length + embargo <= j or j + n + embargo <= i for j, n in blocked)]
            if not candidates:
                raise ValueError(f'No eligible window for {sid} {request["year"]} {request["role"]}')
            i = min(candidates) if request.get('earliest') else min(candidates, key=lambda j: hashlib.sha256(
                f'{cfg["seed"]}|{sid}|{request["role"]}|{ordinal}|{j}'.encode()).digest())
            wid = f'{request["role"]}_{request["year"]}_{ordinal}'
            stamp = datetime.fromtimestamp(start.timestamp() + i * 900, timezone.utc).isoformat()
            save_npz(OUT / 'windows' / f'{wid}.npz', values=x[i:i + length])
            chosen.append({'id': wid, 'role': request['role'], 'station': sid, 'index': i, 'days': request['days'],
                           'start_utc': stamp, 'window_sha256': previous.sha(OUT / 'windows' / f'{wid}.npz')})
            blocked.append((i, length))
    source_hashes = {sid: data[2] for sid, data in stations.items()}
    save(OUT / 'manifest.json', {'config_sha256': previous.sha(CFG), 'script_sha256': previous.sha(Path(__file__)),
         'source_manifests': source_hashes, 'v2_2_manifest_sha256': previous.sha(previous.OUT / 'window_manifest.json'),
         'bundle_sha256': previous.sha(BUNDLE / 'config/model_bundle.json'),
         'weights_sha256': {str(p.relative_to(BUNDLE)): previous.sha(p) for p in sorted((BUNDLE / 'models').glob('*.pt'))},
         'windows': chosen, 'independent_final': False})


def infer(cfg):
    manifest = read(OUT / 'manifest.json')
    if manifest['config_sha256'] != previous.sha(CFG) or manifest['script_sha256'] != previous.sha(Path(__file__)):
        raise ValueError('Protocol changed after preparation')
    config = read(BUNDLE / 'config/model_bundle.json')
    if manifest['bundle_sha256'] != previous.sha(BUNDLE / 'config/model_bundle.json'):
        raise ValueError('Bundle changed')
    for name, digest in manifest['weights_sha256'].items():
        if previous.sha(BUNDLE / name) != digest:
            raise ValueError('Weights changed')
    torch.set_num_threads(2)
    torch.manual_seed(cfg['seed'])
    models = runtime.load_models(torch, BUNDLE, config, 'cpu')
    centers = np.array([config['scaler_parameters'][c]['center'] for c in runtime.CODES])
    scales = np.array([config['scaler_parameters'][c]['scale'] for c in runtime.CODES])
    for w in manifest['windows']:
        path = OUT / 'windows' / f'{w["id"]}.npz'
        if previous.sha(path) != w['window_sha256']:
            raise ValueError('Window changed')
        with np.load(path, allow_pickle=False) as f:
            x = f['values']
        z = (x - centers) / scales
        for task in cfg['tasks']:
            length = task['days'] * 96
            left = (len(x) - length) // 2
            mask = np.zeros_like(x, dtype=bool)
            mask[left:left + length, task['channels']] = True
            visible = ~mask
            planes = np.concatenate([np.where(visible, z, 0), visible, mask,
                                     np.zeros_like(mask), np.zeros_like(mask)], axis=1).T[None].astype('float32')
            condition = torch.from_numpy(planes)
            ti, ci = np.where(mask)
            file = OUT / 'forecasts' / f'{w["id"]}_{task["name"]}.npz'
            if file.exists():
                continue
            print('Inference', w['id'], task['name'], flush=True)
            pred = {}
            with torch.inference_mode():
                for kind in KINDS:
                    if kind == 'anchor_v':
                        draws = models[kind].sample(condition, num_samples=cfg['diffusion_draws'], sample_chunk_size=1,
                            generator=torch.Generator().manual_seed(cfg['seed']))[0].numpy().transpose(0, 2, 1)
                        pred[kind] = np.median(draws[:, ti, ci], axis=0)
                    else:
                        pred[kind] = models[kind](condition)[0].numpy().T[ti, ci]
            line = np.zeros_like(z)
            for c in task['channels']:
                observed = np.flatnonzero(visible[:, c])
                line[:, c] = np.interp(np.arange(len(x)), observed, z[observed, c])
            experts = np.stack([pred[k] for k in KINDS])
            if not np.isfinite(experts).all():
                raise ValueError('Nonfinite prediction')
            save_npz(file, experts=experts, anchor=line[ti, ci], target=z[ti, ci], channel=ci, time=ti)
    save(OUT / 'forecast_hashes.json', {str(p.relative_to(OUT)): previous.sha(p)
                                      for p in sorted((OUT / 'forecasts').glob('*.npz'))})


def evaluate(cfg):
    manifest = read(OUT / 'manifest.json')
    hashes = read(OUT / 'forecast_hashes.json')
    if manifest['config_sha256'] != previous.sha(CFG) or manifest['script_sha256'] != previous.sha(Path(__file__)):
        raise ValueError('Protocol changed')
    for name, digest in hashes.items():
        if previous.sha(OUT / name) != digest:
            raise ValueError('Forecast changed')
    config = read(BUNDLE / 'config/model_bundle.json')
    scales = np.array([config['scaler_parameters'][c]['scale'] for c in runtime.CODES])
    records = []
    fit_values = []
    for w in manifest['windows']:
        if w['role'] == 'fit':
            with np.load(OUT / 'windows' / f'{w["id"]}.npz', allow_pickle=False) as f:
                fit_values.append(f['values'])
        for task in cfg['tasks']:
            name = f'forecasts/{w["id"]}_{task["name"]}.npz'
            if name not in hashes:
                raise ValueError('Missing forecast')
            with np.load(OUT / name, allow_pickle=False) as f:
                records.append((w, task, {k: f[k] for k in f.files}))
    thresholds = np.quantile(np.concatenate(fit_values), [0.1, 0.9], axis=0)

    def tensors(role):
        xs, anchors, ys, cs, importance = [], [], [], [], []
        for w, task, r in records:
            if w['role'] != role:
                continue
            n = len(r['target'])
            xs.append(r['experts']); anchors.append(r['anchor']); ys.append(r['target']); cs.append(r['channel'])
            importance.append(np.array([1 / (len(task['channels']) * np.sum(r['channel'] == c)) for c in r['channel']]))
        weights = np.concatenate(importance); weights /= weights.sum()
        return (torch.tensor(np.concatenate(xs, axis=1), dtype=torch.float32),
                torch.tensor(np.concatenate(anchors), dtype=torch.float32),
                torch.tensor(np.concatenate(ys), dtype=torch.float32),
                torch.tensor(np.concatenate(cs), dtype=torch.long), torch.tensor(weights, dtype=torch.float32))

    torch.set_num_threads(2)
    torch.manual_seed(cfg['seed'])
    train, validation = tensors('fit'), tensors('validation')
    logits = torch.nn.Parameter(torch.zeros(5, 4))
    gate = torch.nn.Parameter(torch.full((5,), -1.0))
    optimizer = torch.optim.Adam([logits, gate], lr=cfg['learning_rate'])
    floor = cfg['minimum_expert_weight']

    def params():
        return floor + (1 - 4 * floor) * torch.softmax(logits, dim=1), torch.sigmoid(gate)

    def loss(data):
        x, anchor, y, c, importance = data
        weights, alpha = params()
        p = anchor + alpha[c] * ((weights[c].T * x).sum(dim=0) - anchor)
        return ((p - y).abs() * importance).sum()

    best, state, history = float('inf'), None, []
    for step in range(cfg['optimizer_steps'] + 1):
        if step % cfg['validation_every'] == 0:
            with torch.no_grad():
                val = float(loss(validation)); tr = float(loss(train))
                history.append({'step': step, 'fit_nmae': tr, 'validation_nmae': val})
                if val < best:
                    best = val; state = tuple(p.detach().clone() for p in (logits, gate))
        if step == cfg['optimizer_steps']:
            break
        optimizer.zero_grad()
        weights, alpha = params()
        objective = loss(train) + cfg['regularization'] * ((weights - 0.25).square().mean() + (alpha - 0.5).square().mean())
        objective.backward(); optimizer.step()
    with torch.no_grad():
        logits.copy_(state[0]); gate.copy_(state[1])
        weights, alpha = (v.numpy() for v in params())
    frozen = read(BUNDLE / 'config/model_bundle.json')['fusion_rules']['groups']
    v1 = np.array([[next(g['weights'][k] for g in frozen if g['window_family'] == 'long' and g['parameter_code'] == c)
                    for k in KINDS] for c in runtime.CODES])
    rows = []
    for w, task, r in records:
        x, a, y, c, t = (r[k] for k in ('experts', 'anchor', 'target', 'channel', 'time'))
        weighted = (weights[c].T * x).sum(axis=0)
        methods = {'interpolation': a, **dict(zip(KINDS, x)), 'equal_four': x.mean(axis=0),
                   'v1_long_weights_transfer': (v1[c].T * x).sum(axis=0),
                   'v3_without_anchor': weighted, 'v3': a + alpha[c] * (weighted - a)}
        for j, kind in enumerate(KINDS):
            remaining = weights[c].T.copy(); remaining[j] = 0
            reduced = (remaining * x).sum(axis=0) / remaining.sum(axis=0)
            methods[f'v3_without_{kind}'] = a + alpha[c] * (reduced - a)
        for method, p in methods.items():
            for channel in np.unique(c):
                sel = c == channel; yy = y[sel]; pp = p[sel]; tt = t[sel]
                err = pp - yy; scale = scales[channel]
                lo, hi = (thresholds[:, channel] - config['scaler_parameters'][runtime.CODES[channel]]['center']) / scale
                variance = float(np.var(yy))
                rows.append({'window': w['id'], 'station': w['station'], 'role': w['role'], 'task': task['name'],
                    'channel': runtime.CODES[channel], 'method': method, 'cells': int(sel.sum()),
                    'mae': float(np.abs(err).mean() * scale), 'nmae': float(np.abs(err).mean()),
                    'bias': float(err.mean() * scale),
                    'peak_error': float(abs(pp.max() - yy.max()) * scale), 'dip_error': float(abs(pp.min() - yy.min()) * scale),
                    'peak_time_error_hours': float(abs(int(tt[pp.argmax()]) - int(tt[yy.argmax()])) / 4),
                    'dip_time_error_hours': float(abs(int(tt[pp.argmin()]) - int(tt[yy.argmin()])) / 4),
                    'high_duration_error_hours': float(abs(np.sum(pp > hi) - np.sum(yy > hi)) / 4),
                    'low_duration_error_hours': float(abs(np.sum(pp < lo) - np.sum(yy < lo)) / 4),
                    'variance_ratio': float(np.var(pp) / variance) if variance > 1e-12 else None})
    summary = []
    for role in ('fit', 'validation', 'temporal_check', 'station_check'):
        for method in sorted({r['method'] for r in rows}):
            subset = [r for r in rows if r['role'] == role and r['method'] == method]
            tasks = sorted({r['task'] for r in subset})
            value = np.mean([np.mean([r['nmae'] for r in subset if r['task'] == t]) for t in tasks])
            summary.append({'role': role, 'method': method, 'mean_task_nmae': float(value)})
    save(OUT / 'fusion.json', {'component_order': KINDS, 'channel_order': list(runtime.CODES),
         'weights': weights.tolist(), 'alpha': alpha.tolist(), 'validation_nmae': best,
         'history': history, 'fit_thresholds_physical_p10_p90': thresholds.tolist()})
    save(OUT / 'scores.json', {'summary': summary, 'rows': rows, 'independent_final': False,
         'v1_comparison': 'Long-family point weights transferred to new masks; not calibrated V1 interval output',
         'limitations': 'Exposed stations, one temporal and one station check window; no neural retraining or interval calibration'})
    print(json.dumps([s for s in summary if s['role'].endswith('check') and s['method'] in
                      ('v3', 'interpolation', 'v1_long_weights_transfer', 'equal_four')], indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'infer', 'evaluate'])
    args = parser.parse_args()
    {'prepare': prepare, 'infer': infer, 'evaluate': evaluate}[args.stage](read(CFG))
