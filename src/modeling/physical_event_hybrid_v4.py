"""V4 exploratory physical/event-aware residual pilot. V1 and V3 are read-only."""
import argparse
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

import hybrid_development_v3 as v3

ROOT = v3.ROOT
CFG = ROOT / 'configs/modeling/physical_event_hybrid_v4.json'
OUT = ROOT / 'data/interim/modeling/reports/physical_event_hybrid_v4'
V3 = v3.OUT
CODES = v3.runtime.CODES
KINDS = v3.KINDS


def read(p):
    return v3.read(p)


def save(p, obj):
    v3.save(p, obj)


def digest(p):
    return v3.previous.sha(p)


def portable_hashes(path):
    return {Path(k).as_posix(): v for k, v in read(path).items()}


def frozen_inputs():
    names = ['manifest.json', 'fusion.json', 'forecast_hashes.json']
    return {n: digest(V3 / n) for n in names}


def prepare(cfg):
    old = read(V3 / 'manifest.json')
    previous = read(v3.previous.OUT / 'window_manifest.json')['windows']
    blocked = [(w['station'], w['index'], w['days'] * 96) for w in old['windows']]
    blocked += [(w['station_id'], w['start_grid_index'], 30 * 96) for w in previous]
    windows, sources = [], {}
    embargo = cfg['embargo_days'] * 96
    for req in cfg['checks']:
        sid, days, year = req['station'], req['days'], req['year']
        start, values, source = v3.previous.station_data(sid)
        sources[sid] = source
        good = np.isfinite(values).all(axis=1); prefix = np.r_[0, np.cumsum(~good)]
        lo = int((datetime(year, 1, 1, tzinfo=timezone.utc) - start).total_seconds() / 900)
        hi = min(len(values), int((datetime(year + 1, 1, 1, tzinfo=timezone.utc) - start).total_seconds() / 900))
        n = days * 96
        candidates = [i for i in range(max(0, lo), hi - n + 1, 96)
                      if prefix[i + n] == prefix[i] and all(
                          s != sid or i + n + embargo <= j or j + k + embargo <= i for s, j, k in blocked)]
        if not candidates:
            raise ValueError(f'No eligible new development block: {sid} {year}')
        i = min(candidates, key=lambda j: hashlib.sha256(f'{cfg["seed"]}|{sid}|{j}'.encode()).digest())
        wid = f'{sid}_{year}'
        file = OUT / 'windows' / f'{wid}.npz'
        v3.save_npz(file, values=values[i:i + n])
        windows.append({'id': wid, 'station': sid, 'days': days, 'index': i,
                        'start_utc': datetime.fromtimestamp(start.timestamp() + i * 900, timezone.utc).isoformat(),
                        'sha256': digest(file), 'eligible_daily_starts': len(candidates)})
        blocked.append((sid, i, n))
    save(OUT / 'manifest.json', {'config_sha256': digest(CFG), 'script_sha256': digest(Path(__file__)),
         'v3_inputs': frozen_inputs(), 'bundle_sha256': digest(v3.BUNDLE / 'config/model_bundle.json'),
         'weights_sha256': old['weights_sha256'], 'source_manifests': sources, 'windows': windows,
         'independent_final': False})


def verify_protocol():
    m = read(OUT / 'manifest.json')
    if m['config_sha256'] != digest(CFG) or m['script_sha256'] != digest(Path(__file__)) or m['v3_inputs'] != frozen_inputs():
        raise ValueError('Protocol or V3 inputs changed')
    if m['bundle_sha256'] != digest(v3.BUNDLE / 'config/model_bundle.json'):
        raise ValueError('V1 bundle changed')
    for name, h in m['weights_sha256'].items():
        if digest(v3.BUNDLE / name) != h:
            raise ValueError('V1 weights changed')
    return m


def environment():
    config = read(v3.BUNDLE / 'config/model_bundle.json')
    centers = np.array([config['scaler_parameters'][c]['center'] for c in CODES])
    scales = np.array([config['scaler_parameters'][c]['scale'] for c in CODES])
    fusion = read(V3 / 'fusion.json')
    return centers, scales, np.array(fusion['weights']), np.array(fusion['alpha']), np.array(fusion['fit_thresholds_physical_p10_p90'])


def record(z, x, anchor, target, channel, time, env):
    _, _, weights, alpha, _ = env
    mask = np.zeros_like(z, dtype=bool); mask[time, channel] = True
    visible = ~mask
    context = np.where(visible[time], z[time], 0)
    base = anchor + alpha[channel] * ((weights[channel].T * x).sum(axis=0) - anchor)
    position = np.zeros(len(time))
    duration = np.zeros(len(time))
    for c in np.unique(channel):
        sel = channel == c; ts = time[sel]; span = int(ts.max() - ts.min() + 1)
        position[sel] = 2 * (ts - ts.min()) / max(1, span - 1) - 1
        duration[sel] = span / 2880
    features = np.column_stack([np.clip(x.T, -8, 8), np.clip(anchor, -8, 8), np.clip(base, -8, 8),
        np.clip(context, -8, 8), visible[time].astype(float), np.eye(5)[channel], position, duration])
    return {'features': features.astype('float32'), 'base': base, 'target': target, 'channel': channel,
            'time': time, 'experts': x, 'anchor': anchor}


def old_records(ids, env):
    manifest = read(V3 / 'manifest.json'); by_id = {w['id']: w for w in manifest['windows']}
    hashes = portable_hashes(V3 / 'forecast_hashes.json'); centers, scales = env[:2]
    records = []
    for wid in ids:
        path = V3 / 'windows' / f'{wid}.npz'
        if digest(path) != by_id[wid]['window_sha256']:
            raise ValueError('V3 window changed')
        with np.load(path, allow_pickle=False) as f:
            z = (f['values'] - centers) / scales
        for task in read(v3.CFG)['tasks']:
            name = f'forecasts/{wid}_{task["name"]}.npz'; path = V3 / name
            if digest(path) != hashes[name]:
                raise ValueError('V3 forecast changed')
            with np.load(path, allow_pickle=False) as f:
                r = record(z, *(f[k] for k in ('experts', 'anchor', 'target', 'channel', 'time')), env)
            records.append(r)
    return records


class Residual(nn.Module):
    def __init__(self, width, cap):
        super().__init__(); self.cap = cap
        self.net = nn.Sequential(nn.Linear(23, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.cap * torch.tanh(self.net(x).squeeze(-1))


def tensors(records):
    groups = []
    for r in records:
        for c in np.unique(r['channel']):
            sel = r['channel'] == c
            groups.append(tuple(torch.as_tensor(r[k][sel], dtype=torch.float32) for k in ('features', 'base', 'target')) + (int(c),))
    return groups


def project(raw, c, env):
    centers, scales = env[:2]
    if c in (1, 2, 4):
        return torch.clamp(raw, min=float(-centers[c] / scales[c]))
    return raw


def objective(model, groups, cfg, env):
    centers, scales, _, _, thresholds = env; weights = cfg['loss_weights']; terms = []
    features = torch.cat([g[0] for g in groups]); residuals = model(features)
    pieces = torch.split(residuals, [len(g[1]) for g in groups])
    for (_, base, target, c), residual in zip(groups, pieces):
        raw = base + residual; pred = project(raw, c, env)
        lower, upper = (thresholds[:, c] - centers[c]) / scales[c]
        t = torch.linspace(0, 1, len(target))
        point = (pred - target).abs().mean()
        extrema = ((pred.max() - target.max()).abs() + (pred.min() - target.min()).abs()) / 2
        temp = cfg['soft_time_temperature']
        timing = sum(((torch.softmax(sign * pred / temp, 0) * t).sum() -
                      (torch.softmax(sign * target / temp, 0) * t).sum()).abs() for sign in (1, -1)) / 2
        tau = cfg['soft_threshold_temperature']
        duration = sum((torch.sigmoid(sign * (pred - bound) / tau).mean() -
                        torch.sigmoid(sign * (target - bound) / tau).mean()).abs()
                       for sign, bound in ((1, upper), (-1, lower))) / 2
        spread = (pred.std(unbiased=False) - target.std(unbiased=False)).abs()
        physics = raw.new_tensor(0.)
        if c in cfg['hard_nonnegative_channels']:
            physics = torch.relu(float(-centers[c] / scales[c]) - raw).mean()
        if c == 3:
            lo, hi = (np.array(cfg['ph_screen']) - centers[c]) / scales[c]
            physics = (torch.relu(float(lo) - raw) + torch.relu(raw - float(hi))).mean()
        terms.append(weights['point'] * point + weights['extrema'] * extrema + weights['time'] * timing +
                     weights['duration'] * duration + weights['spread'] * spread + weights['physics'] * physics +
                     weights['residual'] * residual.abs().mean())
    return torch.stack(terms).mean()


def fit(cfg):
    verify_protocol(); torch.set_num_threads(2); torch.manual_seed(cfg['seed'])
    env = environment()
    train = tensors(old_records(cfg['fit_windows'], env)); val = tensors(old_records(cfg['validation_windows'], env))
    model = Residual(cfg['hidden_width'], cfg['max_residual_iqr'])
    opt = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    best, state, history = float('inf'), None, []
    for step in range(cfg['steps'] + 1):
        if step % cfg['validation_every'] == 0:
            with torch.no_grad():
                score = float(objective(model, val, cfg, env)); tr = float(objective(model, train, cfg, env))
            history.append({'step': step, 'fit_objective': tr, 'validation_objective': score})
            if score < best:
                best = score; state = {k: v.detach().clone() for k, v in model.state_dict().items()}; selected = step
        if step == cfg['steps']:
            break
        opt.zero_grad(); loss = objective(model, train, cfg, env); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    buffer = io.BytesIO(); torch.save(state, buffer); path = OUT / 'residual.pt'
    data = buffer.getvalue(); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != data:
        raise FileExistsError(path)
    path.write_bytes(data)
    save(OUT / 'fit_receipt.json', {'manifest_sha256': digest(OUT / 'manifest.json'), 'checkpoint_sha256': digest(path),
         'selected_step': selected, 'validation_objective': best, 'history': history,
         'fit_groups': len(train), 'validation_groups': len(val), 'checks_used_for_selection': False})
    print('Selected step', selected, 'validation objective', best, flush=True)


def infer(cfg):
    m = verify_protocol(); receipt = read(OUT / 'fit_receipt.json')
    if receipt['checkpoint_sha256'] != digest(OUT / 'residual.pt') or receipt['manifest_sha256'] != digest(OUT / 'manifest.json'):
        raise ValueError('Checkpoint binding changed')
    torch.set_num_threads(2); torch.manual_seed(cfg['seed'])
    config = read(v3.BUNDLE / 'config/model_bundle.json'); models = v3.runtime.load_models(torch, v3.BUNDLE, config, 'cpu')
    centers, scales = environment()[:2]
    hashes = {}
    for w in m['windows']:
        path = OUT / 'windows' / f'{w["id"]}.npz'
        if digest(path) != w['sha256']:
            raise ValueError('Window changed')
        with np.load(path, allow_pickle=False) as f:
            z = (f['values'] - centers) / scales
        for fraction in cfg['mask_fractions']:
            n = round(len(z) * fraction); left = (len(z) - n) // 2
            mask = np.zeros_like(z, dtype=bool); mask[left:left + n, cfg['mask_channels']] = True
            visible = ~mask; ti, ci = np.where(mask)
            planes = np.concatenate([np.where(visible, z, 0), visible, mask, np.zeros_like(mask), np.zeros_like(mask)], axis=1)
            condition = torch.from_numpy(planes.T[None].astype('float32'))
            pred = {}
            print('Inference', w['id'], fraction, flush=True)
            with torch.inference_mode():
                for kind in KINDS:
                    if kind == 'anchor_v':
                        draws = models[kind].sample(condition, num_samples=cfg['diffusion_draws'], sample_chunk_size=1,
                            generator=torch.Generator().manual_seed(cfg['seed']))[0].numpy().transpose(0, 2, 1)
                        pred[kind] = np.median(draws[:, ti, ci], axis=0)
                    else:
                        pred[kind] = models[kind](condition)[0].numpy().T[ti, ci]
            line = np.zeros_like(z)
            for c in cfg['mask_channels']:
                ix = np.flatnonzero(visible[:, c]); line[:, c] = np.interp(np.arange(len(z)), ix, z[ix, c])
            name = f'forecasts/{w["id"]}_{fraction:.1f}.npz'; file = OUT / name
            v3.save_npz(file, experts=np.stack([pred[k] for k in KINDS]), anchor=line[ti, ci], target=z[ti, ci], channel=ci, time=ti)
            hashes[name] = digest(file)
    save(OUT / 'forecast_hashes.json', {'checkpoint_sha256': receipt['checkpoint_sha256'], 'files': hashes})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['prepare', 'fit', 'infer'])
    args = parser.parse_args(); {'prepare': prepare, 'fit': fit, 'infer': infer}[args.stage](read(CFG))
