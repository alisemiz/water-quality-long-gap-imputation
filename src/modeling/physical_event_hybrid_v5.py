"""V5 multi-station development pilot with a regularized, shrinkable residual."""
import argparse
import gzip
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

import physical_event_hybrid_v4 as v4

ROOT = v4.ROOT
CFG = ROOT / 'configs/modeling/physical_event_hybrid_v5.json'
OUT = ROOT / 'data/interim/modeling/reports/physical_event_hybrid_v5'
CODES, KINDS = v4.CODES, v4.KINDS
read, save, digest = v4.read, v4.save, v4.digest
UNITS = ('degC', 'uS/cm', 'mg/l', 'pH Units', '_FNU')


def year_data(station, root, year):
    start = datetime(year, 1, 1, tzinfo=timezone.utc)
    end = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
    size = int((end - start).total_seconds() / 900)
    values = np.full((size, 5), np.nan); seen = np.zeros_like(values, dtype=bool)
    duplicate = np.zeros_like(seen); sources = {}
    for c, code in enumerate(CODES):
        mp = ROOT / 'data/raw' / root / 'sealed_observations' / station / code / str(year) / 'manifest.json'
        manifest = read(mp)
        if manifest['status'] != 'complete' or manifest['station_id'] != station or manifest['code'] != code:
            raise ValueError(f'Invalid source {mp}')
        sources[str(mp.relative_to(ROOT))] = digest(mp)
        for page in manifest['pages']:
            path = mp.parent / page['file']
            if digest(path) != page['sha256']:
                raise ValueError(f'Source page changed: {path}')
            for feature in json.loads(gzip.decompress(path.read_bytes()))['features']:
                p = feature['properties']
                if p['time_series_id'] != manifest['series_id']:
                    raise ValueError('Series mismatch')
                dt = datetime.fromisoformat(p['time'].replace('Z', '+00:00'))
                offset = (dt - start).total_seconds()
                if offset < 0 or offset >= size * 900 or offset % 900:
                    continue
                i = int(offset // 900)
                duplicate[i, c] |= seen[i, c]; seen[i, c] = True
                if p.get('unit_of_measure') != UNITS[c]:
                    raise ValueError(f'Unit mismatch for {station} {code}: {p.get("unit_of_measure")}')
                if p.get('approval_status') != 'Approved' or p.get('qualifier') not in (None, '', []):
                    continue
                try:
                    x = float(p['value'])
                except (ValueError, TypeError):
                    continue
                if np.isfinite(x):
                    values[i, c] = x
    values[duplicate] = np.nan
    return start.timestamp(), values, sources


def old_intervals():
    epoch = datetime(2022, 1, 1, tzinfo=timezone.utc).timestamp()
    blocked = []
    for w in read(v4.v3.previous.OUT / 'window_manifest.json')['windows']:
        blocked.append((w['station_id'], epoch + w['start_grid_index'] * 900, 30 * 86400))
    for w in read(v4.V3 / 'manifest.json')['windows']:
        blocked.append((w['station'], epoch + w['index'] * 900, w['days'] * 86400))
    for w in read(v4.OUT / 'manifest.json')['windows']:
        blocked.append((w['station'], epoch + w['index'] * 900, w['days'] * 86400))
    return blocked


def prepare(cfg):
    blocked = old_intervals(); embargo = cfg['embargo_days'] * 86400
    windows, source_hashes, audit = [], {}, []
    for station in cfg['stations']:
        sid = station['id']; candidates = []; arrays = {}
        for year in station['years']:
            start, values, sources = year_data(sid, station['root'], year)
            source_hashes.update(sources); arrays[year] = (start, values)
            good = np.isfinite(values).all(axis=1); prefix = np.r_[0, np.cumsum(~good)]
            counts = {}
            for days in cfg['preferred_window_days']:
                n = days * 96; count = 0
                for i in range(0, len(values) - n + 1, 96):
                    stamp = start + i * 900
                    if prefix[i + n] != prefix[i] or any(s == sid and not (stamp + days * 86400 + embargo <= t or
                            t + length + embargo <= stamp) for s, t, length in blocked):
                        continue
                    rank = hashlib.sha256(f'{cfg["seed"]}|{sid}|{year}|{days}|{i}'.encode()).digest()
                    candidates.append((days, rank, year, i, stamp)); count += 1
                counts[str(days)] = count
            audit.append({'station': sid, 'year': year, 'eligible_daily_starts_by_days': counts})
        candidates.sort(key=lambda q: (-q[0], q[1]))
        selected = []
        for days, _, year, i, stamp in candidates:
            if any(not (stamp + days * 86400 + embargo <= t or t + n + embargo <= stamp) for t, n in selected):
                continue
            wid = f'{sid}_{year}_{len(selected)}'; path = OUT / 'windows' / f'{wid}.npz'
            v4.v3.save_npz(path, values=arrays[year][1][i:i + days * 96])
            windows.append({'id': wid, 'station': sid, 'role': station['role'], 'days': days,
                'start_utc': datetime.fromtimestamp(stamp, timezone.utc).isoformat(), 'sha256': digest(path)})
            selected.append((stamp, days * 86400))
            if len(selected) == cfg['windows_per_station']:
                break
        if not selected:
            raise ValueError(f'No complete eligible windows for {sid}')
    save(OUT / 'manifest.json', {'config_sha256': digest(CFG), 'script_sha256': digest(Path(__file__)),
        'v3_inputs': v4.frozen_inputs(), 'bundle_sha256': digest(v4.v3.BUNDLE / 'bundle_manifest.json'),
        'source_manifests': source_hashes, 'windows': windows, 'support_audit': audit, 'independent_final': False})
    print('Prepared', len(windows), 'windows', flush=True)


def verify():
    m = read(OUT / 'manifest.json')
    assert m['config_sha256'] == digest(CFG) and m['script_sha256'] == digest(Path(__file__))
    assert m['v3_inputs'] == v4.frozen_inputs()
    assert m['bundle_sha256'] == digest(v4.v3.BUNDLE / 'bundle_manifest.json')
    return m


def infer(cfg, checks):
    m = verify()
    if checks:
        receipt = read(OUT / 'fit_receipt.json')
        assert receipt['checkpoint_sha256'] == digest(OUT / 'residual.pt')
        assert receipt['manifest_sha256'] == digest(OUT / 'manifest.json')
    torch.set_num_threads(2); torch.manual_seed(cfg['seed'])
    config = read(v4.v3.BUNDLE / 'config/model_bundle.json')
    bundle = read(v4.v3.BUNDLE / 'bundle_manifest.json')
    for name, h in bundle['file_sha256'].items():
        assert digest(v4.v3.BUNDLE / name) == h
    models = v4.v3.runtime.load_models(torch, v4.v3.BUNDLE, config, 'cpu')
    centers, scales = v4.environment()[:2]; hashes = {}
    for w in m['windows']:
        if (w['role'] == 'check') != checks:
            continue
        path = OUT / 'windows' / f'{w["id"]}.npz'; assert digest(path) == w['sha256']
        with np.load(path, allow_pickle=False) as f:
            z = (f['values'] - centers) / scales
        for fraction in cfg['fractions']:
            n = round(len(z) * fraction); left = (len(z) - n) // 2
            mask = np.zeros_like(z, dtype=bool); mask[left:left+n, :] = True
            visible = ~mask; ti, ci = np.where(mask)
            planes = np.concatenate([np.where(visible, z, 0), visible, mask,
                                     np.zeros_like(mask), np.zeros_like(mask)], axis=1)
            condition = torch.from_numpy(planes.T[None].astype('float32')); pred = {}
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
            for c in range(5):
                ix = np.flatnonzero(visible[:, c]); line[:, c] = np.interp(np.arange(len(z)), ix, z[ix, c])
            name = f'forecasts/{w["id"]}_{fraction:.1f}.npz'
            v4.v3.save_npz(OUT / name, experts=np.stack([pred[k] for k in KINDS]), anchor=line[ti, ci],
                           target=z[ti, ci], channel=ci, time=ti)
            hashes[name] = digest(OUT / name)
    save(OUT / ('check_hashes.json' if checks else 'development_hashes.json'), hashes)


class LinearResidual(nn.Module):
    def __init__(self, cap, shrink=1.0):
        super().__init__(); self.cap = cap; self.shrink = shrink; self.linear = nn.Linear(23, 1)
        nn.init.zeros_(self.linear.weight); nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        return self.shrink * self.cap * torch.tanh(self.linear(x).squeeze(-1))


def records(windows, hash_file, env, cfg):
    hashes = read(OUT / hash_file); centers, scales = env[:2]; result = []
    for w in windows:
        path = OUT / 'windows' / f'{w["id"]}.npz'; assert digest(path) == w['sha256']
        with np.load(path, allow_pickle=False) as f:
            z = (f['values'] - centers) / scales
        for frac in cfg['fractions']:
            name = f'forecasts/{w["id"]}_{frac:.1f}.npz'; assert digest(OUT / name) == hashes[name]
            with np.load(OUT / name, allow_pickle=False) as f:
                x, a, y, c, t = (f[k] for k in ('experts', 'anchor', 'target', 'channel', 'time'))
            assert np.allclose(y, z[t, c])
            r = v4.record(z, x, a, y, c, t, env); r.update(window=w['id'], fraction=frac, role=w['role'])
            result.append(r)
    return result


def fit(cfg):
    m = verify(); torch.set_num_threads(2); torch.manual_seed(cfg['seed'])
    env = v4.environment()
    train = v4.tensors(records([w for w in m['windows'] if w['role'] == 'fit'], 'development_hashes.json', env, cfg))
    val = v4.tensors(records([w for w in m['windows'] if w['role'] == 'validation'], 'development_hashes.json', env, cfg))
    loss_cfg = read(v4.CFG); model = LinearResidual(cfg['residual_cap_iqr'])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    best, state, history = float('inf'), None, []
    for step in range(cfg['steps'] + 1):
        if step % cfg['validation_every'] == 0:
            with torch.no_grad():
                tr = float(v4.objective(model, train, loss_cfg, env))
                for shrink in cfg['shrinkage_candidates']:
                    model.shrink = shrink
                    score = float(v4.objective(model, val, loss_cfg, env))
                    history.append({'step': step, 'shrink': shrink, 'fit_objective_unshrunk': tr, 'validation_objective': score})
                    if score < best:
                        best = score; state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                        selected_step, selected_shrink = step, shrink
                model.shrink = 1.0
        if step == cfg['steps']:
            break
        opt.zero_grad(); loss = v4.objective(model, train, loss_cfg, env); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    buffer = io.BytesIO(); torch.save(state, buffer); path = OUT / 'residual.pt'; data = buffer.getvalue()
    if path.exists() and path.read_bytes() != data:
        raise FileExistsError(path)
    path.write_bytes(data)
    save(OUT / 'fit_receipt.json', {'manifest_sha256': digest(OUT / 'manifest.json'), 'checkpoint_sha256': digest(path),
        'development_hashes_sha256': digest(OUT / 'development_hashes.json'), 'selected_step': selected_step,
        'selected_shrink': selected_shrink, 'validation_objective': best, 'history': history,
        'fit_groups': len(train), 'validation_groups': len(val), 'check_used_for_selection': False})
    print('Selected step', selected_step, 'shrink', selected_shrink, 'validation', best, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['prepare', 'development', 'fit', 'checks'])
    args = parser.parse_args(); cfg = read(CFG)
    if args.stage == 'prepare': prepare(cfg)
    elif args.stage == 'fit': fit(cfg)
    else: infer(cfg, args.stage == 'checks')
