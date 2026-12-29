"""Read-only source and independent score replay for V10d. No inference."""
import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
COHORT = ROOT / 'data/interim/modeling/reports/independent_basins_v10d'
MODEL = ROOT / 'data/interim/modeling/reports/independent_oxygen_validation_v10d'
RAW = ROOT / 'data/raw/research_v10'
CODES = ['00010', '00095', '00300', '00400', '63680']
UNITS = [{'degC'}, {'uS/cm'}, {'mg/l'}, {'pH Units'}, {'_FNU', 'FNU'}]


def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def dt(s): return datetime.fromisoformat(s.replace('Z', '+00:00')).astimezone(timezone.utc)


def replay_grid(start, pages):
    out = np.full((2880, 5), np.nan); seen = set(); duplicate = set()
    for channel, path in pages:
        data = json.loads(gzip.decompress(path.read_bytes()))
        for f in data['features']:
            p = f['properties']; offset = (dt(p['time']) - start).total_seconds()
            if not 0 <= offset < 2880 * 900 or offset % 900: continue
            key = (int(offset // 900), channel)
            if key in seen: duplicate.add(key)
            seen.add(key)
            assert p.get('unit_of_measure') in UNITS[channel]
            if p.get('approval_status') != 'Approved' or p.get('qualifier') not in (None, '', []): continue
            try: value = float(p['value'])
            except (ValueError, TypeError): continue
            if np.isfinite(value): out[key] = value
    for key in duplicate: out[key] = np.nan
    return out


def main():
    cohort = read(COHORT / 'cohort_freeze.json'); plan = read(COHORT / 'plan.json')
    manifest = read(MODEL / 'manifest.json'); scores = read(MODEL / 'scores.json')
    forecasts = read(MODEL / 'forecast_hashes.json')
    assert forecasts['manifest_sha256'] == sha(MODEL / 'manifest.json')
    assert manifest['bindings']['cohort_sha256'] == sha(COHORT / 'cohort_freeze.json')
    assert manifest['bindings']['config_sha256'] == sha(ROOT / 'configs/modeling/independent_oxygen_validation_v10d.json')
    assert manifest['bindings']['script_sha256'] == sha(ROOT / 'src/modeling/independent_oxygen_validation_v10d.py')
    from partial_context_distribution_v7 import v5
    bundle_path = v5.v4.v3.BUNDLE
    assert sha(bundle_path / 'bundle_manifest.json') == manifest['bindings']['bundle_sha256']
    for name, h in read(bundle_path / 'bundle_manifest.json')['file_sha256'].items():
        assert sha(bundle_path / name) == h, name
    core = read(COHORT.with_name('independent_basins_v10c') / 'network_screen.json')
    core_by = {r['station_id']: r for r in core['candidates']}
    raw_by_hash = {}
    for receipt in RAW.rglob('*.receipt.json'):
        r = read(receipt); path = receipt.with_name(receipt.name.replace('.receipt.json', '.json.gz'))
        if path.exists(): raw_by_hash[r['sha256']] = path
    accepted = {r['station']: r for r in cohort['accepted']}
    prior = read(COHORT.with_name('independent_basins_v10c') / 'plan.json')['known_stations']
    assert not set(accepted) & set(prior)
    assert len({w['huc8'] for w in cohort['windows']}) == len(accepted)
    for s, r in accepted.items():
        assert not (set(r.get('links', [])) & (set(accepted) - {s})), s
    source_checks = 0
    for w in cohort['windows']:
        sid = w['station']; start = dt(w['start_utc']); end = start + timedelta(days=30)
        path = COHORT / 'windows' / (w['id'] + '.npz'); assert sha(path) == w['sha256']
        with np.load(path, allow_pickle=False) as f: expected = f['values']
        if w['exposure'] == 'fresh_v10c':
            record = core_by[sid]; pages = []
            for h in accepted[sid]['source_receipt_hashes']:
                assert h in raw_by_hash and sha(raw_by_hash[h]) == h
                p = raw_by_hash[h]; parts = p.relative_to(RAW).parts
                if parts[0] != 'observations' or parts[1] != sid: continue
                period = datetime.strptime(parts[2], '%Y%m%d').replace(tzinfo=timezone.utc)
                if period <= start and end <= period + timedelta(days=35):
                    pages.append((CODES.index(parts[3]), p))
            assert pages
        else:
            pages = []
            for name, h in accepted[sid]['source_files'].items():
                p = ROOT / name; assert sha(p) == h, name; source_checks += 1
                if p.suffix != '.gz': continue
                parts = p.parts; code = parts[-3]; year = int(parts[-2])
                if year in {start.year, end.year}: pages.append((CODES.index(code), p))
        actual = replay_grid(start, pages)
        assert np.array_equal(actual, expected, equal_nan=True), w['id']
        assert np.isfinite(actual[:, 2]).all()
        assert np.all(np.isfinite(actual).mean(axis=0) >= .9)
    for sid in accepted:
        stamps = sorted(dt(w['start_utc']) for w in cohort['windows'] if w['station'] == sid)
        assert len(stamps) == 2 and stamps[1] - stamps[0] >= timedelta(days=37)
    config = read(bundle_path / 'config/model_bundle.json')
    center = config['scaler_parameters']['00300']['center']; scale = config['scaler_parameters']['00300']['scale']
    errors = defaultdict(list)
    for w in cohort['windows']:
        with np.load(COHORT / 'windows' / (w['id'] + '.npz'), allow_pickle=False) as f:
            y = (f['values'][:, 2] - center) / scale
        for frac in (.4, .5, .6):
            n = round(len(y)*frac); left = (len(y)-n)//2; ti = np.arange(left, left+n)
            for pattern in ('target_only', 'paired', 'all_hidden'):
                name = f'forecasts/{w["id"]}_{frac:.1f}_{pattern}.npz'
                assert sha(MODEL / name) == forecasts['files'][name]
                with np.load(MODEL / name, allow_pickle=False) as f:
                    assert np.array_equal(f['time'], ti) and np.allclose(f['target'], y[ti])
                    obs = np.r_[np.arange(left), np.arange(left+n, len(y))]
                    anchor = np.interp(ti, obs, y[obs])
                    assert np.allclose(anchor, f['anchor']) and np.isfinite(f['experts']).all()
                    if pattern == 'target_only':
                        floor = -center/scale
                        for method, pred in [('interpolation', anchor), ('equal_four', f['experts'].mean(axis=0))]:
                            errors[(w['station'], method)].append(float(np.abs(np.maximum(pred, floor)-y[ti]).mean()))
    primary = scores['primary']
    for method, field in [('interpolation', 'interpolation_nmae'), ('equal_four', 'equal_four_nmae')]:
        value = np.mean([np.mean(v) for (s, m), v in errors.items() if m == method])
        assert np.isclose(value, primary[field], rtol=1e-12, atol=1e-12), (method, value)
    result = {'status': 'passed', 'stations': len(accepted), 'blocks': len(cohort['windows']),
              'forecast_files': len(forecasts['files']), 'archived_source_hash_checks': source_checks,
              'source_grids_reconstructed': True, 'primary_independently_replayed': True,
              'frozen_bundle_verified': True, 'scores_sha256': sha(MODEL / 'scores.json')}
    out = MODEL / 'independent_audit.json'; data = (json.dumps(result, indent=2)+'\n').encode()
    if out.exists(): assert out.read_bytes() == data
    else: out.write_bytes(data)
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
