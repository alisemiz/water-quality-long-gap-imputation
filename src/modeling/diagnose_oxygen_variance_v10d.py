"""Supplementary variance diagnostics from frozen V10d forecasts."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/interim/modeling/reports/independent_oxygen_validation_v10d'


def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    manifest = read(OUT / 'manifest.json'); hashes = read(OUT / 'forecast_hashes.json')
    assert hashes['manifest_sha256'] == sha(OUT / 'manifest.json')
    from partial_context_distribution_v7 import v5
    bundle = v5.v4.v3.BUNDLE; config = read(bundle / 'config/model_bundle.json')
    scaler = config['scaler_parameters']['00300']; floor = -scaler['center']/scaler['scale']
    rows = []; groups = defaultdict(list)
    for w in manifest['windows']:
        for frac in (.4, .5, .6):
            for pattern in ('target_only', 'paired', 'all_hidden'):
                name = f'forecasts/{w["id"]}_{frac:.1f}_{pattern}.npz'
                assert sha(OUT / name) == hashes['files'][name]
                with np.load(OUT / name, allow_pickle=False) as f:
                    x, a, y = (f[k] for k in ('experts', 'anchor', 'target'))
                methods = {'interpolation': a, **dict(zip(v5.KINDS, x)), 'equal_four': x.mean(axis=0)}
                for method, values in methods.items():
                    pred = np.maximum(values, floor)
                    vy, vp = float(np.var(y)), float(np.var(pred))
                    row = {'station': w['station'], 'window': w['id'], 'fraction': frac, 'pattern': pattern,
                           'method': method, 'variance_absolute_error': abs(vp-vy),
                           'variance_ratio': vp/vy if vy > 0 else None}
                    rows.append(row); groups[(pattern, method)].append(row)
    summary = []
    for (pattern, method), rs in groups.items():
        ratios = [r['variance_ratio'] for r in rs if r['variance_ratio'] is not None]
        summary.append({'pattern': pattern, 'method': method,
            'mean_variance_absolute_error': float(np.mean([r['variance_absolute_error'] for r in rs])),
            'median_variance_ratio': float(np.median(ratios)) if ratios else None})
    result = {'scope': 'Supplementary diagnostic after protocol freeze. Variance is in squared training-scaled oxygen units.',
              'forecast_hashes_sha256': sha(OUT / 'forecast_hashes.json'), 'summary': summary, 'rows': rows}
    data = (json.dumps(result, indent=2, allow_nan=False)+'\n').encode()
    path = OUT / 'variance_diagnostics.json'
    if path.exists(): assert path.read_bytes() == data
    else: path.write_bytes(data)
    print('Variance diagnostics saved', len(rows), 'rows')


if __name__ == '__main__': main()
