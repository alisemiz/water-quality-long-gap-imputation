"""Compact float64 physical point groups; canonical frame, atomic commits."""
from pathlib import Path
from station_holdout_development_v1 import sha256, read_json, atomic_json, digest_json


def frame(metas):
    if [m['example_id'] for m in metas] != sorted({m['example_id'] for m in metas}): raise ValueError('Canonical example order differs')
    rows = []; offset = 0
    for meta in metas:
        count = meta['masked_steps_per_channel'] * len(meta['parameter_codes'])
        rows.append({'example_id': meta['example_id'], 'offset': offset, 'row_count': count}); offset += count
    return {'contract_id': 'four_arch_canonical_point_frame_v1', 'metas_sha256': digest_json(metas), 'rows': rows, 'row_count': offset}


def load_group(np, folder, metas, binding):
    folder = Path(folder); path = folder / 'prediction_manifest.json'
    if not path.exists(): return None
    mf = read_json(path); expected_frame = frame(metas)
    if (mf.get('contract_id') != 'four_arch_target_free_point_group_v1' or mf.get('binding') != binding
        or mf.get('frame') != expected_frame or mf.get('targets_accessed') is not False
        or mf.get('coordinates') != 'physical_raw' or mf.get('dtype') != '<f8'
        or sha256(folder / 'predictions.npy') != mf['prediction_sha256']):
        raise ValueError('Committed point group binding/bytes changed')
    values = np.load(folder / 'predictions.npy', allow_pickle=False)
    if values.dtype.str != '<f8' or values.shape != (expected_frame['row_count'],) or not np.isfinite(values).all():
        raise ValueError('Point group dtype/shape/finite values changed')
    return mf, {r['example_id']: values[r['offset']:r['offset'] + r['row_count']] for r in expected_frame['rows']}


def commit(np, folder, metas, binding, values):
    folder = Path(folder)
    if (folder / 'prediction_manifest.json').exists(): raise ValueError('Do not overwrite a committed point group')
    f = frame(metas); vector = np.concatenate([np.asarray(values[r['example_id']], dtype='<f8') for r in f['rows']])
    if vector.shape != (f['row_count'],) or not np.isfinite(vector).all(): raise ValueError('Incomplete/nonfinite point group')
    folder.mkdir(parents=True, exist_ok=True); temp = folder / 'predictions.npy.tmp'
    with temp.open('wb') as handle: np.save(handle, vector, allow_pickle=False)
    temp.replace(folder / 'predictions.npy')
    mf = {'contract_id': 'four_arch_target_free_point_group_v1', 'binding': binding, 'frame': f,
        'coordinates': 'physical_raw', 'dtype': '<f8', 'prediction_sha256': sha256(folder / 'predictions.npy'), 'targets_accessed': False}
    atomic_json(folder / 'prediction_manifest.json', mf)
    return load_group(np, folder, metas, binding)


def verify_artifacts(output, artifacts):
    output = Path(output)
    for a in artifacts:
        path = output / a['manifest']
        if sha256(path) != a['manifest_sha256'] or sha256(path.parent / 'predictions.npy') != a['prediction_sha256']:
            raise ValueError('Point group changed after completion')
