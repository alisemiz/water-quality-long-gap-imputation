"""Read-only new/legacy inputs, scoped labels and committed outer quantiles."""
import math
from pathlib import Path
from station_holdout_development_v1 import read_json, sha256, atomic_json, digest_json
from four_arch_prediction_artifacts_v1 import frame, load_group
from hybrid_inner_development_io_v1 import read_predictions, validate_target_source
from hybrid_inner_components_contract_v1 import binding_for as old_inner_binding
from station_holdout_pilot_contract_v1 import verified_checkpoint_marker
from station_holdout_prediction_artifacts_v1 import target_layout
from multistation_dataset import CHANNEL_CODES, parse_utc

NEW_PRED_REL = 'data/interim/modeling/reports/four_arch_predictions_v1'
NEW_TRAIN_REL = 'data/interim/modeling/reports/four_arch_extension_training_v1'
OLD_PRED_REL = 'data/interim/modeling/reports/hybrid_inner_predictions_v1'
OLD_TRAIN_REL = 'data/interim/modeling/reports/hybrid_inner_components_training_v1'


def new_inputs(np, payload, runs, frames, p):
    payload, runs = Path(payload), Path(runs); report = read_json(payload / NEW_PRED_REL / 'report.json')
    folder = runs / p['new_prediction_run_name']; trained = read_json(payload / NEW_TRAIN_REL / 'report.json')
    for name, expected in (('report.json', p['new_prediction_report_sha256']), ('identity.json', report['identity_sha256']), ('completion.json', report['completion_sha256'])):
        if sha256(folder / name) != expected: raise ValueError('Completed new prediction source changed')
    if read_json(folder / 'completion.json') != read_json(payload / NEW_PRED_REL / 'completion.json'): raise ValueError('New completion changed')
    checkpoints = []
    for r in trained['records']:
        path = runs / p['new_training_run_name'] / r['scope_id'] / r['model'] / 'checkpoint_0002000.pt'
        if sha256(path) != r['checkpoint_sha256']: raise ValueError('New expert checkpoint bytes changed')
        checkpoints.append({'path': str(path), 'sha256': r['checkpoint_sha256']})
    values = {}; proof = []
    for i, (entry, kind, relative, metas) in enumerate(frames):
        a = report['artifacts'][i]; path = folder / a['manifest']
        if sha256(path) != a['manifest_sha256']: raise ValueError('New point manifest bytes changed')
        loaded = load_group(np, path.parent, metas, a['binding'])
        if loaded is None: raise ValueError('Missing committed new points')
        mf, points = loaded
        if mf['prediction_sha256'] != a['prediction_sha256']: raise ValueError('New point payload changed')
        values[relative, kind] = points
        proof.append({'manifest_path': str(path), 'manifest_sha256': a['manifest_sha256'],
            'array_path': str(path.parent / 'predictions.npy'), 'array_sha256': a['prediction_sha256']})
        print(f'New point groups verified: {i+1}/50; targets sealed.', flush=True)
    return values, {'groups': proof, 'checkpoints': checkpoints}


def old_inner_inputs(np, payload, runs, views, p):
    payload, runs = Path(payload), Path(runs); report = read_json(payload / OLD_PRED_REL / 'report.json')
    trained = read_json(payload / OLD_TRAIN_REL / 'report.json'); training = read_json(payload / 'configs/modeling/hybrid_inner_components_protocol_v1.json')
    config = read_json(payload / 'configs/modeling/hybrid_inner_predictions_protocol_v1.json')
    folder = runs / p['legacy_inner_prediction_run_name']; train_folder = runs / config['training_run_name']
    for name, expected in (('report.json', p['legacy_inner_prediction_report_sha256']), ('identity.json', report['identity_sha256']), ('completion.json', report['completion_manifest_sha256'])):
        if sha256(folder / name) != expected: raise ValueError('Legacy inner run changed')
    if sha256(train_folder / 'report.json') != config['training_report_sha256'] or sha256(train_folder / 'identity.json') != config['training_identity_sha256']:
        raise ValueError('Legacy inner training changed')
    checkpoint_map = {}; checkpoint_proof = []
    for entry in training['pools']:
        view = next(v for v in views if v.fit.pool_id == entry['pool_id'])
        for kind in ('anchor_tcn', 'anchor_v'):
            r = next(r for r in trained['records'] if (r['pool_id'], r['model']) == (entry['pool_id'], kind))
            binding = old_inner_binding(sha256(payload / 'configs/modeling/hybrid_inner_components_protocol_v1.json'), trained['identity_sha256'], view.fit, kind, entry)
            path = train_folder / entry['pool_id'] / kind; marker = verified_checkpoint_marker(path, binding)
            if marker is None or marker['step'] != 2000 or marker['checkpoint_sha256'] != r['checkpoint_sha256']: raise ValueError('Legacy inner terminal marker changed')
            checkpoint_map[entry['pool_id'], kind] = r
            checkpoint_proof.append({'path': str(path / marker['checkpoint_file']), 'sha256': r['checkpoint_sha256']})
    data = {}; proof = []
    for view in views:
        a = view.assignment; entry = next(e for e in training['pools'] if e['pool_id'] == view.fit.pool_id)
        for kind in ('anchor_tcn', 'anchor_v'):
            relative = f'models/{view.fit.pool_id}/{a["inner_heldout_station_id"]}/{kind}/prediction_manifest.json'
            record = next(r for r in report['artifacts'] if r['path'] == relative); path = folder / relative
            if sha256(path) != record['sha256']: raise ValueError('Legacy inner manifest changed')
            mf = read_json(path); cp = checkpoint_map[view.fit.pool_id, kind]
            expected_binding = {'identity_sha256': report['identity_sha256'], 'inner_view': view.identity(),
                'checkpoint_sha256': cp['checkpoint_sha256'], 'scaler_sha256': entry['scaler_sha256']}
            count = sum(m['masked_steps_per_channel'] * len(m['parameter_codes']) for m in view.metas)
            if (mf['binding'] != expected_binding or record['binding'] != expected_binding or mf['model'] != kind
                or mf['heldout_targets_accessed'] or mf['example_count'] != len(view.metas)
                or mf['csv_checks']['row_count'] != count or mf['prediction_csv_sha256'] != record['prediction_csv_sha256']
                or sha256(path.parent / 'predictions.csv') != record['prediction_csv_sha256']):
                raise ValueError('Legacy inner forecast provenance/bytes changed')
            data[a['outer_id'], a['inner_heldout_station_id'], kind] = read_predictions(np, path.parent / 'predictions.csv', view.metas, kind)[0]
            proof.append({'manifest_path': str(path), 'manifest_sha256': record['sha256'],
                'csv_path': str(path.parent / 'predictions.csv'), 'csv_sha256': record['prediction_csv_sha256']})
            print(f'Legacy TCN/diffusion inner groups verified: {len(proof)}/40; targets sealed.', flush=True)
    # This stage consumes completed marginal forecasts, not the retained draw arrays.
    receipt = runs / p['prior_inner_fit_run_name'] / 'artifact_audit_completion.json'
    if sha256(receipt) != p['prior_inner_audit_sha256']: raise ValueError('Prior full inner audit receipt changed')
    return data, {'groups': proof, 'checkpoints': checkpoint_proof, 'prior_draw_audit_receipt_path': str(receipt),
        'prior_draw_audit_receipt_sha256': p['prior_inner_audit_sha256'], 'raw_draw_arrays_reaudited': False}


def verify_sources(gate):
    for a in gate['new_points']['groups']:
        if sha256(a['manifest_path']) != a['manifest_sha256'] or sha256(a['array_path']) != a['array_sha256']: raise ValueError('New point source changed during development')
    for a in gate['legacy_inner']['groups'] + gate['legacy_outer']['prediction_inputs']:
        if sha256(a['manifest_path']) != a['manifest_sha256'] or sha256(a['csv_path']) != a['csv_sha256']: raise ValueError('Legacy forecast changed during development')
    for a in gate['new_points']['checkpoints'] + gate['legacy_inner']['checkpoints'] + gate['legacy_outer']['checkpoints']:
        if sha256(a['path']) != a['sha256']: raise ValueError('Source checkpoint changed during development')
    if sha256(gate['legacy_inner']['prior_draw_audit_receipt_path']) != gate['legacy_inner']['prior_draw_audit_receipt_sha256']:
        raise ValueError('Source audit receipt changed')


def validate_source_gate(gate):
    if (gate.get('status') != 'passed_four_arch_input_gate_v1' or gate.get('target_views_opened') != 0
        or gate.get('validation_used') is not False or gate.get('final_test_used') is not False
        or len(gate.get('new_points', {}).get('groups', [])) != 50
        or len(gate.get('new_points', {}).get('checkpoints', [])) != 30
        or len(gate.get('legacy_inner', {}).get('groups', [])) != 40
        or len(gate.get('legacy_inner', {}).get('checkpoints', [])) != 20
        or len(gate.get('legacy_outer', {}).get('prediction_inputs', [])) != 25
        or len(gate.get('legacy_outer', {}).get('checkpoints', [])) != 20):
        raise PermissionError('Complete forecast/checkpoint source gate required')


class Targets:
    def __init__(self, reader, allowed, proof, phase):
        self.reader, self.allowed, self.cache, self.opened = reader, frozenset(allowed), {}, []
        if phase == 'inner':
            validate_source_gate(proof)
            valid = (proof.get('status') == 'passed_four_arch_input_gate_v1' and proof.get('target_views_opened') == 0
                and len(proof.get('new_points', {}).get('groups', [])) == 50
                and len(proof.get('legacy_inner', {}).get('groups', [])) == 40
                and len(proof.get('legacy_outer', {}).get('prediction_inputs', [])) == 25 and len(self.allowed) == 628)
        elif phase == 'outer':
            valid = (proof.get('contract_id') == 'four_arch_all_outer_forecasts_before_targets_v1'
                and proof.get('outer_targets_accessed') is False and proof.get('new_forecast_group_count') == 40
                and len(proof.get('artifacts', [])) == 40 and proof.get('selected_outer_mask_count') == 630 and len(self.allowed) == 630)
        else: valid = False
        if not valid: raise PermissionError('No complete four-architecture target permit')
    def __call__(self, index):
        if type(index) is not int or index not in self.allowed: raise PermissionError('Target outside fixed permitted frame')
        if index not in self.cache: self.cache[index] = self.reader(index); self.opened.append(index)
        return self.cache[index]


def target(np, base, meta):
    validate_target_source(base, meta); raw, mask = base.loss_targets_at(meta['source_dataset_index']); layout = target_layout(meta)
    offset = int((parse_utc(meta['mask_start_utc']) - parse_utc(meta['window_start_utc'])).total_seconds() // 900)
    indices = np.asarray([offset * 5 + i for key, i in layout], dtype=np.int64)
    if set(indices.tolist()) != {i for i, flag in enumerate(mask) if flag}: raise ValueError('Target mask/source alignment differs')
    y = np.frombuffer(raw, dtype=np.float64)[indices]
    if not np.isfinite(y).all(): raise ValueError('Nonfinite eligible targets')
    return y, [key[3] for key, i in layout]


def component_quantiles(np, old_tcn, old_diffusion, new_gru, new_transformer):
    if old_tcn.shape != old_diffusion.shape or old_tcn.shape != (len(new_gru), 5) or new_gru.shape != new_transformer.shape:
        raise ValueError('Four component canonical layout differs')
    q = np.empty((len(new_gru), 4, 5), dtype=np.float64)
    q[:, 0, :] = old_tcn; q[:, 1, :] = old_diffusion; q[:, 2, :] = new_gru[:, None]; q[:, 3, :] = new_transformer[:, None]
    if not np.isfinite(q).all() or np.any(np.diff(q, axis=2) < 0): raise ValueError('Invalid component quantiles')
    return q


def commit_forecast(np, folder, metas, binding, values, *, completed=False):
    folder = Path(folder); path = folder / 'prediction_manifest.json'; f = frame(metas)
    if path.exists():
        mf = read_json(path)
        if (mf.get('contract_id') != 'four_arch_outer_forecast_group_v1' or mf.get('binding') != binding or mf.get('frame') != f
            or mf.get('outer_targets_accessed') is not False or mf.get('coordinates') != 'physical_raw'
            or mf.get('dtype') != '<f8' or sha256(folder / 'predictions.npy') != mf['prediction_sha256']): raise ValueError('Committed outer forecast changed')
    else:
        if completed: raise ValueError('Completed outer run is missing forecast group')
        data = np.concatenate([values[r['example_id']] for r in f['rows']]).astype('<f8', copy=False)
        if data.shape != (f['row_count'], 5) or not np.isfinite(data).all() or np.any(np.diff(data, axis=1) < 0): raise ValueError('Invalid new outer quantiles')
        folder.mkdir(parents=True, exist_ok=True); tmp = folder / 'predictions.npy.tmp'
        with tmp.open('wb') as handle: np.save(handle, data, allow_pickle=False)
        tmp.replace(folder / 'predictions.npy')
        mf = {'contract_id': 'four_arch_outer_forecast_group_v1', 'binding': binding, 'frame': f, 'coordinates': 'physical_raw',
            'dtype': '<f8', 'prediction_sha256': sha256(folder / 'predictions.npy'), 'outer_targets_accessed': False}
        atomic_json(path, mf)
    data = np.load(folder / 'predictions.npy', allow_pickle=False)
    if data.dtype.str != '<f8' or data.shape != (f['row_count'], 5) or not np.isfinite(data).all() or np.any(np.diff(data, axis=1) < 0):
        raise ValueError('Saved outer quantiles invalid')
    return mf, {r['example_id']: data[r['offset']:r['offset'] + r['row_count']] for r in f['rows']}


def verify_forecasts(output, artifacts):
    output = Path(output)
    for a in artifacts:
        path = output / a['manifest']
        if sha256(path) != a['manifest_sha256'] or sha256(path.parent / 'predictions.npy') != a['prediction_sha256']:
            raise ValueError('Completed outer forecast bytes changed')
