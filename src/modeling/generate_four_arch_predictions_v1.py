"""Generate only new GRU/Transformer inner/outer points; never open targets."""
import array
import math
import platform
import time
import zipfile
from pathlib import Path
from unittest.mock import patch
from station_holdout_development_v1 import read_json, sha256, atomic_json, digest_json, FoldScaler
from four_arch_training_contract_v1 import preflight as train_preflight, scopes_for, checkpoint_binding, validate_checkpoint, MODELS
from hybrid_inner_prediction_artifacts_v1 import contexts as inner_contexts
from hybrid_outer_application_v1 import outer_contexts
from four_arch_prediction_artifacts_v1 import frame, load_group, commit, verify_artifacts
from prepare_four_arch_partition_v1 import PARTITION_REL

PROTOCOL_REL = 'configs/modeling/four_arch_predictions_protocol_v1.json'
TRAIN_REL = 'data/interim/modeling/reports/four_arch_extension_training_v1'
OUTPUTS = ('identity.json', 'protocol.json', 'metadata_partition.json', 'runtime_contracts.json', 'completion.json')


def preflight(root, payload):
    root, payload = Path(root), Path(payload); p = read_json(payload / PROTOCOL_REL)
    if p['protocol_id'] != 'four_arch_predictions_v1' or p['status'] != 'frozen_target_free_generation' or p['optimizer_steps'] or p['target_views_permitted'] or p['validation_used'] or p['final_test_access_permitted']:
        raise ValueError('Prediction scope differs')
    for name, expected in p['payload_dependency_sha256'].items():
        if sha256(payload / name) != expected: raise ValueError('Prediction payload changed: ' + name)
    training, scopes = train_preflight(root, payload)
    report = read_json(payload / TRAIN_REL / 'report.json')
    if sha256(payload / TRAIN_REL / 'report.json') != p['training_report_sha256'] or report['status'] != 'completed_four_arch_extension_training_v1':
        raise ValueError('Completed training evidence differs')
    partition = read_json(payload / PARTITION_REL)
    if partition['example_count'] != 628 or partition['numeric_target_views'] != 0 or sha256(payload / PARTITION_REL) != p['partition_sha256']:
        raise ValueError('Metadata-only partition changed')
    return p, training, report, scopes


def predict_point(torch, np, model, condition, scaler, meta, inputs):
    from multistation_dataset import CHANNEL_CODES
    from station_holdout_prediction_artifacts_v1 import target_layout
    layout = target_layout(meta, inputs); indices = np.asarray([i for key, i in layout], dtype=np.int64); channels = indices % 5
    if tuple(condition.shape) != (1, 25, inputs.shape[0]) or not torch.isfinite(condition).all() or not torch.all(condition[:, :5][condition[:, 5:10] == 0] == 0):
        raise ValueError('Invalid target-free condition')
    with torch.no_grad(): prediction = model(condition)
    if tuple(prediction.shape) != (1, 5, inputs.shape[0]) or not torch.isfinite(prediction).all(): raise ValueError('Invalid point output')
    scaled = prediction[0].detach().cpu().numpy().transpose(1, 0).reshape(-1)[indices].astype(np.float64)
    params = scaler.parameters_by_channel
    if any(params[c].transform != 'identity' or params[c].scale <= 0 for c in CHANNEL_CODES): raise ValueError('Expected identity robust scaler')
    centers = np.asarray([params[c].center for c in CHANNEL_CODES]); scales = np.asarray([params[c].scale for c in CHANNEL_CODES])
    physical = scaled * scales[channels] + centers[channels]
    if not np.isfinite(physical).all(): raise ValueError('Nonfinite physical predictions')
    for c in sorted(set(channels.tolist())):
        i = next(i for i, code in enumerate(channels) if code == c); small = [0.] * 5; selected = [0] * 5
        small[c] = float(scaled[i]); selected[c] = 1
        if not math.isclose(scaler.inverse_predictions(small, CHANNEL_CODES, include_mask=selected)[c], float(physical[i]), rel_tol=1e-12, abs_tol=1e-12):
            raise AssertionError('Physical inverse differs from scaler API')
    return np.asarray(physical, dtype='<f8')


def runtime_checks(torch, np):
    from multistation_dataset import CHANNEL_CODES, ModelInputs
    from multistation_scaling import ChannelScaler, MultistationScaler
    from multistation_torch_data import collate_model_inputs
    from interpolation_anchored_models_v1 import visible_anchor
    params = {c: ChannelScaler('identity', 10. * (i + 1), float(i + 2)) for i, c in enumerate(CHANNEL_CODES)}
    scaler = MultistationScaler('synthetic', CHANNEL_CODES, params, 'synthetic')
    values = array.array('d', [params[c].center + params[c].scale * (7 + 2 * i) for t in range(3) for i, c in enumerate(CHANNEL_CODES)])
    visible = bytearray([1] * 15); artificial = bytearray(15)
    for i in range(5, 10): values[i] = float('nan'); visible[i] = 0; artificial[i] = 1
    inputs = ModelInputs((3, 5), CHANNEL_CODES, values, visible, artificial, bytearray(15), bytearray(15))
    meta = {'station_id': 'SYNTHETIC', 'example_id': 'synthetic_inverse', 'window_steps': 3, 'window_start_utc': '2020-01-01T00:00:00Z',
        'mask_start_utc': '2020-01-01T00:15:00Z', 'masked_steps_per_channel': 1, 'parameter_codes': list(reversed(CHANNEL_CODES))}
    class Oracle:
        def __call__(self, condition): return visible_anchor(condition).values + .25 * condition[:, 10:15]
    output = predict_point(torch, np, Oracle(), collate_model_inputs([inputs], scaler).to('cuda:0'), scaler, meta, inputs)
    expected = np.asarray([params[c].center + params[c].scale * (7 + 2 * i + .25) for i, c in enumerate(CHANNEL_CODES)])
    np.testing.assert_array_equal(output, expected)
    return {'status': 'passed_four_arch_prediction_inverse_v1', 'all_five_channel_order_mask_offset_and_center_once': True,
        'anchor_added_by_generator': False, 'real_target_views': 0, 'optimizer_steps': 0}


def package_results(output, report):
    output = Path(output); temp = output / 'results.zip.tmp'
    if [a['path'] for a in report['output_artifacts']] != list(OUTPUTS): raise ValueError('Prediction result allowlist differs')
    with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in ('report.json', *OUTPUTS): z.write(output / name, arcname=name)
    temp.replace(output / 'results.zip')


def run(root, payload, output_dir, *, preflight_only=False):
    root, payload, runs = Path(root).resolve(), Path(payload).resolve(), Path(output_dir).resolve()
    print('Checking completed30-model training and the frozen313/315 window-disjoint metadata partition...', flush=True)
    p, training, report, metadata_scopes = preflight(root, payload)
    if preflight_only: return {'status': 'passed_four_arch_predictions_preflight_v1', 'new_point_groups': 50, 'target_views': 0, 'optimizer_steps': 0}
    import numpy as np
    import torch
    from multistation_dataset import MultistationMaskedDataset
    from multistation_torch_data import collate_model_inputs
    from four_arch_experts_v1 import make_expert
    from hybrid_nested_data_v1 import Fit3Scaler
    from station_holdout_pilot_contract_v1 import verified_checkpoint_marker
    from train_interpolation_anchor_pilot_v1 import model_digest
    environment = {'python': platform.python_version(), 'numpy': np.__version__, 'torch': str(torch.__version__),
        'cuda': torch.version.cuda, 'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    if not environment['python'].startswith('3.13.') or any(environment[k] != report['environment'][k] for k in ('numpy', 'torch', 'cuda', 'gpu_name')):
        raise RuntimeError('Use existing Colab3.13.x/NumPy2.1.3/Torch2.11.0/TeslaT4; no pip changes')
    torch.set_num_threads(2); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    protocol_sha = sha256(payload / PROTOCOL_REL); output = runs / ('four_arch_predictions_v1_' + protocol_sha[:12])
    if root == output or root in output.parents or payload == output or payload in output.parents: raise ValueError('Prediction output must be separate')
    identity = {'contract_id': 'four_arch_predictions_run_v1', 'protocol_sha256': protocol_sha, 'payload_manifest_sha256': sha256(payload / 'payload_manifest.json'),
        'training_report_sha256': p['training_report_sha256'], 'environment': environment}
    if (output / 'identity.json').exists() and read_json(output / 'identity.json') != identity: raise ValueError('Prediction identity differs')
    if not (output / 'identity.json').exists(): atomic_json(output / 'identity.json', identity)
    identity_sha = sha256(output / 'identity.json')
    for name, source in (('protocol.json', payload / PROTOCOL_REL), ('metadata_partition.json', payload / PARTITION_REL)):
        if (output / name).exists() and (output / name).read_bytes() != source.read_bytes(): raise ValueError('Committed output copy differs')
        if not (output / name).exists(): (output / name).write_bytes(source.read_bytes())
    train_run = runs / p['training_run_name']
    if sha256(train_run / 'report.json') != p['training_report_sha256'] or sha256(train_run / 'identity.json') != report['identity_sha256']:
        raise ValueError('Drive training report/identity changed')
    if (output / 'report.json').exists():
        done = read_json(output / 'report.json')
        if done['status'] != 'completed_four_arch_target_free_predictions_v1' or done['identity_sha256'] != identity_sha or any(sha256(output / a['path']) != a['sha256'] for a in done['output_artifacts']): raise ValueError('Completed predictions changed')
        verify_artifacts(output, done['artifacts'])
        for r in report['records']:
            if sha256(r['checkpoint']) != r['checkpoint_sha256']: raise ValueError('Source checkpoint changed')
        package_results(output, done); return done
    runtime = runtime_checks(torch, np); atomic_json(output / 'runtime_contracts.json', runtime)
    base = MultistationMaskedDataset(root, 'train'); scopes = scopes_for(base, root, payload, training)
    old_inner_training = read_json(payload / 'configs/modeling/hybrid_inner_components_protocol_v1.json')
    inner = inner_contexts(base, {k: v for k, v in scopes.items() if k.startswith('fit3_')}, old_inner_training, payload)
    outer = outer_contexts(root, payload); artifacts = []; checkpoints = {}; resumed = 0
    deny = PermissionError('All numeric target views/full examples sealed during new point generation')
    with patch.object(base, 'loss_targets_at', side_effect=deny), patch.object(MultistationMaskedDataset, '__getitem__', side_effect=deny):
        print('Verifying all30 checkpoint bytes/state/provenance before any real predictions...', flush=True)
        for n, entry in enumerate(training['scopes'], 1):
            batches = read_json(payload / entry['schedule'])['batches']
            for kind in MODELS:
                record = next(r for r in report['records'] if (r['scope_id'], r['model']) == (entry['scope_id'], kind))
                binding = checkpoint_binding(training, entry, kind, report['protocol_sha256'], report['identity_sha256'])
                folder = train_run / entry['scope_id'] / kind; marker = verified_checkpoint_marker(folder, binding)
                if marker is None or marker['step'] != 2000 or marker['checkpoint_sha256'] != record['checkpoint_sha256']: raise ValueError('Terminal marker differs')
                path = folder / marker['checkpoint_file']; saved = torch.load(path, map_location='cpu', weights_only=True)
                validate_checkpoint(saved, binding, batches)
                if saved['step'] != 2000 or saved['model_state_sha256'] != record['model_state_sha256'] or saved['initial_state_sha256'] != record['initial_state_sha256'] or model_digest(saved['model_state_dict']) != record['model_state_sha256'] or not all(torch.isfinite(v).all() for v in saved['model_state_dict'].values()):
                    raise ValueError('Terminal model state differs')
                checkpoints[entry['scope_id'], kind] = {'record': record, 'state': saved['model_state_dict']}; del saved
            print(f'Checkpoint scopes verified: {n}/15.', flush=True)
        for entry in training['scopes']:
            view = scopes[entry['scope_id']]
            if entry['kind'] == 'fit3':
                scaler = Fit3Scaler.from_report(payload / entry['scaler'], view, entry['scaler_sha256'])
                frames = [(f'inner/{v.assignment["outer_id"]}/{v.assignment["inner_heldout_station_id"]}', v.metas) for v in inner if v.fit.pool_id == entry['scope_id']]
            else:
                scaler = FoldScaler.from_report(payload / entry['scaler'], view, 'robust_iqr_global_pooled', expected_sha256=entry['scaler_sha256'])
                c = next(c for c in outer if c['spec'].fold_id == entry['scope_id']); frames = [(f'outer/{entry["scope_id"]}', c['metas'])]
            for kind in MODELS:
                model = None; info = checkpoints[entry['scope_id'], kind]
                for relative, metas in frames:
                    binding = {'generation_identity_sha256': identity_sha, 'training_report_sha256': p['training_report_sha256'],
                        'scope_id': entry['scope_id'], 'model': kind, 'checkpoint_sha256': info['record']['checkpoint_sha256'],
                        'model_state_sha256': info['record']['model_state_sha256'], 'scaler_sha256': entry['scaler_sha256'], 'frame_sha256': digest_json(metas)}
                    folder = output / relative / kind; existing = load_group(np, folder, metas, binding)
                    if existing is None:
                        if (output / 'completion.json').exists(): raise ValueError('Completed predictions missing group; restore artifacts')
                        if model is None:
                            model = make_expert(kind, training['new_architecture_settings']).to('cuda:0'); model.load_state_dict(info['state']); model.eval()
                        values = {}; started = time.perf_counter()
                        for i, meta in enumerate(metas):
                            inputs = base.model_inputs_at(meta['source_dataset_index']); condition = collate_model_inputs([inputs], scaler).to('cuda:0')
                            values[meta['example_id']] = predict_point(torch, np, model, condition, scaler, meta, inputs)
                            if (i + 1) % 10 == 0 or i + 1 == len(metas): print(f'{relative}/{kind}: {i+1}/{len(metas)} points; {time.perf_counter()-started:.1f}s; targets sealed.', flush=True)
                        existing = commit(np, folder, metas, binding, values); del values
                    else: resumed += 1
                    mf, values = existing
                    artifacts.append({'group': relative, 'scope_id': entry['scope_id'], 'model': kind,
                        'manifest': str((folder / 'prediction_manifest.json').relative_to(output)).replace(chr(92), '/'),
                        'manifest_sha256': sha256(folder / 'prediction_manifest.json'), 'prediction_sha256': mf['prediction_sha256'],
                        'row_count': mf['frame']['row_count'], 'example_count': len(metas), 'binding': binding})
                    del values, existing
                    print(f'Point groups committed: {len(artifacts)}/50; all targets sealed.', flush=True)
                if model is not None:
                    if model_digest(model) != info['record']['model_state_sha256']: raise AssertionError('Inference changed model state')
                    del model; torch.cuda.empty_cache()
        if len(artifacts) != 50 or sum(a['example_count'] for a in artifacts) != 6284 or sum(a['row_count'] for a in artifacts) != 4973040:
            raise ValueError('Incomplete new component prediction frame')
        verify_artifacts(output, artifacts)
        for r in report['records']:
            if sha256(r['checkpoint']) != r['checkpoint_sha256']: raise ValueError('Checkpoint changed during prediction')
    completion = {'contract_id': 'four_arch_all_new_points_before_targets_v1', 'identity_sha256': identity_sha,
        'training_report_sha256': p['training_report_sha256'], 'artifacts': artifacts, 'new_group_count': 50,
        'inner_unique_masks': 628, 'outer_unique_masks': 630, 'prediction_case_count': 6284, 'prediction_row_count': 4973040, 'targets_accessed': False}
    if (output / 'completion.json').exists() and read_json(output / 'completion.json') != completion: raise ValueError('Prediction completion changed')
    if not (output / 'completion.json').exists(): atomic_json(output / 'completion.json', completion)
    result = {'status': 'completed_four_arch_target_free_predictions_v1', 'identity_sha256': identity_sha, 'protocol_sha256': protocol_sha,
        'training_report_sha256': p['training_report_sha256'], 'completion_sha256': sha256(output / 'completion.json'),
        'environment': environment, 'checkpoint_bytes_verified': 30, 'new_point_groups': 50, 'prediction_case_count': 6284,
        'prediction_row_count': 4973040, 'resumed_group_count': resumed, 'artifacts': artifacts, 'optimizer_steps': 0,
        'new_diffusion_draws': 0, 'targets_accessed': False, 'hybrid_weights_fitted': False, 'validation_used': False, 'final_test_used': False,
        'output_artifacts': [{'path': name, 'sha256': sha256(output / name)} for name in OUTPUTS],
        'report': str(output / 'report.json'), 'results_archive': str(output / 'results.zip')}
    atomic_json(output / 'report.json', result); package_results(output, result); return result
