"""Reconstruct50 compact prediction manifests from frozen masks/checkpoints."""
import argparse
import json
import zipfile
from pathlib import Path
from station_holdout_development_v1 import read_json, sha256, digest_json
from generate_four_arch_predictions_v1 import preflight, PROTOCOL_REL, OUTPUTS, TRAIN_REL
from four_arch_prediction_artifacts_v1 import frame
from four_arch_training_contract_v1 import MODELS
from hybrid_inner_prediction_artifacts_v1 import contexts as inner_contexts
from hybrid_outer_application_v1 import outer_contexts
from prepare_four_arch_partition_v1 import PARTITION_REL
from audit_hybrid_inner_development_archive_v1 import encoded, digest

REPORT_REL = 'data/interim/modeling/reports/four_arch_predictions_v1'


def frames_for(root, payload, training, scopes):
    base = next(v.base for k, v in scopes.items() if k.startswith('fit3_'))
    old = read_json(Path(payload) / 'configs/modeling/hybrid_inner_components_protocol_v1.json')
    inner = inner_contexts(base, {k: v for k, v in scopes.items() if k.startswith('fit3_')}, old, payload)
    outer = outer_contexts(root, payload)
    frames = []
    for entry in training['scopes']:
        if entry['kind'] == 'fit3':
            parts = [(f'inner/{v.assignment["outer_id"]}/{v.assignment["inner_heldout_station_id"]}', v.metas) for v in inner if v.fit.pool_id == entry['scope_id']]
        else:
            c = next(c for c in outer if c['spec'].fold_id == entry['scope_id']); parts = [(f'outer/{entry["scope_id"]}', c['metas'])]
        for kind in MODELS:
            for relative, metas in parts: frames.append((entry, kind, relative, metas))
    return inner, outer, frames


def validate(root, source):
    root, source = Path(root), Path(source); p, training, trained, scopes = preflight(root, root)
    release = read_json(root / 'dist/four_arch_predictions_v1_release.json')
    if sha256(root / release['package']) != release['package_sha256'] or sha256(root / PROTOCOL_REL) != release['protocol_sha256']:
        raise ValueError('Frozen prediction release changed')
    with zipfile.ZipFile(root / release['package']) as z:
        payload_raw = z.read('payload_manifest.json'); manifest = json.loads(payload_raw)
        for name, h in manifest['file_sha256'].items():
            if sha256(root / name) != h or digest(z.read(name)) != h: raise ValueError('Frozen prediction payload changed')
    files = ('report.json', *OUTPUTS)
    with zipfile.ZipFile(source) as z:
        if len(z.namelist()) != 6 or set(z.namelist()) != set(files) or any(i.file_size > 1_000_000 for i in z.infolist()) or z.testzip() is not None:
            raise ValueError('Unexpected prediction ZIP members/CRC/size')
        assets = {n: z.read(n) for n in files}
    report, identity = json.loads(assets['report.json']), json.loads(assets['identity.json']); env = identity['environment']
    if not env['python'].startswith('3.13.') or any(env[k] != trained['environment'][k] for k in ('numpy', 'torch', 'cuda', 'gpu_name')):
        raise ValueError('Compatible inference environment differs')
    expected_identity = {'contract_id': 'four_arch_predictions_run_v1', 'protocol_sha256': sha256(root / PROTOCOL_REL),
        'payload_manifest_sha256': digest(payload_raw), 'training_report_sha256': p['training_report_sha256'], 'environment': env}
    if identity != expected_identity or assets['identity.json'] != encoded(identity) or assets['protocol.json'] != (root / PROTOCOL_REL).read_bytes():
        raise ValueError('Prediction identity/protocol differs')
    if assets['metadata_partition.json'] != (root / PARTITION_REL).read_bytes(): raise ValueError('Frozen partition changed')
    flags = {'status': 'completed_four_arch_target_free_predictions_v1', 'identity_sha256': digest(assets['identity.json']),
        'protocol_sha256': sha256(root / PROTOCOL_REL), 'training_report_sha256': p['training_report_sha256'],
        'completion_sha256': digest(assets['completion.json']), 'environment': env, 'checkpoint_bytes_verified': 30,
        'new_point_groups': 50, 'prediction_case_count': 6284, 'prediction_row_count': 4973040,
        'optimizer_steps': 0, 'new_diffusion_draws': 0, 'targets_accessed': False, 'hybrid_weights_fitted': False,
        'validation_used': False, 'final_test_used': False}
    if any(report.get(k) != v for k, v in flags.items()) or type(report['resumed_group_count']) is not int or not 0 <= report['resumed_group_count'] <= 50:
        raise ValueError('Completed prediction scope differs')
    if [a['path'] for a in report['output_artifacts']] != list(OUTPUTS) or any(digest(assets[a['path']]) != a['sha256'] for a in report['output_artifacts']):
        raise ValueError('Prediction output hashes differ')
    run = '/content/drive/MyDrive/CEVRE_PRO_COLAB_RUNS/four_arch_predictions_v1_' + report['protocol_sha256'][:12]
    if report['report'] != run + '/report.json' or report['results_archive'] != run + '/results.zip': raise ValueError('Prediction run path differs')
    runtime = {'status': 'passed_four_arch_prediction_inverse_v1', 'all_five_channel_order_mask_offset_and_center_once': True,
        'anchor_added_by_generator': False, 'real_target_views': 0, 'optimizer_steps': 0}
    if json.loads(assets['runtime_contracts.json']) != runtime: raise ValueError('Mandatory physical inverse runtime differs')
    inner, outer, frames = frames_for(root, root, training, scopes); artifacts = []
    if len(report['artifacts']) != 50: raise ValueError('Need50 point groups')
    for entry, kind, relative, metas in frames:
        a = report['artifacts'][len(artifacts)]
        checkpoint = next(r for r in trained['records'] if (r['scope_id'], r['model']) == (entry['scope_id'], kind))
        binding = {'generation_identity_sha256': report['identity_sha256'], 'training_report_sha256': p['training_report_sha256'],
            'scope_id': entry['scope_id'], 'model': kind, 'checkpoint_sha256': checkpoint['checkpoint_sha256'],
            'model_state_sha256': checkpoint['model_state_sha256'], 'scaler_sha256': entry['scaler_sha256'], 'frame_sha256': digest_json(metas)}
        mf = {'contract_id': 'four_arch_target_free_point_group_v1', 'binding': binding, 'frame': frame(metas),
            'coordinates': 'physical_raw', 'dtype': '<f8', 'prediction_sha256': a['prediction_sha256'], 'targets_accessed': False}
        wanted = {'group': relative, 'scope_id': entry['scope_id'], 'model': kind, 'manifest': f'{relative}/{kind}/prediction_manifest.json',
            'manifest_sha256': digest(encoded(mf)), 'prediction_sha256': a['prediction_sha256'],
            'row_count': mf['frame']['row_count'], 'example_count': len(metas), 'binding': binding}
        if a != wanted: raise ValueError('Compact group checkpoint/scaler/frame binding does not reconstruct')
        artifacts.append(wanted)
    completion = {'contract_id': 'four_arch_all_new_points_before_targets_v1', 'identity_sha256': report['identity_sha256'],
        'training_report_sha256': p['training_report_sha256'], 'artifacts': artifacts, 'new_group_count': 50,
        'inner_unique_masks': 628, 'outer_unique_masks': 630, 'prediction_case_count': 6284, 'prediction_row_count': 4973040, 'targets_accessed': False}
    if json.loads(assets['completion.json']) != completion: raise ValueError('All-new-forecasts target gate differs')
    if sum(a['row_count'] for a in artifacts) != 4973040 or sum(a['example_count'] for a in artifacts) != 6284: raise ValueError('Prediction grid totals differ')
    result = {'status': 'passed_four_arch_prediction_archive_v1', 'source_zip_sha256': sha256(source),
        'report_sha256': digest(assets['report.json']), 'identity_sha256': report['identity_sha256'],
        'protocol_sha256': report['protocol_sha256'], 'completion_sha256': report['completion_sha256'], 'output_hashes_verified': 5,
        'new_group_manifests_reconstructed': 50, 'checkpoint_bindings_reconstructed': 30,
        'prediction_case_count': 6284, 'prediction_row_count': 4973040, 'partition_selection_examples': 313,
        'partition_calibration_examples': 315, 'raw_point_array_and_checkpoint_bytes_verified_locally': False,
        'candidate_quality_scored': False, 'target_views_opened_locally': 0, 'optimizer_steps': 0, 'validation_used': False, 'final_test_used': False}
    return assets, result


def archive(root, source):
    assets, result = validate(root, source); folder = Path(root) / REPORT_REL; folder.mkdir(parents=True, exist_ok=True)
    outputs = {**assets, 'results.zip': Path(source).read_bytes(), 'archive_validation.json': encoded(result)}
    for name, raw in outputs.items():
        if (folder / name).exists() and (folder / name).read_bytes() != raw: raise ValueError('Existing prediction archive differs')
    for name, raw in outputs.items():
        if not (folder / name).exists(): (folder / name).write_bytes(raw)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('archive', type=Path)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2]); args = parser.parse_args()
    print(json.dumps(archive(args.root, args.archive), indent=2))
