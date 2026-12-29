"""Bind completed new training and metadata split to target-free generation."""
import argparse
import json
import zipfile
from pathlib import Path
from station_holdout_development_v1 import read_json, sha256, atomic_json
from audit_four_arch_training_v1 import validate, REPORT_REL as TRAIN_REL
from prepare_four_arch_partition_v1 import build as partition, PARTITION_REL
from generate_four_arch_predictions_v1 import PROTOCOL_REL, preflight
from build_station_holdout_pilot_bundle_v1 import BOOTSTRAP
from validate_python_global_names_v1 import validate_file

BUNDLE_REL = 'dist/CEVRE_PRO_four_arch_predictions_v1.pyz'
CODE = ('audit_four_arch_training_v1.py', 'prepare_four_arch_partition_v1.py', 'four_arch_fusion_math_v1.py',
    'four_arch_prediction_artifacts_v1.py', 'generate_four_arch_predictions_v1.py', 'build_four_arch_predictions_bundle_v1.py')


def bootstrap():
    s = BOOTSTRAP.replace('from train_station_holdout_pilot_v1 import run', 'from generate_four_arch_predictions_v1 import run')
    s = s.replace('CEVRE_PRO_pilot_v1_', 'CEVRE_PRO_four_arch_predictions_v1_').replace('pilot_bundle_v1', 'four_arch_predictions_bundle_v1')
    first = s.index("fields=('status'"); last = s.index('print(json.dumps', first)
    return s[:first] + "fields=('status','checkpoint_bytes_verified','new_point_groups','prediction_case_count','prediction_row_count','resumed_group_count','optimizer_steps','new_diffusion_draws','targets_accessed','hybrid_weights_fitted','validation_used','final_test_used','report','results_archive')\n" + s[last:]


def run(root):
    root = Path(root).resolve(); assets, audit = validate(root, root / TRAIN_REL / 'results.zip')
    if audit != read_json(root / TRAIN_REL / 'archive_validation.json'): raise ValueError('Completed training audit changed')
    split = partition(root); training = read_json(root / TRAIN_REL / 'report.json')
    release = read_json(root / 'dist/four_arch_extension_training_v1_release.json')
    if sha256(root / release['package']) != release['package_sha256']: raise ValueError('Frozen training package changed')
    with zipfile.ZipFile(root / release['package']) as z: old = json.loads(z.read('payload_manifest.json'))
    files = set(old['file_sha256']) | {*(f'src/modeling/{n}' for n in CODE), PARTITION_REL,
        'configs/modeling/four_arch_fusion_design_v1.json', *(f'{TRAIN_REL}/{n}' for n in (*assets, 'archive_validation.json'))}
    for name in files:
        if name.endswith('.py'): validate_file(root / name)
    p = {'protocol_id': 'four_arch_predictions_v1', 'status': 'frozen_target_free_generation',
        'purpose': 'Generate only newly trained BiGRU/Transformer inner/outer physical point predictions; no training or label reads. Existing TCN/diffusion forecasts will be reused in the later fusion stage.',
        'training_report_sha256': audit['report_sha256'], 'training_identity_sha256': audit['identity_sha256'],
        'training_run_name': training['report'].split('/')[-2], 'partition_sha256': sha256(root / PARTITION_REL),
        'payload_dependency_sha256': {n: sha256(root / n) for n in sorted(files)},
        'expected_counts': {'checkpoint_count': 30, 'fit3_checkpoint_count': 20, 'fit4_checkpoint_count': 10,
            'new_inner_point_groups': 40, 'new_outer_point_groups': 10, 'new_point_groups': 50,
            'unique_inner_masks': 628, 'unique_outer_masks': 630, 'prediction_case_count': 6284, 'prediction_row_count': 4973040},
        'metadata_partition': {'selection_examples': split['example_role_counts']['weight_selection'],
            'calibration_examples': split['example_role_counts']['interval_calibration'], 'window_overlap_components': split['overlap_component_count'],
            'seed': split['seed'], 'selection_uses_numeric_targets': False},
        'model_coordinates': 'Each new model returns absolute_scaled. Do not add anchor in generator; apply exactly one FIT3/FIT4 physical inverse.',
        'storage': '50 atomic group NPY arrays, float64 physical points in canonical mask-time/channel order. Deterministic points do not receive invented draws.',
        'resume': 'Verify manifest/binding/NPY SHA/dtype/shape/finite on each committed group. Interrupted uncommitted group is regenerated; never overwrite a committed changed group.',
        'runtime_gate': 'Five-channel synthetic point inverse validates canonical target offset, anchor once and physical center once before any real inputs.',
        'compatible_environment': 'Torch/CUDA/NumPy/GPU exact to completed training; Python3.13.x allowed and recorded. No pip changes.',
        'target_views_permitted': 0, 'optimizer_steps': 0, 'new_diffusion_draws': 0, 'hybrid_weights_fitted': False,
        'calibration_fitted': False, 'candidate_quality_scored': False, 'validation_used': False, 'final_test_access_permitted': False}
    atomic_json(root / PROTOCOL_REL, p); preflight(root, root); files.add(PROTOCOL_REL)
    manifest = {'contract_id': 'four_arch_predictions_bundle_v1', 'protocol_sha256': sha256(root / PROTOCOL_REL),
        'file_sha256': {n: sha256(root / n) for n in sorted(files)}}
    content = {n: (root / n).read_bytes() for n in sorted(files)}
    content['payload_manifest.json'] = (json.dumps(manifest, ensure_ascii=False, indent=2) + '\n').encode(); content['__main__.py'] = bootstrap().encode()
    with zipfile.ZipFile(root / BUNDLE_REL, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for n, raw in content.items():
            info = zipfile.ZipInfo(n, date_time=(2026, 12, 14, 0, 0, 0)); info.compress_type = zipfile.ZIP_DEFLATED; info.external_attr = 0o100644 << 16
            z.writestr(info, raw)
    result = {'status': 'ready_four_arch_target_free_predictions_v1_execution_pending', 'package': BUNDLE_REL,
        'package_sha256': sha256(root / BUNDLE_REL), 'package_bytes': (root / BUNDLE_REL).stat().st_size, 'payload_file_count': len(files),
        'protocol': PROTOCOL_REL, 'protocol_sha256': sha256(root / PROTOCOL_REL), 'training_report_sha256': audit['report_sha256'],
        'partition_sha256': sha256(root / PARTITION_REL), **p['expected_counts'], 'optimizer_steps_executed_locally': 0,
        'target_views_opened_locally': 0, 'validation_used': False, 'final_test_used': False}
    atomic_json(root / 'dist/four_arch_predictions_v1_release.json', result); print(json.dumps(result, indent=2)); return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2]); run(parser.parse_args().root)
