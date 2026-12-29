"""Freeze the larger all-five TRAIN budget and build one self-contained Colab upload."""
import argparse
import json
import zipfile
from pathlib import Path
from station_holdout_development_v1 import read_json, sha256, atomic_json
from station_holdout_pilot_contract_v1 import metadata_train
from build_station_holdout_pilot_bundle_v1 import BOOTSTRAP
from validate_python_global_names_v1 import validate_file
from four_arch_full_training_contract_v1 import PROTOCOL_REL, ARTIFACT_REL, MODELS, schedule, transfer_rules, preflight
from audit_four_arch_development_v1 import REPORT_REL

BUNDLE_REL = 'dist/CEVRE_PRO_four_arch_full_train_v1.pyz'
CODE = ('four_arch_full_training_contract_v1.py', 'train_four_arch_full_v1.py', 'build_four_arch_full_training_bundle_v1.py', 'audit_four_arch_development_v1.py')


def bootstrap():
    s = BOOTSTRAP.replace('from train_station_holdout_pilot_v1 import run', 'from train_four_arch_full_v1 import run')
    s = s.replace('CEVRE_PRO_pilot_v1_', 'CEVRE_PRO_four_arch_full_train_v1_').replace('pilot_bundle_v1', 'four_arch_full_training_bundle_v1')
    start = s.index("fields=('status'"); end = s.index('print(json.dumps', start)
    return s[:start]+"fields=('status','completed_model_count','optimizer_steps_per_model','total_retained_optimizer_steps','final_full_training_completed','heldout_inference_performed','validation_used','final_test_used','final_freeze_manifest_created','report','results_archive')\n"+s[end:]


def run(root):
    root = Path(root).resolve()
    report = read_json(root/REPORT_REL/'report.json'); audit = read_json(root/REPORT_REL/'archive_validation.json')
    if (audit['status'] != 'passed_four_arch_development_archive_v1' or sha256(root/REPORT_REL/'report.json') != audit['report_sha256']
        or any(sha256(root/REPORT_REL/a['path']) != a['sha256'] for a in report['output_artifacts'])): raise ValueError('Completed development evidence changed')
    release = read_json(root/'dist/four_arch_development_v1_release.json')
    if sha256(root/release['package']) != release['package_sha256']: raise ValueError('Published package changed')
    with zipfile.ZipFile(root/release['package']) as z: old = json.loads(z.read('payload_manifest.json'))
    files = set(old['file_sha256']) | {*(f'src/modeling/{n}' for n in CODE)}
    files.update(f'{REPORT_REL}/{n}' for n in ('report.json', 'archive_validation.json', *(a['path'] for a in report['output_artifacts'])))
    base = metadata_train(root); seed = 2026121403
    schedule_rel = ARTIFACT_REL+'/schedule.json'; rules_rel = ARTIFACT_REL+'/fusion_transfer.json'
    params_rel = REPORT_REL+'/fusion_parameters.json'
    atomic_json(root/schedule_rel, schedule(base, seed=seed)); atomic_json(root/rules_rel, transfer_rules(read_json(root/params_rel)))
    files.update((schedule_rel, rules_rel))
    for name in files:
        if name.endswith('.py'): validate_file(root/name)
    old_p = read_json(root/'configs/modeling/interpolation_anchor_pilot_protocol_v1.json')
    new_p = read_json(root/'configs/modeling/four_arch_extension_training_protocol_v1.json')
    scaler = 'data/interim/modeling/multistation_train_scaler_candidates_v1.json'
    files.add(scaler)
    p = {'protocol_id': 'four_arch_full_training_v1', 'status': 'frozen_training_only',
        'purpose': 'Fresh final-budget fitting of all four required architecture families on all five TRAIN stations. No validation/final-test inference or targets.',
        'payload_dependency_sha256': {n: sha256(root/n) for n in sorted(files)},
        'frozen_dependency_sha256': old_p['frozen_dependency_sha256'], 'models': list(MODELS),
        'train_station_ids': sorted(base.stations), 'train_mask_universe_count': len(base.examples),
        'steps_per_model': 20000, 'total_retained_optimizer_steps': 80000,
        'schedule': schedule_rel, 'schedule_sha256': sha256(root/schedule_rel), 'schedule_seed': seed,
        'sampling': 'Shared deterministic family-balanced batches; station/pattern/duration/example hierarchy, replacement, batch2. Partial-channel Bad River retains only eligible observed channels. No exhaustive-pass claim.',
        'scaler_report': scaler, 'scaler_report_sha256': sha256(root/scaler), 'scaler_candidate': 'robust_iqr_global_pooled',
        'scaler_choice': 'All-five TRAIN pooled eligible cells only; selected for this final-budget candidate, not claimed best per channel.',
        'inner_parameters': params_rel, 'fusion_transfer': rules_rel, 'fusion_transfer_sha256': sha256(root/rules_rel),
        'development_report_sha256': audit['report_sha256'], 'backbone': old_p['backbone'], 'diffusion': old_p['diffusion'],
        'new_architecture_settings': new_p['new_architecture_settings'], 'window_lengths': [288, 1344, 2880],
        'initialization_seeds': dict(zip(MODELS, (2026121411, 2026121412, 2026121413, 2026121414))), 'noise_seed': 2026121415,
        'training': {'batch_size': 2, 'optimizer': 'AdamW', 'learning_rate': .001, 'weight_decay': .0001,
            'betas': [.9, .999], 'epsilon': 1e-8, 'foreach': False, 'gradient_clip_global_norm': 1.,
            'dtype': 'float32', 'amp': False, 'tf32': False, 'checkpoint_interval': 250, 'log_interval': 50,
            'memory_cap_bytes': 2147483648, 'first_step_seconds_cap': 5., 'early_stopping': False,
            'checkpoint_selection': 'Fixed terminal20000 only; no validation or training-loss winner.',
            'resume': 'Committed SHA-bound model/optimizer/Torch/CUDA/noise RNG and exact schedule. Recompute only uncommitted steps; no warm start from development models.'},
        'fusion_decision': 'Retain predeclared weighted four-family primary; arithmetic mean of five inner-fitted rules, every member >=0.1. No switch based on exploratory outer scores.',
        'calibration_transfer_limit': '2000-step FIT3 signed empirical deltas averaged and transferred to 20000-step all-five models; distribution shift exists. No guaranteed coverage. Must report final measured coverage and width.',
        'next_evaluation': {'not_executed_by_this_package': True, 'diffusion_draws': 100, 'diffusion_steps': 50, 'sample_chunk_size': 8,
            'final_test_metadata_cap_per_pattern_duration': 2, 'selection_seed': 2026121416,
            'scope': 'Predeclared bounded subset, not full46608 final benchmark. Actual frame and all checkpoint/scaler/metric/postprocessing hashes must enter a valid final-freeze manifest before opening California.',
            'references': ['interpolation', *MODELS], 'primary': 'four_weighted_adjusted',
            'post_test_tuning': False},
        'final_full_training_completed': False, 'final_freeze_manifest_created': False,
        'heldout_inference_permitted': False, 'validation_used': False, 'final_test_access_permitted': False}
    atomic_json(root/PROTOCOL_REL, p); preflight(root, root); files.add(PROTOCOL_REL)
    manifest = {'contract_id': 'four_arch_full_training_bundle_v1', 'protocol_sha256': sha256(root/PROTOCOL_REL),
        'file_sha256': {n: sha256(root/n) for n in sorted(files)}}
    content = {n: (root/n).read_bytes() for n in sorted(files)}
    content['payload_manifest.json'] = (json.dumps(manifest, ensure_ascii=False, indent=2)+'\n').encode(); content['__main__.py'] = bootstrap().encode()
    with zipfile.ZipFile(root/BUNDLE_REL, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, raw in content.items():
            info = zipfile.ZipInfo(name, date_time=(2026,12,14,0,0,0)); info.compress_type = zipfile.ZIP_DEFLATED; info.external_attr = 0o100644 << 16
            z.writestr(info, raw)
    result = {'status': 'ready_four_arch_full_training_v1_colab_execution_pending', 'package': BUNDLE_REL,
        'package_sha256': sha256(root/BUNDLE_REL), 'package_bytes': (root/BUNDLE_REL).stat().st_size, 'payload_file_count': len(files),
        'protocol': PROTOCOL_REL, 'protocol_sha256': sha256(root/PROTOCOL_REL), 'development_report_sha256': audit['report_sha256'],
        'planned_models': 4, 'steps_per_model': 20000, 'total_retained_optimizer_steps': 80000,
        'optimizer_steps_executed_locally': 0, 'final_full_training_completed': False, 'validation_used': False, 'final_test_used': False}
    atomic_json(root/'dist/four_arch_full_training_v1_release.json', result); print(json.dumps(result, indent=2)); return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2]); run(parser.parse_args().root)
