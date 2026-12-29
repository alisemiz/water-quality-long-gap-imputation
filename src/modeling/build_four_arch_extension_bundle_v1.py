"""Freeze two new architecture training scopes without changing old releases."""
import argparse
import json
import zipfile
from pathlib import Path
from station_holdout_development_v1 import read_json, sha256, atomic_json, FoldSpec, DevelopmentView
from prepare_hybrid_nested_development_v1 import metadata_plan
from four_arch_training_contract_v1 import PROTOCOL_REL, MODELS, preflight
from build_station_holdout_pilot_bundle_v1 import BOOTSTRAP
from validate_python_global_names_v1 import validate_file

BUNDLE_REL = 'dist/CEVRE_PRO_four_arch_extension_train_v1.pyz'
PLAN_REL = 'configs/modeling/four_arch_four_day_plan_v1.json'
CODE = ('four_arch_experts_v1.py', 'four_arch_training_contract_v1.py', 'train_four_arch_extension_v1.py', 'build_four_arch_extension_bundle_v1.py')


def bootstrap():
    s = BOOTSTRAP.replace('from train_station_holdout_pilot_v1 import run', 'from train_four_arch_extension_v1 import run')
    s = s.replace('CEVRE_PRO_pilot_v1_', 'CEVRE_PRO_four_arch_training_v1_').replace('pilot_bundle_v1', 'four_arch_extension_bundle_v1')
    first = s.index("fields=('status'"); last = s.index('print(json.dumps', first)
    return s[:first] + "fields=('status','completed_model_count','fit3_model_count','fit4_model_count','optimizer_steps_per_model','total_retained_optimizer_steps','heldout_targets_accessed','heldout_inference_performed','final_full_training_completed','validation_used','final_test_used','report','results_archive')\n" + s[last:]


def run(root):
    root = Path(root).resolve(); legacy = read_json(root / 'dist/centered_uncertainty_recovery_v2_1_release.json')
    if sha256(root / legacy['package']) != legacy['package_sha256']: raise ValueError('Previous release changed')
    with zipfile.ZipFile(root / legacy['package']) as z:
        manifest = json.loads(z.read('payload_manifest.json'))
        for name, expected in manifest['file_sha256'].items():
            if sha256(root / name) != expected: raise ValueError('Previous immutable dependency changed: ' + name)
    pools, _, _, _ = metadata_plan(root, root); base = next(iter(pools.values())).base
    inner = read_json(root / 'configs/modeling/hybrid_inner_components_protocol_v1.json')
    outer = read_json(root / 'configs/modeling/interpolation_anchor_pilot_protocol_v1.json')
    scopes = []
    for entry in inner['pools']:
        view = pools[entry['pool_id']]
        scopes.append({'scope_id': entry['pool_id'], 'kind': 'fit3', 'view_identity': view.identity(),
            'view_identity_sha256': view.identity_sha256, 'fit_station_ids': list(view.station_ids),
            'excluded_station_ids': sorted(set(base.stations) - set(view.station_ids)),
            'schedule': entry['schedule'], 'schedule_sha256': entry['schedule_sha256'],
            'scaler': entry['scaler_report'], 'scaler_sha256': entry['scaler_sha256'], 'initialization_seed': 2026121400 + len(scopes)})
    for entry in outer['folds']:
        view = DevelopmentView(base, FoldSpec.from_plan(root, base, entry['fold_id']), 'fit')
        scopes.append({'scope_id': entry['fold_id'], 'kind': 'fit4', 'view_identity': view.identity(),
            'view_identity_sha256': view.identity_sha256, 'fit_station_ids': list(view.station_ids),
            'excluded_station_ids': sorted(set(base.stations) - set(view.station_ids)),
            'schedule': entry['fit_schedule'], 'schedule_sha256': entry['fit_schedule_sha256'],
            'scaler': entry['scaler_report'], 'scaler_sha256': entry['scaler_report_sha256'], 'initialization_seed': 2026121400 + len(scopes)})
    files = set(manifest['file_sha256']) | {PLAN_REL, *(f'src/modeling/{n}' for n in CODE)}
    for name in files:
        if name.endswith('.py'): validate_file(root / name)
    plan = read_json(root / PLAN_REL)
    p = {'protocol_id': 'four_arch_extension_training_v1', 'status': 'frozen_training_only',
        'purpose': 'Complete genuinely distinct four-family hybrid with missing recurrent/attention experts. Fresh training only; no predictions/scoring/weight selection.',
        'four_distinct_families': plan['four_distinct_families'], 'new_models': list(MODELS),
        'steps_per_model': 2000, 'planned_models': 30, 'planned_optimizer_steps': 60000, 'scopes': scopes,
        'window_lengths': sorted({r['window_steps'] for sid, r in base.examples}),
        'new_architecture_settings': {'patch_size': 16, 'width': 64, 'gru_hidden': 32, 'transformer_layers': 2, 'heads': 4},
        'new_architecture_notes': 'Noncausal retrospective imputation. Patch stride16=4h to bound long-window compute; exact25-plane inputs, zero padding, explicit positions, decode original length, visible interpolation anchor added once. Not branded as any external paper implementation.',
        'training': {'batch_size': 2, 'learning_rate': .001, 'weight_decay': .0001, 'optimizer': 'AdamW',
            'gradient_clip': 1., 'checkpoint_interval': 250, 'log_interval': 50, 'memory_cap_bytes': 2147483648,
            'first_step_seconds_cap': 5., 'amp': False, 'dropout': 0., 'fresh_weights_only': True,
            'checkpoint_selection': 'Terminal2000 only, no loss/heldout-dependent selection or budget changes.'},
        'payload_dependency_sha256': {name: sha256(root / name) for name in sorted(files)},
        'frozen_dependency_sha256': outer['frozen_dependency_sha256'],
        'source_data_and_masks_unchanged': True, 'source_role': 'train',
        'scaler_scope': 'Reuse exactly the existing FIT3 or FIT4 robust-IQR scaler; never all-five scaler inside a heldout fold.',
        'runtime_gate': 'Before any real target views: both experts shape/backward/finite/hidden-value rejection/zero-residual anchor-once checks on all family lengths+37, synthetic AdamW codec. First3 real optimizer steps log time/memory and stop at fixed caps.',
        'resume': 'Same source/protocol/payload/environment/scope/model/schedule/scaler/seed only; restore optimizer and CPU/CUDA RNG from hash-committed250-step markers.',
        'heldout_inference_permitted': False, 'heldout_targets_permitted': False, 'hybrid_weights_fitted': False,
        'final_full_training_completed': False, 'validation_used': False, 'final_test_access_permitted': False}
    atomic_json(root / PROTOCOL_REL, p); preflight(root, root); files.add(PROTOCOL_REL)
    payload = {'contract_id': 'four_arch_extension_bundle_v1', 'protocol_sha256': sha256(root / PROTOCOL_REL),
        'file_sha256': {name: sha256(root / name) for name in sorted(files)}}
    content = {name: (root / name).read_bytes() for name in sorted(files)}
    content['payload_manifest.json'] = (json.dumps(payload, ensure_ascii=False, indent=2) + '\n').encode()
    content['__main__.py'] = bootstrap().encode()
    with zipfile.ZipFile(root / BUNDLE_REL, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, data in content.items():
            entry = zipfile.ZipInfo(name, date_time=(2026, 12, 14, 0, 0, 0)); entry.compress_type = zipfile.ZIP_DEFLATED; entry.external_attr = 0o100644 << 16
            z.writestr(entry, data)
    result = {'status': 'ready_four_arch_extension_gpu_training_pending', 'package': BUNDLE_REL,
        'package_sha256': sha256(root / BUNDLE_REL), 'package_bytes': (root / BUNDLE_REL).stat().st_size,
        'payload_file_count': len(files), 'protocol': PROTOCOL_REL, 'protocol_sha256': sha256(root / PROTOCOL_REL),
        'four_distinct_families': plan['four_distinct_families'], 'new_architectures': list(MODELS), 'planned_models': 30,
        'planned_optimizer_steps': 60000, 'real_target_views_opened_locally': 0, 'optimizer_steps_executed_locally': 0,
        'torch_runtime_tests_required_in_colab': True, 'final_full_training_completed': False, 'validation_used': False, 'final_test_used': False}
    atomic_json(root / 'dist/four_arch_extension_training_v1_release.json', result); print(json.dumps(result, indent=2)); return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    run(parser.parse_args().root)
