"""Recover V2's summary failure from committed forecasts, with no fitting."""
import math
import platform
import zipfile
from pathlib import Path
from unittest.mock import patch

from station_holdout_development_v1 import read_json, sha256, atomic_json
from run_centered_uncertainty_screen_v2 import (
    preflight as parent_preflight, PROTOCOL_REL as PARENT_PROTOCOL_REL,
    OUTER_REL, score_new,
)
from centered_uncertainty_math_v2 import METHODS
from audit_hybrid_outer_archive_v1 import independent_summary
from hybrid_inner_development_io_v1 import read_predictions
from hybrid_outer_application_v1 import verify_forecast_files
from evaluate_hybrid_outer_v1 import table

PROTOCOL_REL = 'configs/modeling/centered_uncertainty_recovery_protocol_v2_1.json'
PARENT_FILES = ('identity.json', 'protocol.json', 'artifact_audit_completion.json',
    'outer_input_gate.json', 'interval_parameters.json', 'interval_freeze.json', 'prediction_completion.json')
COPIED_FILES = tuple('parent_' + name for name in PARENT_FILES)
OUTPUTS = ('identity.json', 'protocol.json', *COPIED_FILES, 'source_recovery_gate.json',
    'summary.json', 'example_channel_scores.csv', 'stratum_scores.csv', 'target_access_log.json')


def preflight(root, payload):
    payload = Path(payload)
    p = read_json(payload / PROTOCOL_REL)
    if (p['protocol_id'] != 'centered_uncertainty_recovery_v2_1'
        or p['status'] != 'frozen_summary_recovery_only'
        or p['optimizer_steps'] != 0 or p['new_reverse_draws'] != 0
        or p['refitting_permitted'] is not False or p['validation_used'] is not False
        or p['final_test_access_permitted'] is not False):
        raise ValueError('Recovery scope differs')
    for name, expected in p['payload_dependency_sha256'].items():
        if sha256(payload / name) != expected:
            raise ValueError('Recovery payload changed: ' + name)
    parent, _, _, _, contexts = parent_preflight(root, payload)
    if sha256(payload / PARENT_PROTOCOL_REL) != p['parent_protocol_sha256']:
        raise ValueError('Frozen parent protocol changed')
    if sha256(payload / p['parent_payload_manifest']) != p['parent_payload_manifest_sha256']:
        raise ValueError('Parent package identity changed')
    return p, parent, contexts


def validate_fit(fit, contexts):
    flags = {'contract_id': 'centered_marginal_uncertainty_fit_v2', 'base_weights_refitted': False,
        'outer_targets_used_for_fit': False, 'calibration_is_empirical_not_conformal': True,
        'validation_used': False, 'final_test_used': False}
    if set(fit) != {*flags, 'groups'} or any(fit.get(k) != v for k, v in flags.items()):
        raise ValueError('Committed interval fit scope changed')
    expected = {(c['spec'].fold_id, code, family): sorted(c['spec'].fit_station_ids)
        for c in contexts for code in ('00010', '00095', '00300', '00400', '63680')
        for family in ('short', 'medium', 'long')}
    seen = set()
    for spec in fit['groups']:
        key = spec['outer_id'], spec['parameter_code'], spec['window_family']
        if key not in expected or key in seen or spec['fit_station_ids'] != expected[key]:
            raise ValueError('Committed interval fit station/group mismatch')
        by_station = spec['delta90_by_inner_station']
        numbers = [spec[k] for k in ('delta50_iqr', 'delta90_pooled_iqr', 'delta90_station_guard_iqr')]
        if (set(by_station) != set(expected[key]) or spec['coverage_guarantee_claimed'] is not False
            or not all(math.isfinite(x) for x in [*numbers, *by_station.values()])
            or spec['delta90_station_guard_iqr'] != max(spec['delta90_pooled_iqr'], *by_station.values())):
            raise ValueError('Committed interval fit guard/finite values changed')
        seen.add(key)
    if len(seen) != 75:
        raise ValueError('Exactly75 committed interval groups required')


def verify_parent(np, payload, source, contexts, p, parent):
    """Read-only verification; no dataset target reader is instantiated here."""
    payload, source = Path(payload), Path(source)
    snapshots = {name: sha256(source / name) for name in PARENT_FILES}
    if (source / 'protocol.json').read_bytes() != (payload / PARENT_PROTOCOL_REL).read_bytes():
        raise ValueError('Parent run protocol differs')
    identity = read_json(source / 'identity.json'); env = identity['environment']
    expected_identity = {'contract_id': 'centered_uncertainty_run_v2',
        'protocol_sha256': p['parent_protocol_sha256'], 'payload_manifest_sha256': p['parent_payload_manifest_sha256'],
        'base_weight_parameters_sha256': parent['base_weight_parameters_sha256'],
        'outer_report_sha256': parent['outer_report_sha256'], 'environment': env}
    if (identity != expected_identity or not env['python'].startswith('3.13.')
        or env['numpy'] != '2.1.3' or env['device'] != 'cpu'):
        raise ValueError('Parent run identity/environment changed')
    if snapshots['artifact_audit_completion.json'] != parent['inner_audit_sha256']:
        raise ValueError('Prior inner audit receipt changed')
    original = read_json(payload / OUTER_REL / 'prediction_completion.json')
    gate = {'outer_report_sha256': parent['outer_report_sha256'], 'completed_forecast_groups': original['artifacts'],
        'source_prediction_byte_checks': 25, 'source_checkpoint_byte_checks': 20, 'outer_targets_accessed': False}
    if read_json(source / 'outer_input_gate.json') != gate:
        raise ValueError('Prior outer input gate changed')
    validate_fit(read_json(source / 'interval_parameters.json'), contexts)
    freeze = {'contract_id': 'centered_interval_freeze_before_outer_targets_v2',
        'protocol_sha256': p['parent_protocol_sha256'], 'base_weight_parameters_sha256': parent['base_weight_parameters_sha256'],
        'interval_parameters_sha256': snapshots['interval_parameters.json'], 'inner_target_scope': 628,
        'outer_targets_used_for_fit': False, 'final_test_access_permitted': False}
    if read_json(source / 'interval_freeze.json') != freeze:
        raise ValueError('Parent interval freeze changed')
    completion = read_json(source / 'prediction_completion.json'); artifacts = []
    # Validate all paths and complete bindings before following any manifest paths.
    for c in contexts:
        fold = c['spec'].fold_id
        count = sum(m['masked_steps_per_channel'] * len(m['parameter_codes']) for m in c['metas'])
        for method in METHODS:
            relative = f'forecasts/{fold}/{method}/prediction_manifest.json'
            path = source / relative; mf = read_json(path)
            binding = {'protocol_sha256': p['parent_protocol_sha256'], 'interval_freeze_sha256': snapshots['interval_freeze.json'],
                'base_weight_parameters_sha256': parent['base_weight_parameters_sha256'], 'method': method,
                'fold_identity': c['spec'].identity(), 'outer_input_gate_sha256': snapshots['outer_input_gate.json']}
            expected_mf = {'contract_id': 'target_free_outer_hybrid_forecasts_v1', 'binding': binding,
                'prediction_csv_sha256': sha256(path.parent / 'predictions.csv'),
                'csv_checks': {'row_count': count, 'available_row_count': count,
                    'available_example_channel_count': None, 'unavailable_example_channel_count': None},
                'outer_targets_accessed': False}
            if mf != expected_mf:
                raise ValueError('Saved centered forecast binding/bytes/count changed')
            artifacts.append({'fold_id': fold, 'method': method, 'manifest': relative, 'manifest_sha256': sha256(path),
                'prediction_csv_sha256': mf['prediction_csv_sha256'], 'row_count': count})
    expected_completion = {'contract_id': 'all_centered_forecasts_before_outer_targets_v2',
        'protocol_sha256': p['parent_protocol_sha256'], 'new_forecast_group_count': 15, 'selected_outer_mask_count': 630,
        'outer_targets_accessed': False, 'artifacts': artifacts, 'interval_freeze_sha256': snapshots['interval_freeze.json']}
    if completion != expected_completion or len(artifacts) != 15 or sum(a['row_count'] for a in artifacts) != 1531080:
        raise ValueError('Saved15 forecast completion changed; do not regenerate')
    saved = {}
    for c in contexts:
        fold = c['spec'].fold_id
        for method in METHODS:
            path = source / f'forecasts/{fold}/{method}/predictions.csv'
            saved[fold, method] = read_predictions(np, path, c['metas'], 'anchor_v')[0]
            print(f'Saved forecast groups verified: {len(saved)}/15; targets sealed.', flush=True)
        # No target is needed to check q50 equality and station-guard containment.
        for meta in c['metas']:
            raw, pooled, guard = [saved[fold, m][meta['example_id']] for m in METHODS]
            if (not np.array_equal(raw[:, 2], pooled[:, 2]) or not np.array_equal(raw[:, 2], guard[:, 2])
                or not np.array_equal(pooled[:, 1:4], guard[:, 1:4])
                or np.any(guard[:, 0] > pooled[:, 0]) or np.any(guard[:, 4] < pooled[:, 4])):
                raise ValueError('Saved point/nesting relationship changed')
    proof = {'contract_id': 'centered_summary_recovery_source_v2_1', 'source_run': str(source),
        'source_file_sha256': snapshots, 'reused_forecast_groups': 15, 'reused_forecast_rows': 1531080,
        'all_saved_forecast_bytes_and_bindings_verified': True, 'prior_inner_audit_receipt_verified': True,
        'inner_raw_prediction_or_checkpoint_bytes_reaudited': False, 'new_forecasts_generated': 0,
        'interval_parameters_refitted': False, 'inner_targets_reopened': False, 'outer_targets_accessed': False}
    verify_snapshot(source, proof)
    verify_forecast_files(source, artifacts)
    return saved, completion, proof


def build_summary(rows, core):
    # The frozen V2 runner mistakenly assigned these in the reverse order.
    strata, summary = independent_summary(rows, set(core))
    if not isinstance(strata, list) or not isinstance(summary, dict) or len(strata) != 6480 or len(rows) != 12960:
        raise ValueError('Recovered score/summary scope differs')
    baseline = next(r for r in summary['common_interpolation_support_core_macro'] if r['method'] == 'interpolation')['nmae']
    summary['descriptive_paired_point_contrasts'].extend({'method': method, 'reference': 'interpolation',
        'paired_core_macro_nmae_difference': next(r for r in summary['common_interpolation_support_core_macro'] if r['method'] == method)['nmae'] - baseline,
        'confidence_interval_computed': False} for method in METHODS)
    summary.pop('weight_or_interval_refitting_performed')
    summary.update(base_weights_refitted=False, inner_interval_adjustments_refitted=True,
        interval_parameters_refitted_during_recovery=False, outer_interval_refitting_performed=False,
        new_methods=list(METHODS), point_forecast_frozen_to='point_pool_raw', station_guard_is_heuristic_not_coverage_guarantee=True)
    return strata, summary


def verify_snapshot(source, gate):
    for name, expected in gate['source_file_sha256'].items():
        if sha256(Path(source) / name) != expected:
            raise ValueError('Parent run changed during recovery: ' + name)


def copy_once(source, output):
    for name in PARENT_FILES:
        path = Path(output) / ('parent_' + name); raw = (Path(source) / name).read_bytes()
        if path.exists() and path.read_bytes() != raw:
            raise ValueError('Previously copied parent evidence changed')
        if not path.exists():
            path.write_bytes(raw)


def package_results(output, report):
    output = Path(output)
    if [a['path'] for a in report['output_artifacts']] != list(OUTPUTS):
        raise ValueError('Recovery output allowlist changed')
    temporary = output / 'results.zip.tmp'
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in ('report.json', *OUTPUTS):
            archive.write(output / name, arcname=name)
    temporary.replace(output / 'results.zip')


def run(root, payload, output_dir, *, preflight_only=False):
    root, payload, runs = Path(root).resolve(), Path(payload).resolve(), Path(output_dir).resolve()
    p, parent, contexts = preflight(root, payload)
    if preflight_only:
        return {'status': 'passed_centered_uncertainty_recovery_preflight_v2_1', 'optimizer_steps': 0,
            'interval_parameters_refitted': False, 'new_forecasts_generated': 0, 'source_run': p['parent_run_name']}
    import numpy as np
    if np.__version__ != '2.1.3' or not platform.python_version().startswith('3.13.'):
        raise RuntimeError('Use existing Colab Python3.13.x / NumPy2.1.3; no Torch/CUDA changes')
    protocol_sha = sha256(payload / PROTOCOL_REL)
    source = runs / p['parent_run_name']; output = runs / ('centered_uncertainty_recovery_v2_1_' + protocol_sha[:12])
    if output == source or root == output or root in output.parents or payload == output or payload in output.parents:
        raise ValueError('Recovery output must be separate')
    print('Checking saved V2 identity, interval freeze and all15 forecast groups; no refitting.', flush=True)
    saved, completion, gate = verify_parent(np, payload, source, contexts, p, parent)
    identity = {'contract_id': 'centered_uncertainty_recovery_run_v2_1', 'protocol_sha256': protocol_sha,
        'payload_manifest_sha256': sha256(payload / 'payload_manifest.json'),
        'parent_identity_sha256': gate['source_file_sha256']['identity.json'],
        'parent_completion_sha256': gate['source_file_sha256']['prediction_completion.json'],
        'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'device': 'cpu'}}
    if (output / 'identity.json').exists() and read_json(output / 'identity.json') != identity:
        raise ValueError('Recovery identity changed')
    if not (output / 'identity.json').exists():
        atomic_json(output / 'identity.json', identity)
    if (output / 'protocol.json').exists() and (output / 'protocol.json').read_bytes() != (payload / PROTOCOL_REL).read_bytes():
        raise ValueError('Recovery protocol copy changed')
    if not (output / 'protocol.json').exists():
        (output / 'protocol.json').write_bytes((payload / PROTOCOL_REL).read_bytes())
    copy_once(source, output)
    if (output / 'source_recovery_gate.json').exists() and read_json(output / 'source_recovery_gate.json') != gate:
        raise ValueError('Recovery source snapshot changed')
    if not (output / 'source_recovery_gate.json').exists():
        atomic_json(output / 'source_recovery_gate.json', gate)
    if (output / 'report.json').exists():
        result = read_json(output / 'report.json')
        if (result.get('status') != 'completed_centered_uncertainty_recovery_v2_1'
            or result.get('identity_sha256') != sha256(output / 'identity.json')
            or result.get('protocol_sha256') != protocol_sha
            or [a['path'] for a in result['output_artifacts']] != list(OUTPUTS)
            or any(sha256(output / a['path']) != a['sha256'] for a in result['output_artifacts'])):
            raise ValueError('Completed recovery outputs changed')
        package_results(output, result)
        return result
    from multistation_dataset import MultistationMaskedDataset
    print('All15 saved forecasts verified; reopening only630 TRAIN outer targets for scoring and summary.', flush=True)
    base = MultistationMaskedDataset(root, 'train')
    with patch('hybrid_quantile_pool_development_v1.fit_group', side_effect=PermissionError('Recovery cannot refit weights')), \
         patch('centered_uncertainty_math_v2.fit_intervals', side_effect=PermissionError('Recovery cannot refit intervals')):
        rows, access = score_new(np, base, payload, contexts, saved, completion)
    strata, summary = build_summary(rows, parent['core_outer_fold_ids'])
    verify_snapshot(source, gate); verify_forecast_files(source, completion['artifacts'])
    atomic_json(output / 'summary.json', summary)
    table(output / 'example_channel_scores.csv', rows); table(output / 'stratum_scores.csv', strata)
    atomic_json(output / 'target_access_log.json', {'outer': access, 'inner_targets_reopened': False,
        'inner_target_views_during_recovery': 0, 'interval_parameters_refitted': False})
    result = {'status': 'completed_centered_uncertainty_recovery_v2_1', 'identity_sha256': sha256(output / 'identity.json'),
        'protocol_sha256': protocol_sha, 'parent_protocol_sha256': p['parent_protocol_sha256'],
        'base_weight_parameters_sha256': parent['base_weight_parameters_sha256'],
        'interval_parameters_sha256': gate['source_file_sha256']['interval_parameters.json'],
        'reused_forecast_groups': 15, 'new_forecasts_generated': 0, 'inner_target_views_during_recovery': 0,
        'outer_target_views': 630, 'combined_case_scores': 12960, 'combined_stratum_scores': 6480,
        'base_weights_refitted': False, 'interval_parameters_refitted': False, 'point_forecast_changed': False,
        'optimizer_steps': 0, 'new_reverse_draws': 0, 'validation_used': False, 'final_test_used': False,
        'final_model_selected': False, 'confidence_intervals_computed': False, 'outer630_is_reused_exploratory_development': True,
        'output_artifacts': [{'path': name, 'sha256': sha256(output / name)} for name in OUTPUTS],
        'report': str(output / 'report.json'), 'results_archive': str(output / 'results.zip')}
    atomic_json(output / 'report.json', result); package_results(output, result)
    return result
