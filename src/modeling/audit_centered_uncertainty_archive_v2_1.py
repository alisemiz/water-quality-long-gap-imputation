"""Audit completed centered uncertainty ZIP, without opening any target view."""
import argparse
import csv
import io
import json
import math
import zipfile
from collections import Counter
from pathlib import Path

from station_holdout_development_v1 import read_json, sha256, atomic_json
from recover_centered_uncertainty_v2_1 import (
    PROTOCOL_REL, PARENT_PROTOCOL_REL, PARENT_FILES, OUTPUTS, OUTER_REL, preflight, validate_fit,
)
from centered_uncertainty_math_v2 import METHODS
from audit_hybrid_outer_archive_v1 import ALL_METHODS as OLD_METHODS, independent_summary
from audit_hybrid_inner_development_archive_v1 import encoded, digest, close
from hybrid_quantile_pool_development_v1 import METRICS

REPORT_REL = 'data/interim/modeling/reports/centered_uncertainty_recovery_v2_1'
INNER_REL = 'data/interim/modeling/reports/hybrid_inner_development_v1'
ALL_METHODS = (*OLD_METHODS, *METHODS)


def typed_rows(raw, *, strata=False):
    rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8'))))
    ints = ('duration', 'example_count', 'available_example_count', 'target_cell_count') if strata else ('duration', 'target_cell_count')
    for r in rows:
        if None in r or any(v is None for v in r.values()): raise ValueError('Malformed score CSV')
        for k in ints: r[k] = int(r[k])
        if not strata:
            for k in ('available', 'interpolation_common_support'):
                if r[k] not in ('True', 'False'): raise ValueError('Invalid support flag')
                r[k] = r[k] == 'True'
        for k in METRICS:
            r[k] = float(r[k]) if r[k] != '' else None
            if r[k] is not None and not math.isfinite(r[k]): raise ValueError('Nonfinite score')
    return rows


def validate(root, source):
    root, source = Path(root), Path(source)
    p, parent, contexts = preflight(root, root)
    release = read_json(root / 'dist/centered_uncertainty_recovery_v2_1_release.json')
    protocol_sha = sha256(root / PROTOCOL_REL)
    if sha256(root / release['package']) != release['package_sha256'] or protocol_sha != release['protocol_sha256']:
        raise ValueError('Frozen recovery release changed')
    with zipfile.ZipFile(root / release['package']) as package:
        payload_raw = package.read('payload_manifest.json'); manifest = json.loads(payload_raw)
        for name, expected in manifest['file_sha256'].items():
            if sha256(root / name) != expected or digest(package.read(name)) != expected:
                raise ValueError('Frozen recovery payload changed: ' + name)
    files = ('report.json', *OUTPUTS)
    with zipfile.ZipFile(source) as archive:
        if (len(archive.namelist()) != 15 or set(archive.namelist()) != set(files)
            or any(info.file_size > 10_000_000 for info in archive.infolist()) or archive.testzip() is not None):
            raise ValueError('Unexpected ZIP members/CRC/size')
        assets = {name: archive.read(name) for name in files}
    report, identity = json.loads(assets['report.json']), json.loads(assets['identity.json'])
    prior_identity = json.loads(assets['parent_identity.json'])
    for env in (identity['environment'], prior_identity['environment']):
        if not env['python'].startswith('3.13.') or env['numpy'] != '2.1.3' or env['device'] != 'cpu':
            raise ValueError('CPU environment differs')
    expected_identity = {'contract_id': 'centered_uncertainty_recovery_run_v2_1', 'protocol_sha256': protocol_sha,
        'payload_manifest_sha256': digest(payload_raw), 'parent_identity_sha256': digest(assets['parent_identity.json']),
        'parent_completion_sha256': digest(assets['parent_prediction_completion.json']), 'environment': identity['environment']}
    expected_prior = {'contract_id': 'centered_uncertainty_run_v2', 'protocol_sha256': p['parent_protocol_sha256'],
        'payload_manifest_sha256': p['parent_payload_manifest_sha256'], 'base_weight_parameters_sha256': parent['base_weight_parameters_sha256'],
        'outer_report_sha256': parent['outer_report_sha256'], 'environment': prior_identity['environment']}
    if identity != expected_identity or prior_identity != expected_prior or assets['identity.json'] != encoded(identity) or assets['parent_identity.json'] != encoded(prior_identity):
        raise ValueError('Run identity does not reconstruct')
    if assets['protocol.json'] != (root / PROTOCOL_REL).read_bytes() or assets['parent_protocol.json'] != (root / PARENT_PROTOCOL_REL).read_bytes():
        raise ValueError('Archived protocol changed')
    gates = {'status': 'completed_centered_uncertainty_recovery_v2_1', 'identity_sha256': digest(assets['identity.json']),
        'protocol_sha256': protocol_sha, 'parent_protocol_sha256': p['parent_protocol_sha256'],
        'base_weight_parameters_sha256': parent['base_weight_parameters_sha256'],
        'interval_parameters_sha256': digest(assets['parent_interval_parameters.json']), 'reused_forecast_groups': 15,
        'new_forecasts_generated': 0, 'inner_target_views_during_recovery': 0, 'outer_target_views': 630,
        'combined_case_scores': 12960, 'combined_stratum_scores': 6480, 'base_weights_refitted': False,
        'interval_parameters_refitted': False, 'point_forecast_changed': False, 'optimizer_steps': 0, 'new_reverse_draws': 0,
        'validation_used': False, 'final_test_used': False, 'final_model_selected': False, 'confidence_intervals_computed': False,
        'outer630_is_reused_exploratory_development': True}
    if any(report.get(k) != v for k, v in gates.items()): raise ValueError('Completed report scope differs')
    if [a['path'] for a in report['output_artifacts']] != list(OUTPUTS) or any(digest(assets[a['path']]) != a['sha256'] for a in report['output_artifacts']):
        raise ValueError('Output hash/allowlist differs')
    runs = '/content/drive/MyDrive/CEVRE_PRO_COLAB_RUNS/'
    run = runs + 'centered_uncertainty_recovery_v2_1_' + protocol_sha[:12]
    if report['report'] != run + '/report.json' or report['results_archive'] != run + '/results.zip': raise ValueError('Run path differs')
    if digest(assets['parent_artifact_audit_completion.json']) != parent['inner_audit_sha256']:
        raise ValueError('Prior inner audit receipt changed')
    old_completion = read_json(root / OUTER_REL / 'prediction_completion.json')
    old_gate = {'outer_report_sha256': parent['outer_report_sha256'], 'completed_forecast_groups': old_completion['artifacts'],
        'source_prediction_byte_checks': 25, 'source_checkpoint_byte_checks': 20, 'outer_targets_accessed': False}
    if json.loads(assets['parent_outer_input_gate.json']) != old_gate: raise ValueError('Prior outer gate changed')
    fit = json.loads(assets['parent_interval_parameters.json']); validate_fit(fit, contexts)
    with (root / INNER_REL / 'inner_case_scores.csv').open(encoding='utf-8', newline='') as handle:
        inner_counts = Counter((r['outer_id'], r['parameter_code'], r['window_family'])
            for r in csv.DictReader(handle) if r['method'] == 'interpolation')
    for spec in fit['groups']:
        if spec['case_channel_count'] != inner_counts[spec['outer_id'], spec['parameter_code'], spec['window_family']]:
            raise ValueError('Interval group inner support count differs')
    freeze = {'contract_id': 'centered_interval_freeze_before_outer_targets_v2', 'protocol_sha256': p['parent_protocol_sha256'],
        'base_weight_parameters_sha256': parent['base_weight_parameters_sha256'], 'interval_parameters_sha256': digest(assets['parent_interval_parameters.json']),
        'inner_target_scope': 628, 'outer_targets_used_for_fit': False, 'final_test_access_permitted': False}
    if json.loads(assets['parent_interval_freeze.json']) != freeze: raise ValueError('Interval freeze differs')
    completion = json.loads(assets['parent_prediction_completion.json']); artifacts = []
    if len(completion['artifacts']) != 15: raise ValueError('Need15 source forecast manifests')
    for c in contexts:
        fold = c['spec'].fold_id; count = sum(m['masked_steps_per_channel'] * len(m['parameter_codes']) for m in c['metas'])
        for method in METHODS:
            a = completion['artifacts'][len(artifacts)]
            mf = {'contract_id': 'target_free_outer_hybrid_forecasts_v1', 'binding': {'protocol_sha256': p['parent_protocol_sha256'],
                'interval_freeze_sha256': digest(assets['parent_interval_freeze.json']), 'base_weight_parameters_sha256': parent['base_weight_parameters_sha256'],
                'method': method, 'fold_identity': c['spec'].identity(), 'outer_input_gate_sha256': digest(assets['parent_outer_input_gate.json'])},
                'prediction_csv_sha256': a['prediction_csv_sha256'], 'csv_checks': {'row_count': count, 'available_row_count': count,
                    'available_example_channel_count': None, 'unavailable_example_channel_count': None}, 'outer_targets_accessed': False}
            wanted = {'fold_id': fold, 'method': method, 'manifest': f'forecasts/{fold}/{method}/prediction_manifest.json',
                'manifest_sha256': digest(encoded(mf)), 'prediction_csv_sha256': a['prediction_csv_sha256'], 'row_count': count}
            if a != wanted: raise ValueError('15 forecast bindings do not reconstruct')
            artifacts.append(wanted)
    expected_completion = {'contract_id': 'all_centered_forecasts_before_outer_targets_v2', 'protocol_sha256': p['parent_protocol_sha256'],
        'new_forecast_group_count': 15, 'selected_outer_mask_count': 630, 'outer_targets_accessed': False,
        'artifacts': artifacts, 'interval_freeze_sha256': digest(assets['parent_interval_freeze.json'])}
    if completion != expected_completion or sum(a['row_count'] for a in artifacts) != 1531080: raise ValueError('Forecast completion differs')
    source_gate = {'contract_id': 'centered_summary_recovery_source_v2_1', 'source_run': runs + p['parent_run_name'],
        'source_file_sha256': {name: digest(assets['parent_' + name]) for name in PARENT_FILES}, 'reused_forecast_groups': 15,
        'reused_forecast_rows': 1531080, 'all_saved_forecast_bytes_and_bindings_verified': True, 'prior_inner_audit_receipt_verified': True,
        'inner_raw_prediction_or_checkpoint_bytes_reaudited': False, 'new_forecasts_generated': 0,
        'interval_parameters_refitted': False, 'inner_targets_reopened': False, 'outer_targets_accessed': False}
    if json.loads(assets['source_recovery_gate.json']) != source_gate: raise ValueError('Source snapshot differs')
    opened = [m['source_dataset_index'] for c in contexts for m in c['metas']]
    access = {'outer': {'outer_target_views': 630, 'outer_opened_source_indices': opened,
        'new_forecasts_completed_before_targets': True, 'validation_used': False, 'final_test_used': False},
        'inner_targets_reopened': False, 'inner_target_views_during_recovery': 0, 'interval_parameters_refitted': False}
    if len(set(opened)) != 630 or json.loads(assets['target_access_log.json']) != access: raise ValueError('630 target scope/order differs')
    rows = typed_rows(assets['example_channel_scores.csv'])
    old_rows = typed_rows((root / OUTER_REL / 'example_channel_scores.csv').read_bytes())
    if len(rows) != 12960 or rows[:9720] != old_rows: raise ValueError('9720 frozen reference scores changed')
    expected = {(c['spec'].fold_id, m['example_id'], code): (c, m) for c in contexts for m in c['metas'] for code in m['parameter_codes']}
    lookup = {}; probabilistic = set(ALL_METHODS) - {'interpolation', 'anchor_tcn', 'absolute_tcn'}
    for r in rows:
        key = r['outer_id'], r['example_id'], r['parameter_code']; method = r['method']
        if key not in expected or method not in ALL_METHODS or (*key, method) in lookup: raise ValueError('Duplicate/unexpected score key')
        c, meta = expected[key]; iqr = c['entry']['metric_normalizer_iqr_by_channel'][key[2]]
        if (r['station_id'] != meta['station_id'] or r['window_family'] != meta['window_family'] or r['pattern_id'] != meta['pattern_id']
            or r['duration'] != meta['masked_steps_per_channel'] or r['target_cell_count'] != meta['masked_steps_per_channel']):
            raise ValueError('Score metadata differs')
        if r['available'] != (method != 'interpolation' or r['interpolation_common_support']): raise ValueError('Support/availability differs')
        for metric in METRICS:
            needed = r['available'] and (method in probabilistic or metric in ('nmae', 'mae_raw', 'bias_iqr', 'bias_raw'))
            if needed != (r[metric] is not None): raise ValueError('Metric presence differs')
        if r['available']:
            if r['nmae'] < 0 or not close(r['nmae'], r['mae_raw'] / iqr) or not close(r['bias_iqr'], r['bias_raw'] / iqr) or abs(r['bias_iqr']) > r['nmae'] + 1e-9:
                raise ValueError('Physical-unit/IQR score relation differs')
            if method in probabilistic:
                if r['wis'] < 0 or not 0 <= r['coverage50'] <= r['coverage90'] <= 1 or not 0 <= r['width50_iqr'] <= r['width90_iqr']:
                    raise ValueError('Invalid interval metrics')
                if any(not close(r[k] * r['target_cell_count'], round(r[k] * r['target_cell_count'])) for k in ('coverage50', 'coverage90')):
                    raise ValueError('Coverage is not a possible target-cell count')
        lookup[*key, method] = r
    checks = 0
    for key, (c, meta) in expected.items():
        point = lookup[*key, 'point_pool_raw']; shape = lookup[*key, 'generative_pool_raw']; raw = lookup[*key, 'centered_raw']
        spec = next(s for s in fit['groups'] if (s['outer_id'], s['parameter_code'], s['window_family']) == (key[0], key[2], meta['window_family']))
        for method in ALL_METHODS:
            if lookup[*key, method]['interpolation_common_support'] != point['interpolation_common_support']: raise ValueError('Common support differs')
        for method in METHODS:
            r = lookup[*key, method]
            if any(not close(r[k], point[k]) for k in ('nmae', 'mae_raw', 'bias_iqr', 'bias_raw')): raise ValueError('Frozen point metrics changed')
            checks += 4
        if any(not close(raw[k], shape[k]) for k in ('width50_iqr', 'width90_iqr')): raise ValueError('Centered raw shape width changed')
        pooled, guard = [lookup[*key, method] for method in METHODS[1:]]
        if any(not close(pooled[k], guard[k]) for k in ('coverage50', 'width50_iqr')) or guard['coverage90'] + 1e-10 < pooled['coverage90'] or guard['width90_iqr'] + 1e-10 < pooled['width90_iqr']:
            raise ValueError('Station guard nesting relation differs')
        for adjusted, delta90 in ((pooled, spec['delta90_pooled_iqr']), (guard, spec['delta90_station_guard_iqr'])):
            for width, delta in (('width50_iqr', spec['delta50_iqr']), ('width90_iqr', delta90)):
                if adjusted[width] - raw[width] < 2 * delta - 1e-8: raise ValueError('Interval width/delta relation differs')
            if spec['delta50_iqr'] >= 0 and not close(adjusted['width50_iqr'] - raw['width50_iqr'], 2 * spec['delta50_iqr']):
                raise ValueError('Positive50 interval adjustment differs')
    strata, summary = independent_summary(rows, set(parent['core_outer_fold_ids']))
    baseline = next(r['nmae'] for r in summary['common_interpolation_support_core_macro'] if r['method'] == 'interpolation')
    summary['descriptive_paired_point_contrasts'].extend({'method': m, 'reference': 'interpolation',
        'paired_core_macro_nmae_difference': next(r['nmae'] for r in summary['common_interpolation_support_core_macro'] if r['method'] == m) - baseline,
        'confidence_interval_computed': False} for m in METHODS)
    summary.pop('weight_or_interval_refitting_performed')
    summary.update(base_weights_refitted=False, inner_interval_adjustments_refitted=True, interval_parameters_refitted_during_recovery=False,
        outer_interval_refitting_performed=False, new_methods=list(METHODS), point_forecast_frozen_to='point_pool_raw', station_guard_is_heuristic_not_coverage_guarantee=True)
    maximum = 0.
    def compare(a, b):
        nonlocal maximum
        if isinstance(b, dict):
            if not isinstance(a, dict) or set(a) != set(b): raise ValueError('Summary schema differs')
            for k in b: compare(a[k], b[k])
        elif isinstance(b, list):
            if not isinstance(a, list) or len(a) != len(b): raise ValueError('Summary size differs')
            for x, y in zip(a, b): compare(x, y)
        elif isinstance(b, float):
            if not close(a, b): raise ValueError('Recomputed hierarchical metric differs')
            maximum = max(maximum, abs(a - b))
        elif a != b: raise ValueError('Summary metadata differs')
    if len(strata) != 6480: raise ValueError('Expected6480 strata')
    compare(typed_rows(assets['stratum_scores.csv'], strata=True), strata)
    compare(json.loads(assets['summary.json']), summary)
    result = {'status': 'passed_centered_uncertainty_archive_v2_1', 'source_zip_sha256': sha256(source),
        'report_sha256': digest(assets['report.json']), 'interval_parameters_sha256': digest(assets['parent_interval_parameters.json']),
        'base_weight_parameters_sha256': parent['base_weight_parameters_sha256'], 'output_hashes_verified': 14,
        'parent_forecast_manifests_reconstructed': 15, 'interval_fit_groups_verified': 75, 'target_scope_verified': 630,
        'frozen_reference_rows_identical': 9720, 'case_score_rows_checked': 12960, 'frozen_point_metric_checks': checks,
        'stratum_rows_recomputed': 6480, 'maximum_hierarchical_metric_difference': maximum,
        'raw_forecast_and_checkpoint_bytes_verified_locally': False, 'cellwise_errors_recomputed_locally': False,
        'inner_interval_deltas_refitted_from_raw_locally': False, 'new_target_views_opened': 0,
        'new_optimizer_steps': 0, 'new_reverse_draws': 0, 'validation_used': False, 'final_test_used': False}
    return assets, rows, result


def archive(root, source):
    assets, rows, result = validate(root, source); folder = Path(root) / REPORT_REL
    folder.mkdir(parents=True, exist_ok=True)
    outputs = {**assets, 'results.zip': Path(source).read_bytes(), 'archive_validation.json': encoded(result)}
    for name, raw in outputs.items():
        if (folder / name).exists() and (folder / name).read_bytes() != raw: raise ValueError('Existing archive differs: ' + name)
    for name, raw in outputs.items():
        if not (folder / name).exists(): (folder / name).write_bytes(raw)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('archive', type=Path)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2]); args = parser.parse_args()
    print(json.dumps(archive(args.root, args.archive), indent=2))
