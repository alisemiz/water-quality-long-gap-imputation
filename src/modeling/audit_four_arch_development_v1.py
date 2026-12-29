"""Check the returned four-family archive without claiming local raw-data replay."""
import argparse
import json
import math
import zipfile
from pathlib import Path
from station_holdout_development_v1 import read_json, sha256, digest_json
from audit_hybrid_inner_development_archive_v1 import encoded, digest
from audit_centered_uncertainty_archive_v2_1 import typed_rows
from run_four_arch_development_v1 import (preflight, PROTOCOL_REL, OUTPUTS, METHODS,
    COMPONENTS, build_summary, reference_rows)
from four_arch_development_io_v1 import validate_source_gate
from four_arch_prediction_artifacts_v1 import frame
from multistation_dataset import CHANNEL_CODES

REPORT_REL = 'data/interim/modeling/reports/four_arch_development_v1'


def equal(a, b, path='root'):
    if isinstance(a, dict):
        if not isinstance(b, dict) or a.keys() != b.keys(): raise ValueError('Keys differ: ' + path)
        for k in a: equal(a[k], b[k], path + '.' + k)
    elif isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b): raise ValueError('Length differs: ' + path)
        for i, (v, w) in enumerate(zip(a, b)): equal(v, w, path + '.' + str(i))
    elif type(a) is float:
        if type(b) not in (int, float) or not math.isfinite(b) or not math.isclose(a, b, rel_tol=2e-9, abs_tol=2e-10):
            raise ValueError('Number differs: ' + path)
    elif a != b: raise ValueError('Value differs: ' + path)


def validate(root, source):
    root, source = Path(root), Path(source)
    p, _, _, inner, outer, _ = preflight(root, root)
    release = read_json(root / 'dist/four_arch_development_v1_release.json')
    if sha256(root / release['package']) != release['package_sha256']: raise ValueError('Published package changed')
    with zipfile.ZipFile(root / release['package']) as z: payload_raw = z.read('payload_manifest.json')
    with zipfile.ZipFile(source) as z:
        if (len(z.namelist()) != 13 or set(z.namelist()) != {'report.json', *OUTPUTS}
            or any(i.file_size > 8_000_000 for i in z.infolist()) or z.testzip()): raise ValueError('Archive schema/CRC/size differs')
        assets = {n: z.read(n) for n in z.namelist()}
    d = {n: json.loads(v) for n, v in assets.items() if n.endswith('.json')}
    r = d['report.json']; identity = d['identity.json']; env = identity['environment']
    if not env['python'].startswith('3.13.') or env['numpy'] != '2.1.3' or env['device'] != 'cpu': raise ValueError('Development environment differs')
    equal(identity, {'contract_id': 'four_arch_development_run_v1', 'protocol_sha256': sha256(root / PROTOCOL_REL),
        'payload_manifest_sha256': digest(payload_raw), 'new_prediction_report_sha256': p['new_prediction_report_sha256'], 'environment': env})
    if assets['protocol.json'] != (root / PROTOCOL_REL).read_bytes(): raise ValueError('Protocol differs')
    if assets['metadata_partition.json'] != (root / 'data/interim/modeling/four_arch_development_v1/meta_partition.json').read_bytes(): raise ValueError('Partition differs')
    expected = dict(status='completed_four_arch_hybrid_development_v1', identity_sha256=digest(assets['identity.json']),
        protocol_sha256=sha256(root / PROTOCOL_REL), new_prediction_report_sha256=p['new_prediction_report_sha256'],
        fusion_parameters_sha256=digest(assets['fusion_parameters.json']), new_point_groups_verified=50,
        legacy_inner_groups_verified=40, legacy_outer_groups_verified=25, checkpoint_byte_checks_new=30,
        checkpoint_byte_checks_legacy_inner=20, checkpoint_byte_checks_legacy_outer=20,
        inner_target_views=628, selection_unique_masks=313, calibration_unique_masks=315, outer_target_views=630,
        fitted_group_count=150, new_outer_forecast_groups=40, combined_case_score_rows=20520, combined_stratum_rows=10260,
        four_families_genuinely_contribute=True, minimum_four_member_weight=.1, direct_fit_calibration_labels_disjoint=True,
        full_meta_pipeline_independence_or_conformal_guarantee=False, outer_target_dependent_refitting=False,
        optimizer_steps=0, new_diffusion_draws=0, validation_used=False, final_test_used=False,
        final_full_training_completed=False, final_model_selected=False, confidence_intervals_computed=False,
        outer630_is_reused_exploratory_development=True)
    equal(expected, {k: r.get(k) for k in expected})
    if [a['path'] for a in r['output_artifacts']] != list(OUTPUTS): raise ValueError('Output allowlist differs')
    for a in r['output_artifacts']:
        if digest(assets[a['path']]) != a['sha256']: raise ValueError('Output bytes differ: ' + a['path'])
    gate = d['source_gate.json']; validate_source_gate(gate)
    previous = read_json(root / 'data/interim/modeling/reports/four_arch_predictions_v1/report.json')
    equal(sorted((a['manifest_sha256'], a['array_sha256']) for a in gate['new_points']['groups']),
        sorted((a['manifest_sha256'], a['prediction_sha256']) for a in previous['artifacts']))
    trained = read_json(root / 'data/interim/modeling/reports/four_arch_extension_training_v1/report.json')
    equal(sorted(a['sha256'] for a in gate['new_points']['checkpoints']), sorted(a['checkpoint_sha256'] for a in trained['records']))
    equal(gate['legacy_outer'], read_json(root / 'data/interim/modeling/reports/hybrid_outer_evaluation_v1/source_gate.json'))
    prior_inner = read_json(root / 'data/interim/modeling/reports/hybrid_inner_predictions_v1/report.json')
    old_groups = [a for a in prior_inner['artifacts'] if a['model'] in ('anchor_tcn', 'anchor_v')]
    equal(sorted((a['manifest_sha256'], a['csv_sha256']) for a in gate['legacy_inner']['groups']),
        sorted((a['sha256'], a['prediction_csv_sha256']) for a in old_groups))
    equal(sorted(a['sha256'] for a in gate['legacy_inner']['checkpoints']), sorted({a['binding']['checkpoint_sha256'] for a in old_groups}))
    if gate['legacy_inner']['prior_draw_audit_receipt_sha256'] != p['prior_inner_audit_sha256'] or gate['legacy_inner']['raw_draw_arrays_reaudited']:
        raise ValueError('Prior draw audit receipt differs')
    freeze = d['fusion_freeze.json']
    equal(freeze, {'contract_id': 'four_arch_rules_freeze_before_outer_targets_v1', 'protocol_sha256': r['protocol_sha256'],
        'source_gate_sha256': digest(assets['source_gate.json']), 'partition_sha256': digest(assets['metadata_partition.json']),
        'parameters_sha256': r['fusion_parameters_sha256'], 'outer_targets_used_for_fit': False, 'final_test_access_permitted': False})
    params = d['fusion_parameters.json']
    if params['component_order'] != list(COMPONENTS) or len(params['groups']) != 150 or params['outer_targets_used_for_fit']: raise ValueError('Fusion grid differs')
    lookup = {}; counts = {}
    roles = {r['source_dataset_index']: r['partition_role'] for r in d['metadata_partition.json']['examples']}
    for v in inner:
        for m in v.metas:
            for code in m['parameter_codes']:
                key = (v.assignment['outer_id'], code, m['window_family'], roles[m['source_dataset_index']])
                counts[key] = counts.get(key, 0)+1
    for g in params['groups']:
        key = (g['outer_id'], g['parameter_code'], g['window_family'], g['pipeline'])
        if key in lookup: raise ValueError('Duplicate rule')
        lookup[key] = g; weights = [g['weights'][c] for c in COMPONENTS]
        if (set(g['weights']) != set(COMPONENTS) or min(weights) < .1 or not math.isclose(sum(weights), 1.)
            or len(g['fit_station_ids']) != 4 or g['outer_id'].replace('holdout_', '') in g['fit_station_ids']
            or g['selection_case_count'] <= 0 or g['calibration_case_count'] <= 0
            or any(not math.isfinite(g[k]) for k in ('delta50_iqr', 'delta90_iqr'))): raise ValueError('Invalid rule/role support')
        if g['pipeline'] == 'equal_four' and weights != [.25]*4: raise ValueError('Equal weights differ')
        if g['pipeline'] == 'weighted_four' and g['candidate_id'] != 'equal_four':
            if any(not math.isclose(w*10, round(w*10)) for w in weights): raise ValueError('Off-grid weight')
        for role, field in (('weight_selection', 'selection_case_count'), ('interval_calibration', 'calibration_case_count')):
            if g[field] != counts[(*key[:3], role)]: raise ValueError('Role-bound group support differs')
    expected_keys = {(c['spec'].fold_id, code, family, pipeline) for c in outer
        for code in CHANNEL_CODES for family in ('short', 'medium', 'long') for pipeline in ('equal_four', 'weighted_four')}
    if set(lookup) != expected_keys: raise ValueError('Incomplete family/channel/fold rule grid')
    fc = d['forecast_completion.json']; expected_artifacts = []
    for c in outer:
        for method in METHODS:
            a = fc['artifacts'][len(expected_artifacts)]; fold = c['spec'].fold_id
            binding = {'protocol_sha256': r['protocol_sha256'], 'fusion_freeze_sha256': digest(assets['fusion_freeze.json']),
                'fold_identity': c['spec'].identity(), 'method': method, 'source_gate_sha256': digest(assets['source_gate.json'])}
            mf = {'contract_id': 'four_arch_outer_forecast_group_v1', 'binding': binding, 'frame': frame(c['metas']),
                'coordinates': 'physical_raw', 'dtype': '<f8', 'prediction_sha256': a['prediction_sha256'], 'outer_targets_accessed': False}
            wanted = {'fold_id': fold, 'method': method, 'manifest': f'forecasts/{fold}/{method}/prediction_manifest.json',
                'manifest_sha256': digest(encoded(mf)), 'prediction_sha256': a['prediction_sha256'], 'row_count': mf['frame']['row_count']}
            equal(a, wanted); expected_artifacts.append(wanted)
    equal(fc, {'contract_id': 'four_arch_all_outer_forecasts_before_targets_v1', 'protocol_sha256': r['protocol_sha256'],
        'fusion_freeze_sha256': digest(assets['fusion_freeze.json']), 'new_forecast_group_count': 40,
        'selected_outer_mask_count': 630, 'outer_targets_accessed': False, 'artifacts': expected_artifacts})
    access = d['target_access_log.json']
    if access['validation_used'] or access['final_test_used']: raise ValueError('Heldout role opened')
    inner_ids = {m['source_dataset_index'] for v in inner for m in v.metas}
    outer_ids = {m['source_dataset_index'] for c in outer for m in c['metas']}
    for kind, ids in (('inner', inner_ids), ('outer', outer_ids)):
        a = access[kind]
        if len(a['opened_source_indices']) != len(ids) or set(a['opened_source_indices']) != ids or a['validation_used'] or a['final_test_used']: raise ValueError('Target access scope differs')
    if (not access['inner']['all_inputs_verified_before_targets'] or not access['inner']['direct_role_labels_and_windows_disjoint']
        or access['inner']['full_meta_pipeline_independence_or_conformal_guarantee']
        or not access['outer']['all_fusion_forecasts_completed_before_targets'] or access['outer']['replayed_reference_cases'] != 2160): raise ValueError('Target gate declarations differ')
    rows = typed_rows(assets['example_channel_scores.csv']); strata = typed_rows(assets['stratum_scores.csv'], strata=True)
    core = read_json(root / 'configs/modeling/hybrid_outer_evaluation_protocol_v1.json')['core_outer_fold_ids']
    actual_strata, summary = build_summary(rows, core); equal(actual_strata, strata); equal(summary, d['summary.json'])
    refs = reference_rows(root); equal(rows[:len(refs)], refs)
    keyed = {}
    for row in rows:
        key = (row['outer_id'], row['example_id'], row['parameter_code'], row['method'])
        if key in keyed: raise ValueError('Duplicate score key')
        keyed[key] = row
    checks = 0
    for row in rows:
        if row['method'] not in ('four_equal_raw', 'four_weighted_raw'): continue
        prefix = (row['outer_id'], row['example_id'], row['parameter_code']); pipeline = 'equal_four' if row['method'] == 'four_equal_raw' else 'weighted_four'
        g = lookup[row['outer_id'], row['parameter_code'], row['window_family'], pipeline]
        for metric in ('bias_iqr', 'bias_raw'):
            equal(sum(g['weights'][c] * keyed[(*prefix, c)][metric] for c in COMPONENTS), row[metric]); checks += 1
        for metric in ('width50_iqr', 'width90_iqr'):
            equal(g['weights']['anchor_v'] * keyed[(*prefix, 'anchor_v')][metric], row[metric]); checks += 1
        adjusted = keyed[(*prefix, row['method'].replace('_raw', '_adjusted'))]
        for metric in ('nmae', 'mae_raw', 'bias_iqr', 'bias_raw'): equal(row[metric], adjusted[metric]); checks += 1
    return assets, {'status': 'passed_four_arch_development_archive_v1', 'source_zip_sha256': sha256(source),
        'report_sha256': digest(assets['report.json']), 'identity_sha256': r['identity_sha256'],
        'protocol_sha256': r['protocol_sha256'], 'parameters_sha256': r['fusion_parameters_sha256'],
        'output_hashes_verified': 12, 'forecast_manifests_reconstructed': 40, 'case_scores': len(rows),
        'stratum_scores': len(strata), 'old_case_scores_unchanged': len(refs), 'component_metric_relations_checked': checks,
        'all_summaries_reconstructed': True, 'local_raw_checkpoint_forecast_or_target_bytes_replayed': False,
        'inner_weights_or_deltas_refitted_locally': False, 'optimizer_steps': 0, 'validation_used': False, 'final_test_used': False}


def archive(root, source):
    assets, audit = validate(root, source); folder = Path(root) / REPORT_REL; folder.mkdir(parents=True, exist_ok=True)
    for name, raw in {**assets, 'results.zip': Path(source).read_bytes(), 'archive_validation.json': encoded(audit)}.items():
        path = folder / name
        if path.exists() and path.read_bytes() != raw: raise ValueError('Existing archive differs: ' + name)
        if not path.exists(): path.write_bytes(raw)
    return audit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('archive', type=Path)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2]); args = parser.parse_args()
    print(json.dumps(archive(args.root, args.archive), indent=2))
