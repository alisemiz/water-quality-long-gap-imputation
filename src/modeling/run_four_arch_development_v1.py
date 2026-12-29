"""Frozen four-family fusion: input audit -> inner fit -> outer forecast -> score."""
import csv
import math
import platform
import zipfile
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
from station_holdout_development_v1 import read_json, sha256, atomic_json, digest_json
from generate_four_arch_predictions_v1 import preflight as prediction_preflight
from audit_four_arch_predictions_v1 import frames_for, REPORT_REL as NEW_PRED_REL
from prepare_four_arch_partition_v1 import PARTITION_REL
from four_arch_fusion_math_v1 import COMPONENTS, pool, select_weights, calibrate
from hybrid_quantile_pool_development_v1 import score, METRICS, adjust_intervals
from hybrid_outer_application_v1 import verify_source_predictions
from audit_hybrid_outer_archive_v1 import independent_summary
from station_holdout_prediction_artifacts_v1 import target_layout
from multistation_dataset import CHANNEL_CODES
from four_arch_development_io_v1 import (new_inputs, old_inner_inputs, verify_sources, validate_source_gate, Targets,
    target, component_quantiles, commit_forecast, verify_forecasts)

PROTOCOL_REL = 'configs/modeling/four_arch_development_protocol_v1.json'
OLD_OUTER_REL = 'data/interim/modeling/reports/hybrid_outer_evaluation_v1'
HYBRID_METHODS = ('four_equal_raw', 'four_equal_adjusted', 'four_weighted_raw', 'four_weighted_adjusted')
ABLATIONS = tuple('without_' + c + '_point' for c in COMPONENTS)
METHODS = (*HYBRID_METHODS, *ABLATIONS)
NEW_SCORE_METHODS = ('anchor_bigru', 'anchor_patch_transformer', *METHODS)
OUTPUTS = ('identity.json', 'protocol.json', 'metadata_partition.json', 'source_gate.json', 'runtime_contracts.json',
    'fusion_parameters.json', 'fusion_freeze.json', 'forecast_completion.json', 'summary.json',
    'example_channel_scores.csv', 'stratum_scores.csv', 'target_access_log.json')


def preflight(root, payload):
    root, payload = Path(root), Path(payload); p = read_json(payload / PROTOCOL_REL)
    if (p['protocol_id'] != 'four_arch_development_v1' or p['status'] != 'frozen_before_four_arch_target_reads'
        or p['optimizer_steps'] or p['new_diffusion_draws'] or p['validation_used'] or p['final_test_access_permitted']):
        raise ValueError('Four-architecture development scope differs')
    for name, expected in p['payload_dependency_sha256'].items():
        if sha256(payload / name) != expected: raise ValueError('Development payload changed: ' + name)
    _, training, trained, scopes = prediction_preflight(root, payload)
    if sha256(payload / NEW_PRED_REL / 'report.json') != p['new_prediction_report_sha256']: raise ValueError('Completed new forecast evidence changed')
    inner, outer, frames = frames_for(root, payload, training, scopes)
    return p, training, scopes, inner, outer, frames


def inner_records(np, base, views, new, old, outer, partition, proof):
    allowed = {m['source_dataset_index'] for v in views for m in v.metas}
    roles = {r['source_dataset_index']: r for r in partition['examples']}
    if allowed != set(roles): raise PermissionError('Inner label frame differs from frozen partition')
    guard = Targets(base.loss_targets_at, allowed, proof, 'inner'); records = []
    iqrs = {c['spec'].fold_id: c['entry']['metric_normalizer_iqr_by_channel'] for c in outer}
    fit_ids = {c['spec'].fold_id: list(c['spec'].fit_station_ids) for c in outer}
    from multistation_dataset import MultistationMaskedDataset
    with patch.object(base, 'loss_targets_at', side_effect=guard), patch.object(MultistationMaskedDataset, '__getitem__', side_effect=PermissionError('Use only inner target permit')):
        for view in views:
            a = view.assignment; fold, sid = a['outer_id'], a['inner_heldout_station_id']; relative = f'inner/{fold}/{sid}'
            for meta in view.metas:
                eid = meta['example_id']; role = roles[meta['source_dataset_index']]
                if role['example_id'] != eid or role['station_id'] != sid: raise ValueError('Partition/source mapping differs')
                y, codes = target(np, base, meta)
                q = component_quantiles(np, old[fold, sid, 'anchor_tcn'][eid], old[fold, sid, 'anchor_v'][eid],
                    new[relative, 'anchor_bigru'][eid], new[relative, 'anchor_patch_transformer'][eid])
                for code in CHANNEL_CODES:
                    idx = [i for i, c in enumerate(codes) if c == code]
                    if not idx: continue
                    records.append({'outer_id': fold, 'outer_heldout_station_id': a['outer_heldout_station_id'], 'outer_fit_station_ids': fit_ids[fold],
                        'station_id': sid, 'example_id': eid, 'parameter_code': code, 'window_family': meta['window_family'],
                        'pattern_id': meta['pattern_id'], 'duration': meta['masked_steps_per_channel'], 'iqr': iqrs[fold][code],
                        'partition_role': role['partition_role'], 'component_id': role['component_id'], 'q': q[idx], 'target': y[idx]})
            print(f'Inner labels loaded: {fold}/{sid}; permitted unique views {len(guard.opened)}/628.', flush=True)
    if len(guard.opened) != 628 or len(records) != 4280: raise ValueError('Expected628 inner masks/4280 example-channel records')
    return records, {'unique_inner_target_views': 628, 'opened_source_indices': guard.opened,
        'selection_unique_masks': sum(r['partition_role'] == 'weight_selection' for r in roles.values()),
        'calibration_unique_masks': sum(r['partition_role'] == 'interval_calibration' for r in roles.values()),
        'all_inputs_verified_before_targets': True, 'direct_role_labels_and_windows_disjoint': True,
        'full_meta_pipeline_independence_or_conformal_guarantee': False, 'validation_used': False, 'final_test_used': False}


def fit_with_progress(np, records):
    groups = defaultdict(list)
    for r in records: groups[r['outer_id'], r['parameter_code'], r['window_family']].append(r)
    specs = []
    for number, (key, items) in enumerate(sorted(groups.items()), 1):
        selection = [r for r in items if r['partition_role'] == 'weight_selection']; calibration = [r for r in items if r['partition_role'] == 'interval_calibration']
        expected = set(items[0]['outer_fit_station_ids'])
        if expected != {r['station_id'] for r in selection} or expected != {r['station_id'] for r in calibration} or any(r['station_id'] == r['outer_heldout_station_id'] for r in items):
            raise PermissionError('Four inner stations excluding outer required for each direct fit role')
        if {(r['station_id'], r['example_id']) for r in selection} & {(r['station_id'], r['example_id']) for r in calibration}:
            raise PermissionError('Direct selection/calibration target overlap')
        selected = select_weights(np, selection)
        for pipeline, weights in (('equal_four', [.25] * 4), ('weighted_four', selected['weights'])):
            if min(weights) < .1: raise AssertionError('Required architecture lost its contribution')
            specs.append({'outer_id': key[0], 'parameter_code': key[1], 'window_family': key[2], 'pipeline': pipeline,
                'weights': dict(zip(COMPONENTS, weights)), 'candidate_id': 'equal_four' if pipeline == 'equal_four' else selected['id'],
                'selection_nmae': selected['selection_nmae'] if pipeline == 'weighted_four' else None,
                'selection_case_count': len(selection), 'calibration_case_count': len(calibration), 'fit_station_ids': sorted(expected),
                **calibrate(np, calibration, weights)})
        print(f'Four-member weight/calibration groups fitted: {number}/75; outer targets sealed.', flush=True)
    if len(specs) != 150: raise ValueError('Expected150 four-member fit specs')
    return {'contract_id': 'four_arch_inner_fusion_fit_v1', 'component_order': list(COMPONENTS), 'groups': specs,
        'direct_selection_calibration_labels_disjoint': True, 'outer_targets_used_for_fit': False,
        'full_meta_pipeline_independence_or_conformal_guarantee': False, 'validation_used': False, 'final_test_used': False}


def freeze(output, fitted, protocol_sha, source_gate_sha, partition_sha):
    output = Path(output); path = output / 'fusion_parameters.json'
    if path.exists() and read_json(path) != fitted: raise ValueError('Frozen fusion parameters changed; do not overwrite')
    if not path.exists(): atomic_json(path, fitted)
    result = {'contract_id': 'four_arch_rules_freeze_before_outer_targets_v1', 'protocol_sha256': protocol_sha,
        'source_gate_sha256': source_gate_sha, 'partition_sha256': partition_sha, 'parameters_sha256': sha256(path),
        'outer_targets_used_for_fit': False, 'final_test_access_permitted': False}
    fp = output / 'fusion_freeze.json'
    if fp.exists() and read_json(fp) != result: raise ValueError('Fusion freeze changed')
    if not fp.exists(): atomic_json(fp, result)
    return result


def apply_case(np, context, meta, new, legacy, fitted):
    fold, eid = context['spec'].fold_id, meta['example_id']; relative = f'outer/{fold}'
    q = component_quantiles(np, legacy[fold, 'anchor_tcn'][0][eid], legacy[fold, 'anchor_v'][0][eid],
        new[relative, 'anchor_bigru'][eid], new[relative, 'anchor_patch_transformer'][eid])
    codes = [key[3] for key, i in target_layout(meta)]; outputs = {m: np.empty((len(q), 5), dtype=np.float64) for m in METHODS}
    specs = {(s['outer_id'], s['parameter_code'], s['window_family'], s['pipeline']): s for s in fitted['groups']}
    for code in CHANNEL_CODES:
        idx = [i for i, c in enumerate(codes) if c == code]
        if not idx: continue
        for pipeline, prefix in (('equal_four', 'four_equal'), ('weighted_four', 'four_weighted')):
            spec = specs[fold, code, meta['window_family'], pipeline]
            if spec['fit_station_ids'] != sorted(context['spec'].fit_station_ids) or meta['station_id'] in spec['fit_station_ids']:
                raise PermissionError('Outer station entered fit rule')
            weights = [spec['weights'][c] for c in COMPONENTS]
            if min(weights) < .1: raise ValueError('Four-member contribution requirement violated')
            raw = pool(np, q[idx], weights); adjusted = adjust_intervals(np, raw, context['entry']['metric_normalizer_iqr_by_channel'][code], spec['delta50_iqr'], spec['delta90_iqr'])
            if not np.array_equal(raw[:, 2], adjusted[:, 2]): raise AssertionError('Calibration changed point forecast')
            outputs[prefix + '_raw'][idx] = raw; outputs[prefix + '_adjusted'][idx] = adjusted
            if pipeline == 'weighted_four':
                for i, name in enumerate(ABLATIONS):
                    reduced = list(weights); reduced[i] = 0.; total = sum(reduced); reduced = [w / total for w in reduced]
                    point = pool(np, q[idx], reduced)[:, 2]
                    outputs[name][idx] = point[:, None]  # Point-only ablations; no interval quality claim.
    return outputs


def forecasts(np, output, contexts, new, legacy, fitted, protocol_sha):
    output = Path(output); artifacts = []; saved = {}
    for context in contexts:
        fold = context['spec'].fold_id
        cases = {m['example_id']: apply_case(np, context, m, new, legacy, fitted) for m in context['metas']}
        for method in METHODS:
            folder = output / 'forecasts' / fold / method
            binding = {'protocol_sha256': protocol_sha, 'fusion_freeze_sha256': sha256(output / 'fusion_freeze.json'),
                'fold_identity': context['spec'].identity(), 'method': method, 'source_gate_sha256': sha256(output / 'source_gate.json')}
            mf, values = commit_forecast(np, folder, context['metas'], binding, {eid: row[method] for eid, row in cases.items()}, completed=(output / 'forecast_completion.json').exists())
            saved[fold, method] = values
            artifacts.append({'fold_id': fold, 'method': method, 'manifest': str((folder / 'prediction_manifest.json').relative_to(output)).replace(chr(92), '/'),
                'manifest_sha256': sha256(folder / 'prediction_manifest.json'), 'prediction_sha256': mf['prediction_sha256'], 'row_count': mf['frame']['row_count']})
            print(f'Committed four-family/ablation outer forecasts: {len(artifacts)}/40; outer targets sealed.', flush=True)
    if len(artifacts) != 40 or sum(a['row_count'] for a in artifacts) != 4082880: raise ValueError('Incomplete four-architecture outer forecast grid')
    result = {'contract_id': 'four_arch_all_outer_forecasts_before_targets_v1', 'protocol_sha256': protocol_sha,
        'fusion_freeze_sha256': sha256(output / 'fusion_freeze.json'), 'new_forecast_group_count': 40,
        'selected_outer_mask_count': 630, 'outer_targets_accessed': False, 'artifacts': artifacts}
    path = output / 'forecast_completion.json'
    if path.exists() and read_json(path) != result: raise ValueError('Committed forecast completion changed')
    if not path.exists(): atomic_json(path, result)
    verify_forecasts(output, artifacts); return saved, result


def reference_rows(payload):
    with (Path(payload) / OLD_OUTER_REL / 'example_channel_scores.csv').open(encoding='utf-8', newline='') as handle: rows = list(csv.DictReader(handle))
    for r in rows:
        for k in ('duration', 'target_cell_count'): r[k] = int(r[k])
        for k in ('available', 'interpolation_common_support'): r[k] = r[k] == 'True'
        for k in METRICS: r[k] = float(r[k]) if r[k] != '' else None
    if len(rows) != 9720: raise ValueError('Reference frame must remain9720 cases')
    return rows


def score_outer(np, base, payload, contexts, new, legacy, saved, completion):
    rows = reference_rows(payload); refs = {(r['outer_id'], r['example_id'], r['parameter_code'], r['method']): r for r in rows}
    guard = Targets(base.loss_targets_at, {m['source_dataset_index'] for c in contexts for m in c['metas']}, completion, 'outer')
    from multistation_dataset import MultistationMaskedDataset
    with patch.object(base, 'loss_targets_at', side_effect=guard), patch.object(MultistationMaskedDataset, '__getitem__', side_effect=PermissionError('Use only outer target permit')):
        for context in contexts:
            fold = context['spec'].fold_id
            for meta in context['metas']:
                eid = meta['example_id']; y, codes = target(np, base, meta)
                for code in CHANNEL_CODES:
                    idx = [i for i, c in enumerate(codes) if c == code]
                    if not idx: continue
                    old = refs[fold, eid, code, 'point_pool_raw']; common = {k: v for k, v in old.items() if k not in (*METRICS, 'method', 'available')}
                    iqr = context['entry']['metric_normalizer_iqr_by_channel'][code]
                    # Replay two fixed references to detect target/unit/alignment mismatch.
                    for component in ('anchor_tcn', 'anchor_v'):
                        replay = score(np, y[idx], legacy[fold, component][0][eid][idx], iqr, probabilistic=component == 'anchor_v')
                        expected = refs[fold, eid, code, component]
                        if any((replay[k] is None) != (expected[k] is None) or (replay[k] is not None and not math.isclose(replay[k], expected[k], rel_tol=2e-9, abs_tol=2e-10)) for k in METRICS):
                            raise AssertionError('Fixed legacy reference does not reproduce on permitted targets')
                    for method in NEW_SCORE_METHODS:
                        if method in ('anchor_bigru', 'anchor_patch_transformer'):
                            points = new[f'outer/{fold}', method][eid][idx]; q = np.repeat(points[:, None], 5, axis=1)
                        else: q = saved[fold, method][eid][idx]
                        rows.append({**common, 'method': method, 'available': True,
                            **score(np, y[idx], q, iqr, probabilistic=method in HYBRID_METHODS)})
            print(f'Outer TRAIN fold scored: {fold}; unique permitted target views {len(guard.opened)}/630.', flush=True)
    if len(rows) != 20520 or len(guard.opened) != 630: raise ValueError('Expected20520 case scores and630 target views')
    return rows, {'unique_outer_target_views': 630, 'opened_source_indices': guard.opened,
        'all_fusion_forecasts_completed_before_targets': True, 'replayed_reference_cases': 2160, 'validation_used': False, 'final_test_used': False}


def build_summary(rows, core):
    strata, summary = independent_summary(rows, set(core))
    if len(rows) != 20520 or len(strata) != 10260: raise ValueError('Four-architecture summary scope differs')
    baseline = next(r['nmae'] for r in summary['common_interpolation_support_core_macro'] if r['method'] == 'interpolation')
    summary['descriptive_paired_point_contrasts'].extend({'method': m, 'reference': 'interpolation',
        'paired_core_macro_nmae_difference': next(r['nmae'] for r in summary['common_interpolation_support_core_macro'] if r['method'] == m) - baseline,
        'confidence_interval_computed': False} for m in NEW_SCORE_METHODS)
    summary.pop('weight_or_interval_refitting_performed')
    summary.update(inner_four_arch_weights_fitted=True, direct_selection_calibration_labels_disjoint=True,
        full_meta_pipeline_independence_or_conformal_guarantee=False)
    summary.update(new_methods=list(NEW_SCORE_METHODS), point_only_ablations=list(ABLATIONS), four_member_minimum_weight=.1,
        outer_target_dependent_refitting=False, final_full_training_completed=False)
    return strata, summary


def package_results(output, report):
    output = Path(output); temp = output / 'results.zip.tmp'
    if [a['path'] for a in report['output_artifacts']] != list(OUTPUTS): raise ValueError('Four-architecture result allowlist differs')
    with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in ('report.json', *OUTPUTS): z.write(output / name, arcname=name)
    temp.replace(output / 'results.zip')


def runtime_checks(np):
    q = np.zeros((2, 4, 5)); q[:, 1, :] = np.asarray([-2., -1., 0., 1., 2.]); raw = pool(np, q, [.25] * 4)
    np.testing.assert_array_equal(raw, np.tile([-.5, -.25, 0., .25, .5], (2, 1)))
    for d50, d90 in ((1., 2.), (-1., -2.)):
        adjusted = adjust_intervals(np, raw, 2., d50, d90)
        if not np.array_equal(adjusted[:, 2], raw[:, 2]) or np.any(np.diff(adjusted, axis=1) < 0): raise AssertionError('Four-member interval/point contract failed')
    return {'status': 'passed_four_arch_fusion_runtime_v1', 'coherent_pool_and_nested_point_preservation': True,
        'real_targets_accessed': False, 'optimizer_steps': 0}


def run(root, payload, output_dir, *, preflight_only=False):
    root, payload, runs = Path(root).resolve(), Path(payload).resolve(), Path(output_dir).resolve()
    print('Four-family hybrid development: checking all source contracts; no training/diffusion sampling.', flush=True)
    p, training, scopes, inner, outer, frames = preflight(root, payload)
    if preflight_only: return {'status': 'passed_four_arch_development_preflight_v1', 'inner_masks': 628, 'outer_masks': 630, 'optimizer_steps': 0}
    import numpy as np
    from multistation_dataset import MultistationMaskedDataset
    if not platform.python_version().startswith('3.13.') or np.__version__ != '2.1.3': raise RuntimeError('Use existing Colab Python3.13.x/NumPy2.1.3; no installation changes')
    protocol_sha = sha256(payload / PROTOCOL_REL); output = runs / ('four_arch_development_v1_' + protocol_sha[:12])
    if root == output or root in output.parents or payload == output or payload in output.parents: raise ValueError('Output must be separate')
    identity = {'contract_id': 'four_arch_development_run_v1', 'protocol_sha256': protocol_sha,
        'payload_manifest_sha256': sha256(payload / 'payload_manifest.json'), 'new_prediction_report_sha256': p['new_prediction_report_sha256'],
        'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'device': 'cpu'}}
    if (output / 'identity.json').exists() and read_json(output / 'identity.json') != identity: raise ValueError('Development identity changed')
    if not (output / 'identity.json').exists(): atomic_json(output / 'identity.json', identity)
    for name, source in (('protocol.json', payload / PROTOCOL_REL), ('metadata_partition.json', payload / PARTITION_REL)):
        if (output / name).exists() and (output / name).read_bytes() != source.read_bytes(): raise ValueError('Output contract copy changed')
        if not (output / name).exists(): (output / name).write_bytes(source.read_bytes())
    base = MultistationMaskedDataset(root, 'train')
    deny = PermissionError('All targets sealed until every consumed forecast is audited')
    with patch.object(base, 'loss_targets_at', side_effect=deny), patch.object(MultistationMaskedDataset, '__getitem__', side_effect=deny):
        new, new_gate = new_inputs(np, payload, runs, frames, p)
        legacy_inner, old_inner_gate = old_inner_inputs(np, payload, runs, inner, p)
        old_outer_protocol = read_json(payload / 'configs/modeling/hybrid_outer_evaluation_protocol_v1.json')
        legacy_outer, old_outer_gate = verify_source_predictions(np, payload, runs, outer, old_outer_protocol)
    gate = {'status': 'passed_four_arch_input_gate_v1', 'new_prediction_report_sha256': p['new_prediction_report_sha256'],
        'new_points': new_gate, 'legacy_inner': old_inner_gate, 'legacy_outer': old_outer_gate, 'target_views_opened': 0,
        'validation_used': False, 'final_test_used': False}
    validate_source_gate(gate)
    verify_sources(gate)
    if (output / 'source_gate.json').exists() and read_json(output / 'source_gate.json') != gate: raise ValueError('Source gate changed on resume')
    if not (output / 'source_gate.json').exists(): atomic_json(output / 'source_gate.json', gate)
    if (output / 'report.json').exists():
        done = read_json(output / 'report.json')
        if done['status'] != 'completed_four_arch_hybrid_development_v1' or done['identity_sha256'] != sha256(output / 'identity.json') or any(sha256(output / a['path']) != a['sha256'] for a in done['output_artifacts']): raise ValueError('Completed development outputs changed')
        verify_forecasts(output, read_json(output / 'forecast_completion.json')['artifacts']); package_results(output, done); return done
    atomic_json(output / 'runtime_contracts.json', runtime_checks(np))
    print('All inputs verified. Opening only628 inner TRAIN masks:313 selection/315 calibration.', flush=True)
    records, inner_access = inner_records(np, base, inner, new, legacy_inner, outer, read_json(payload / PARTITION_REL), gate)
    fitted = fit_with_progress(np, records)
    freeze(output, fitted, protocol_sha, sha256(output / 'source_gate.json'), sha256(output / 'metadata_partition.json'))
    del records, legacy_inner
    new = {key: value for key, value in new.items() if key[0].startswith('outer/')}
    legacy_outer = {key: value for key, value in legacy_outer.items() if key[1] in ('anchor_tcn', 'anchor_v')}
    saved, completion = forecasts(np, output, outer, new, legacy_outer, fitted, protocol_sha)
    verify_sources(gate)
    print('All40 four-family/ablation outer forecasts committed. Opening only630 outer TRAIN targets.', flush=True)
    rows, outer_access = score_outer(np, base, payload, outer, new, legacy_outer, saved, completion)
    strata, summary = build_summary(rows, read_json(payload / 'configs/modeling/hybrid_outer_evaluation_protocol_v1.json')['core_outer_fold_ids'])
    verify_sources(gate); verify_forecasts(output, completion['artifacts'])
    from evaluate_hybrid_outer_v1 import table
    atomic_json(output / 'summary.json', summary); table(output / 'example_channel_scores.csv', rows); table(output / 'stratum_scores.csv', strata)
    atomic_json(output / 'target_access_log.json', {'inner': inner_access, 'outer': outer_access, 'validation_used': False, 'final_test_used': False})
    result = {'status': 'completed_four_arch_hybrid_development_v1', 'identity_sha256': sha256(output / 'identity.json'), 'protocol_sha256': protocol_sha,
        'new_prediction_report_sha256': p['new_prediction_report_sha256'], 'fusion_parameters_sha256': sha256(output / 'fusion_parameters.json'),
        'new_point_groups_verified': 50, 'legacy_inner_groups_verified': 40, 'legacy_outer_groups_verified': 25,
        'checkpoint_byte_checks_new': 30, 'checkpoint_byte_checks_legacy_inner': 20, 'checkpoint_byte_checks_legacy_outer': 20,
        'inner_target_views': 628, 'selection_unique_masks': 313, 'calibration_unique_masks': 315, 'outer_target_views': 630,
        'fitted_group_count': 150, 'new_outer_forecast_groups': 40, 'combined_case_score_rows': 20520, 'combined_stratum_rows': 10260,
        'four_families_genuinely_contribute': True, 'minimum_four_member_weight': .1, 'direct_fit_calibration_labels_disjoint': True,
        'full_meta_pipeline_independence_or_conformal_guarantee': False, 'outer_target_dependent_refitting': False,
        'optimizer_steps': 0, 'new_diffusion_draws': 0, 'validation_used': False, 'final_test_used': False,
        'final_full_training_completed': False, 'final_model_selected': False, 'confidence_intervals_computed': False,
        'outer630_is_reused_exploratory_development': True,
        'output_artifacts': [{'path': name, 'sha256': sha256(output / name)} for name in OUTPUTS],
        'report': str(output / 'report.json'), 'results_archive': str(output / 'results.zip')}
    atomic_json(output / 'report.json', result); package_results(output, result); return result
