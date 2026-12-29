"""Freeze CPU-only four-family fusion/ablation development after all generation."""
import argparse
import json
import zipfile
from pathlib import Path
from station_holdout_development_v1 import read_json, sha256, atomic_json
from audit_four_arch_predictions_v1 import validate, REPORT_REL as PRED_REL
from run_four_arch_development_v1 import PROTOCOL_REL, preflight
from build_station_holdout_pilot_bundle_v1 import BOOTSTRAP
from validate_python_global_names_v1 import validate_file

BUNDLE_REL = 'dist/CEVRE_PRO_four_arch_development_v1.pyz'
CODE = ('audit_four_arch_predictions_v1.py', 'four_arch_development_io_v1.py', 'run_four_arch_development_v1.py', 'build_four_arch_development_bundle_v1.py')


def bootstrap():
    s = BOOTSTRAP.replace('from train_station_holdout_pilot_v1 import run', 'from run_four_arch_development_v1 import run')
    s = s.replace('CEVRE_PRO_pilot_v1_', 'CEVRE_PRO_four_arch_development_v1_').replace('pilot_bundle_v1', 'four_arch_development_bundle_v1')
    first = s.index("fields=('status'"); last = s.index('print(json.dumps', first)
    return s[:first] + "fields=('status','inner_target_views','selection_unique_masks','calibration_unique_masks','outer_target_views','fitted_group_count','new_outer_forecast_groups','combined_case_score_rows','combined_stratum_rows','four_families_genuinely_contribute','optimizer_steps','new_diffusion_draws','validation_used','final_test_used','report','results_archive')\n" + s[last:]


def run(root):
    root = Path(root).resolve(); assets, audit = validate(root, root / PRED_REL / 'results.zip')
    if audit != read_json(root / PRED_REL / 'archive_validation.json'): raise ValueError('Completed prediction audit changed')
    release = read_json(root / 'dist/four_arch_predictions_v1_release.json')
    if sha256(root / release['package']) != release['package_sha256']: raise ValueError('Frozen prediction package changed')
    with zipfile.ZipFile(root / release['package']) as z: old = json.loads(z.read('payload_manifest.json'))
    files = set(old['file_sha256']) | {*(f'src/modeling/{n}' for n in CODE), *(f'{PRED_REL}/{n}' for n in (*assets, 'archive_validation.json'))}
    for name in files:
        if name.endswith('.py'): validate_file(root / name)
    new = read_json(root / PRED_REL / 'report.json')
    trained = read_json(root / 'data/interim/modeling/reports/four_arch_extension_training_v1/report.json')
    legacy = read_json(root / 'data/interim/modeling/reports/hybrid_inner_predictions_v1/report.json')
    prior_inner = read_json(root / 'data/interim/modeling/reports/hybrid_inner_development_v1/report.json')
    p = {'protocol_id': 'four_arch_development_v1', 'status': 'frozen_before_four_arch_target_reads',
        'purpose': 'Four genuinely contributing deep families; separate direct selection/calibration labels, paired exploratory outer comparison and point-only leave-one-family-out ablations. No new model training/sampling.',
        'payload_dependency_sha256': {n: sha256(root / n) for n in sorted(files)},
        'new_prediction_report_sha256': audit['report_sha256'], 'new_prediction_run_name': new['report'].split('/')[-2],
        'new_training_run_name': trained['report'].split('/')[-2], 'legacy_inner_prediction_run_name': legacy['report'].split('/')[-2],
        'legacy_inner_prediction_report_sha256': sha256(root / 'data/interim/modeling/reports/hybrid_inner_predictions_v1/report.json'),
        'prior_inner_fit_run_name': prior_inner['report'].split('/')[-2],
        'prior_inner_audit_sha256': sha256(root / 'data/interim/modeling/reports/hybrid_inner_development_v1/artifact_audit_completion.json'),
        'primary_pipeline_predeclared': 'four_weighted_adjusted; no outer-result-dependent switch. Equal-four and previous hybrids are references, all four point ablations are diagnostics.',
        'selection': '85 fixed candidates: equalquarters plus84 positive tenth-grid weights, minimum0.1 per architecture; hierarchical station/stratum/example physical MAE/FIT4-IQR on313 selection masks only. Stable ties prefer equal then lexicalID.',
        'calibration': 'Freeze selected weights; fit signed empirical50/90 interval-score quantiles on315 separate calibration masks only, same station/stratum/example/cell hierarchy. Force nested bounds preserving q50.',
        'target_order': 'Audit50 new point arrays+30CP,40 legacy inner marginal CSV+20CP,25 legacy outer source CSV+20CP and prior full-draw receipt before628 inner targets. Freeze150 specs, commit40 outer forecast groups, only then open630 outer TRAIN targets.',
        'legacy_draw_limit': 'This stage consumes completed hashed marginal quantile CSVs; prior full-draw audit receipt verified, raw retained draw NPY files not reaudited.',
        'partition': 'Fixed metadata window-overlap components;313 selection/315 calibration, no direct label/window overlap. Upstream crossfit training means this is not full pipeline independence/conformal guarantee.',
        'expected_counts': {'new_point_groups': 50, 'legacy_inner_groups': 40, 'legacy_outer_groups': 25, 'checkpoint_byte_checks': 70,
            'inner_unique_masks': 628, 'inner_case_channel_records': 4280, 'fitted_group_specs': 150,
            'outer_unique_masks': 630, 'outer_forecast_groups': 40, 'outer_forecast_rows': 4082880,
            'old_case_scores_reused': 9720, 'new_case_scores': 10800, 'combined_case_scores': 20520, 'combined_strata': 10260},
        'metrics': 'Same physical q50 NMAE/bias/WIS/coverage/width hierarchy. Four core stations equal, Bad River separate, common interpolation support. Replay2160 legacy reference case scores to check target alignment.',
        'ablation_semantics': 'Zero one selected family weight, renormalize other3, score q50 only. Saved constant five-column point representation is storage, not a stochastic distribution or calibrated interval.',
        'resume': 'No committed parameter/forecast changes. Reuse byte-identical saved forecasts; before report cache reuse recheck source and output hashes. Missing/changed committed inputs stop.',
        'outer630_is_reused_exploratory_development': True, 'optimizer_steps': 0, 'new_diffusion_draws': 0,
        'final_full_training_completed': False, 'final_model_selected': False, 'confidence_intervals_computed': False,
        'validation_used': False, 'final_test_access_permitted': False}
    atomic_json(root / PROTOCOL_REL, p); preflight(root, root); files.add(PROTOCOL_REL)
    manifest = {'contract_id': 'four_arch_development_bundle_v1', 'protocol_sha256': sha256(root / PROTOCOL_REL),
        'file_sha256': {n: sha256(root / n) for n in sorted(files)}}
    content = {n: (root / n).read_bytes() for n in sorted(files)}
    content['payload_manifest.json'] = (json.dumps(manifest, ensure_ascii=False, indent=2) + '\n').encode(); content['__main__.py'] = bootstrap().encode()
    with zipfile.ZipFile(root / BUNDLE_REL, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, data in content.items():
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 14, 0, 0, 0)); info.compress_type = zipfile.ZIP_DEFLATED; info.external_attr = 0o100644 << 16
            z.writestr(info, data)
    result = {'status': 'ready_four_arch_hybrid_development_v1_cpu_execution_pending', 'package': BUNDLE_REL,
        'package_sha256': sha256(root / BUNDLE_REL), 'package_bytes': (root / BUNDLE_REL).stat().st_size, 'payload_file_count': len(files),
        'protocol': PROTOCOL_REL, 'protocol_sha256': sha256(root / PROTOCOL_REL), 'new_prediction_report_sha256': audit['report_sha256'],
        'inner_masks': 628, 'selection_masks': 313, 'calibration_masks': 315, 'outer_masks': 630,
        'fitted_specs': 150, 'outer_forecast_groups': 40, 'combined_case_scores': 20520, 'combined_strata': 10260,
        'optimizer_steps_executed_locally': 0, 'new_target_views_opened_locally': 0, 'validation_used': False, 'final_test_used': False}
    atomic_json(root / 'dist/four_arch_development_v1_release.json', result); print(json.dumps(result, indent=2)); return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2]); run(parser.parse_args().root)
