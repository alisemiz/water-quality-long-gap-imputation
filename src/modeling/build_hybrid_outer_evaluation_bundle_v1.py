"""Freeze learned inner parameters and their outer TRAIN application only."""
import argparse,json,zipfile
from pathlib import Path
from station_holdout_development_v1 import read_json,sha256,atomic_json
from audit_hybrid_inner_development_archive_v1 import validate,REPORT_REL
from run_hybrid_inner_development_v1 import PROTOCOL_REL as INNER_PROTOCOL,OUTPUTS as INNER_OUTPUTS
from hybrid_outer_application_v1 import PROTOCOL_REL,FREEZE_REL,outer_contexts
from validate_python_global_names_v1 import validate_file
from build_station_holdout_pilot_bundle_v1 import BOOTSTRAP as ORIGINAL_BOOTSTRAP

BUNDLE_REL='dist/CEVRE_PRO_hybrid_outer_evaluation_v1.pyz'
REFERENCE='data/interim/modeling/reports/interpolation_anchor_scores_v1/example_channel_scores.csv'
CODE=('hybrid_outer_application_v1.py','evaluate_hybrid_outer_v1.py','build_hybrid_outer_evaluation_bundle_v1.py','audit_hybrid_inner_development_archive_v1.py')
SOURCE_SETS=({'family':'absolute','scoring_protocol':'configs/modeling/station_holdout_scoring_protocol_v1.json',
    'generation_protocol':'configs/modeling/station_holdout_predictions_protocol_v1.json',
    'components':{'absolute_v':'v','absolute_tcn':'deterministic_tcn','interpolation':'interpolation'}},
    {'family':'anchor','scoring_protocol':'configs/modeling/interpolation_anchor_scoring_protocol_v1.json',
    'generation_protocol':'configs/modeling/interpolation_anchor_predictions_protocol_v1_1.json',
    'components':{'anchor_v':'anchor_v','anchor_tcn':'anchor_tcn'}})

def bootstrap():
    s=ORIGINAL_BOOTSTRAP.replace('from train_station_holdout_pilot_v1 import run','from evaluate_hybrid_outer_v1 import run')
    s=s.replace('CEVRE_PRO_pilot_v1_','CEVRE_PRO_hybrid_outer_eval_v1_').replace('pilot_bundle_v1','hybrid_outer_evaluation_bundle_v1')
    start=s.index("fields=('status'");end=s.index('print(json.dumps',start)
    return s[:start]+"fields=('status','selected_outer_target_views','new_hybrid_forecast_groups','hybrid_weights_refitted','interval_adjustments_refitted','optimizer_steps','new_reverse_draws','validation_used','final_test_used','report','results_archive')\n"+s[end:]

def run(root):
    root=Path(root).resolve();assets,v=validate(root,root/REPORT_REL/'results.zip')
    if v!=read_json(root/REPORT_REL/'archive_validation.json'):raise ValueError('Learned-rule archive evidence changed')
    inner=read_json(root/INNER_PROTOCOL);contexts=outer_contexts(root,root)
    files=set(inner['payload_dependency_sha256'])|{INNER_PROTOCOL,*(f'{REPORT_REL}/{n}' for n in ('report.json',*INNER_OUTPUTS,'archive_validation.json')),
        *(f'src/modeling/{n}' for n in CODE),REFERENCE}
    for source in SOURCE_SETS:
        for rel in (source['scoring_protocol'],source['generation_protocol']):
            config=read_json(root/rel);files.add(rel);files.update(config['payload_dependency_sha256'])
            for n,expected in config['payload_dependency_sha256'].items():
                if sha256(root/n)!=expected:raise ValueError('Old frozen source changed: '+n)
    old_report_path=root/'data/interim/modeling/reports/interpolation_anchor_scores_v1/report.json';old_report=read_json(old_report_path)
    if sha256(root/REFERENCE)!=next(a['sha256'] for a in old_report['output_artifacts'] if a['path']=='example_channel_scores.csv'):raise ValueError('Frozen reference score CSV changed')
    files.add(str(old_report_path.relative_to(root)).replace(chr(92),'/'))
    pilot=read_json(root/'configs/modeling/interpolation_anchor_pilot_protocol_v1.json')
    freeze={'contract_id':'hybrid_outer_train_development_freeze_v1','status':'frozen_for_outer_train_development_only',
        'inner_results_zip_sha256':v['source_zip_sha256'],'inner_report_sha256':v['report_sha256'],
        'pipeline_parameters_sha256':v['pipeline_parameters_sha256'],'inner_development_protocol_sha256':sha256(root/INNER_PROTOCOL),
        'pipeline_names':['point_pool','generative_pool'],'fitted_channel_family_rules':150,
        'outer_metric_iqr_by_fold':{c['spec'].fold_id:c['entry']['metric_normalizer_iqr_by_channel'] for c in contexts},
        'refitting_permitted':False,'candidate_grid_changes_permitted':False,'calibration_changes_permitted':False,
        'outer630_is_reused_exploratory_development':True,'final_model_selected':False,'final_test_access_permitted':False}
    atomic_json(root/FREEZE_REL,freeze);files.add(FREEZE_REL)
    for name in files:
        if name.endswith('.py'):validate_file(root/name)
    p={'protocol_id':'hybrid_outer_evaluation_v1','status':'frozen_before_outer_targets',
        'purpose':'Apply the exact two inner-learned marginal quantile pool rules to heldout TRAIN station FIT4 outputs, then evaluate unchanged original630 masks.',
        'payload_dependency_sha256':{n:sha256(root/n) for n in sorted(files)},'frozen_dependency_sha256':pilot['frozen_dependency_sha256'],
        'pipeline_parameters_sha256':v['pipeline_parameters_sha256'],'rules_freeze_sha256':sha256(root/FREEZE_REL),
        'inner_report_sha256':v['report_sha256'],'source_sets':list(SOURCE_SETS),'reference_scores':REFERENCE,
        'core_outer_fold_ids':[c['spec'].fold_id for c in contexts if c['spec'].heldout_station_id!='USGS-04027000'],
        'bad_river_supplemental_fold_id':'holdout_USGS-04027000','source_prediction_group_count':25,'source_checkpoint_count':20,
        'new_forecast_group_count':20,'new_hybrid_forecast_rows':2041440,'outer_target_mask_count':630,
        'reference_scores_reused':5400,'new_hybrid_case_score_rows':4320,'combined_case_score_rows':9720,'combined_stratum_rows':4860,
        'application':'Same frozen per-outer/channel/family weights and deltas; own outer-FIT4 raw IQR. Q(u)=sum(w Q_k(u)), constant Q for deterministic points. Not a probability mixture. Keep q50 identical before/after interval adjustment, enforce nested50/90 bounds.',
        'target_gate':'Verify25 original prediction manifest/CSV key/hash/support bindings plus20 used FIT4 checkpoint byte hashes. Persist/hash all20 new hybrid forecast groups first. Only then construct TRAIN target loader, read exactly630 selected target views once; no inner628 target reopening.',
        'metrics':'q50 MAE/IQR, signed bias/IQR, WIS K2 with denominator2.5, inclusive50/90 coverage and normalized interval widths. Equal cells within example/channel -> equal examples within108 strata -> equal strata per fold -> equal four core station folds. Bad River separate. Interpolation contrasts on common support; no CIs.',
        'reference_policy':'Reuse unchanged five-component case scores from completed residual screen; epsilon omitted. Do not rerun old learned models, regenerate diffusion or refit any rule.',
        'evaluation_limit':'Outer630 was repeatedly seen during development: exploratory station-disjoint comparison, not untouched validation or new-station population proof. No automatic winner or final-test freeze.',
        'technical_stop':'Any source/lineage/checkpoint/CSV/unit/mask/forecast/parameter mismatch or nonfinite value: stop; no clipping, retuning or task exclusion.',
        'hybrid_refitting_permitted':False,'optimizer_steps':0,'new_reverse_draws':0,'validation_used':False,'final_test_access_permitted':False,'final_model_selected':False}
    atomic_json(root/PROTOCOL_REL,p);files.add(PROTOCOL_REL)
    manifest={'contract_id':'hybrid_outer_evaluation_bundle_v1','protocol_sha256':sha256(root/PROTOCOL_REL),'file_sha256':{n:sha256(root/n) for n in sorted(files)}}
    content={n:(root/n).read_bytes() for n in sorted(files)};content['payload_manifest.json']=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode();content['__main__.py']=bootstrap().encode()
    package=root/BUNDLE_REL
    with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for n,raw in content.items():
            entry=zipfile.ZipInfo(n,date_time=(2026,12,13,0,0,0));entry.compress_type=zipfile.ZIP_DEFLATED;entry.external_attr=0o100644<<16;z.writestr(entry,raw)
    result={'status':'ready_hybrid_outer_evaluation_v1_cpu_execution_pending','package':BUNDLE_REL,'package_sha256':sha256(package),
        'package_bytes':package.stat().st_size,'payload_file_count':len(files),'protocol':PROTOCOL_REL,'protocol_sha256':sha256(root/PROTOCOL_REL),
        'pipeline_parameters_sha256':v['pipeline_parameters_sha256'],'rules_freeze_sha256':sha256(root/FREEZE_REL),'outer_masks':630,
        'optimizer_steps_executed_locally':0,'new_reverse_draws':0,'outer_target_views_opened_locally':0,
        'hybrid_weights_refitted':False,'interval_adjustments_refitted':False,'validation_used':False,'final_test_used':False}
    atomic_json(root/'dist/hybrid_outer_evaluation_v1_release.json',result);print(json.dumps(result,indent=2));return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);run(p.parse_args().root)
