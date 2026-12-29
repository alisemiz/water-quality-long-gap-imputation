"""Freeze limited hybrid/interval development before opening any inner targets."""
import argparse,json,zipfile
from pathlib import Path
from station_holdout_development_v1 import read_json,sha256,atomic_json
from hybrid_quantile_pool_development_v1 import COMPONENTS,candidates
from run_hybrid_inner_development_v1 import PROTOCOL_REL
from validate_hybrid_inner_prediction_report_v1 import validate,REPORT_REL
from hybrid_inner_prediction_artifacts_v1 import PROTOCOL_REL as GENERATION_PROTOCOL_REL
from validate_python_global_names_v1 import validate_file
from build_station_holdout_pilot_bundle_v1 import BOOTSTRAP as ORIGINAL_BOOTSTRAP

BUNDLE_REL='dist/CEVRE_PRO_hybrid_inner_development_v1.pyz'
CODE=('hybrid_quantile_pool_development_v1.py','hybrid_inner_development_io_v1.py',
    'run_hybrid_inner_development_v1.py','build_hybrid_inner_development_bundle_v1.py',
    'validate_hybrid_inner_prediction_report_v1.py')
def bootstrap():
    s=ORIGINAL_BOOTSTRAP.replace('from train_station_holdout_pilot_v1 import run','from run_hybrid_inner_development_v1 import run')
    s=s.replace('CEVRE_PRO_pilot_v1_','CEVRE_PRO_hybrid_inner_development_v1_').replace('pilot_bundle_v1','hybrid_inner_development_bundle_v1')
    start=s.index("fields=('status'");end=s.index('print(json.dumps',start)
    return s[:start]+"fields=('status','selected_inner_target_views','pipeline_count','fitted_group_count_per_pipeline','hybrid_weights_fitted','empirical_interval_adjustment_fitted','optimizer_steps','outer_hybrid_quality_evaluated','validation_used','final_test_used','report','results_archive')\n"+s[end:]

def run(root):
    root=Path(root).resolve();identity,completion,v=validate(root,root/REPORT_REL/'report.json')
    if v!=read_json(root/REPORT_REL/'validation.json'):raise ValueError('Verified inner generation evidence changed')
    generation=read_json(root/GENERATION_PROTOCOL_REL);files=set(generation['payload_dependency_sha256'])|{GENERATION_PROTOCOL_REL,
        *(f'{REPORT_REL}/{n}' for n in ('report.json','identity.json','completion.json','validation.json')),
        *(f'src/modeling/{n}' for n in CODE)}
    for name in files:
        if name.endswith('.py'):validate_file(root/name)
    p={'protocol_id':'hybrid_inner_development_v1','status':'frozen_before_inner_targets',
        'purpose':'Audit all persisted OOF artifacts, then fit two limited marginal quantile pools and empirical interval adjustments using selected inner TRAIN targets only.',
        'generation':{'report':f'{REPORT_REL}/report.json','report_sha256':v['report_sha256'],'identity_sha256':v['identity_sha256'],
            'completion_sha256':v['completion_manifest_sha256'],'run_name':v['run_name']},
        'training_run_name':read_json(root/'data/interim/modeling/reports/hybrid_inner_components_training_v1/validation.json')['training_run_name'],
        'training_report_sha256':generation['training_report_sha256'],
        'payload_dependency_sha256':{n:sha256(root/n) for n in sorted(files)},'component_order':list(COMPONENTS),'candidate_grid':candidates(),
        'pipelines':{'point_pool':{'minimum_diffusion_weight':0.,'candidate_count':35},'generative_pool':{'minimum_diffusion_weight':.25,'candidate_count':23}},
        'gating_features':['parameter_code','window_family'],
        'fitting_scope':'Separate fixed weights for each outer split x5 channels x3 gap families. Exactly four inner-heldout development stations contribute; outer-heldout station and its630 original mask targets never enter fit.',
        'point_selection':'Minimize hierarchical q50 NMAE; equal station, equal supported family/pattern/duration/channel strata within group, equal example then cells. Objective ties within1e-12 prefer fewer active components then lexical candidate ID. No new gate depth or search extension.',
        'metric_normalizer':'Same outer-FIT4 raw channel IQR for all components in that outer split. Each base prediction is first decoded with its own FIT3 scaler.',
        'missing_interpolation':'Inference-visible support only: drop unavailable interpolation weight and renormalize remaining weights; pure-interpolation candidate falls back to anchor-TCN. Never invent missing raw targets.',
        'quantile_distribution':'Q(u)=sum(w_k Q_k(u)), with empirical linear100-draw Q for v models and constant Q for deterministic/interpolation points. This is a marginal comonotonic quantile pool, NOT a probability mixture; q50 uses same weights. No joint temporal trajectory or joint-coverage claim.',
        'interval_adjustment':'On the SAME inner fitting data, weighted quantile(1-alpha) of max(q_lo-y,y-q_hi)/outerFIT4IQR, alpha=.5/.1 separately. Signed deltas may shrink or expand. Clamp50 bounds around unchanged q50;90 bounds must enclose50. Five-quantile forecast only; no claim that adjusted joint draws exist.',
        'calibration_limit':'Empirical development adjustment after weight fitting on same data. It is NOT independent calibration, conformal finite-sample coverage, new-station population validation, or final model selection. No CIs.',
        'target_gate':'Verify85 group manifest hashes, every case marker/CSV concatenation, all5024 NPY headers/byte hashes and all-cell physical quantile reconstruction;40 checkpoint byte hashes. Only then instantiate TRAIN loader and open exactly628 selected target views, cached once. Require old outer630 ID intersection0.',
        'support':'Roanoke17-day full-five-channel mask stratum unavailable; retain62 mask strata/124 masks there,63/126 elsewhere. Original outer630 frame unchanged. Equal supported strata within each station; report denominators and interpolation common support. Bad River heterogeneous coverage explicit; station ID not a gate input.',
        'expected_counts':{'artifact_groups':85,'draw_files':5024,'selected_inner_target_views':628,'case_channel_records':4280,
            'method_case_score_rows':38520,'method_stratum_score_rows':19260,'fitted_groups_per_pipeline':75},
        'technical_stop':'Any source/hash/format/layout/unit/target-gate/nonfinite/support error: stop; no automatic clipping, sample exclusion, grid or scaler changes.',
        'next_step':'Audit returned development parameters/results, freeze outer application. Apply these rules to the five original outer heldout TRAIN folds using existing component predictions, then evaluate original630 masks. Those outer results remain exploratory. California stays sealed.',
        'optimizer_steps':0,'new_reverse_draws':0,'outer_targets_permitted':False,'validation_used':False,'final_test_access_permitted':False,'final_model_selected':False}
    atomic_json(root/PROTOCOL_REL,p);files.add(PROTOCOL_REL)
    manifest={'contract_id':'hybrid_inner_development_bundle_v1','protocol_sha256':sha256(root/PROTOCOL_REL),'file_sha256':{n:sha256(root/n) for n in sorted(files)}}
    content={n:(root/n).read_bytes() for n in sorted(files)};content['payload_manifest.json']=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode();content['__main__.py']=bootstrap().encode()
    package=root/BUNDLE_REL
    with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for n,raw in content.items():
            entry=zipfile.ZipInfo(n,date_time=(2026,12,12,0,0,0));entry.compress_type=zipfile.ZIP_DEFLATED;entry.external_attr=0o100644<<16;z.writestr(entry,raw)
    result={'status':'ready_hybrid_inner_development_v1_cpu_execution_pending','package':BUNDLE_REL,'package_sha256':sha256(package),
        'package_bytes':package.stat().st_size,'payload_file_count':len(files),'protocol':PROTOCOL_REL,'protocol_sha256':sha256(root/PROTOCOL_REL),
        'candidate_count':35,'generative_candidate_count':23,'selected_inner_masks':628,'pipeline_count':2,
        'optimizer_steps_executed_locally':0,'real_target_views_opened_locally':0,'outer_hybrid_quality_evaluated':False,'validation_used':False,'final_test_used':False}
    atomic_json(root/'dist/hybrid_inner_development_v1_release.json',result);print(json.dumps(result,indent=2));return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);run(p.parse_args().root)
