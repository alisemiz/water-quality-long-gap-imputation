"""Predeclare point-preserving uncertainty comparison; all legacy bytes immutable."""
import argparse,json,zipfile
from pathlib import Path
from station_holdout_development_v1 import read_json,sha256,atomic_json
from audit_hybrid_outer_archive_v1 import validate,REPORT_REL as OUTER_REL
from run_centered_uncertainty_screen_v2 import PROTOCOL_REL,INNER_REL
from hybrid_outer_application_v1 import PROTOCOL_REL as OUTER_PROTOCOL
from run_hybrid_inner_development_v1 import PROTOCOL_REL as INNER_PROTOCOL
from validate_python_global_names_v1 import validate_file
from build_station_holdout_pilot_bundle_v1 import BOOTSTRAP as ORIGINAL_BOOTSTRAP

BUNDLE_REL='dist/CEVRE_PRO_centered_uncertainty_screen_v2.pyz'
CODE=('centered_uncertainty_math_v2.py','run_centered_uncertainty_screen_v2.py','build_centered_uncertainty_bundle_v2.py','audit_hybrid_outer_archive_v1.py')
def bootstrap():
    s=ORIGINAL_BOOTSTRAP.replace('from train_station_holdout_pilot_v1 import run','from run_centered_uncertainty_screen_v2 import run')
    s=s.replace('CEVRE_PRO_pilot_v1_','CEVRE_PRO_centered_uncertainty_v2_').replace('pilot_bundle_v1','centered_uncertainty_bundle_v2')
    start=s.index("fields=('status'");end=s.index('print(json.dumps',start)
    return s[:start]+"fields=('status','new_forecast_groups','inner_target_views','outer_target_views','base_weights_refitted','point_forecast_changed','optimizer_steps','new_reverse_draws','validation_used','final_test_used','report','results_archive')\n"+s[end:]

def run(root):
    root=Path(root).resolve();assets,rows,v=validate(root,root/OUTER_REL/'results.zip')
    if v!=read_json(root/OUTER_REL/'archive_validation.json'):raise ValueError('Outer result evidence changed')
    old=read_json(root/OUTER_PROTOCOL);inner=read_json(root/INNER_PROTOCOL)
    files=set(old['payload_dependency_sha256'])|{OUTER_PROTOCOL,
        *(f'{OUTER_REL}/{n}' for n in (*assets,'archive_validation.json','interpretation.json')),
        *(f'src/modeling/{n}' for n in CODE)}
    for name in files:
        if name.endswith('.py'):validate_file(root/name)
    inner_report=read_json(root/INNER_REL/'report.json');outer_report=json.loads(assets['report.json'])
    p={'protocol_id':'centered_uncertainty_screen_v2','status':'frozen_before_new_interval_fit',
        'purpose':'Keep original point_pool q50 exactly, reuse generative_pool marginal quantile shape, compare pooled versus largest-inner-station90 adjustment.',
        'payload_dependency_sha256':{n:sha256(root/n) for n in sorted(files)},
        'base_weight_parameters_sha256':v['pipeline_parameters_sha256'],'outer_report_sha256':v['report_sha256'],
        'outer_run_name':outer_report['report'].split('/')[-2],'outer_completion_sha256':sha256(root/OUTER_REL/'prediction_completion.json'),
        'outer_source_gate_sha256':sha256(root/OUTER_REL/'source_gate.json'),
        'inner_development_run_name':inner_report['report'].split('/')[-2],'inner_report_sha256':sha256(root/INNER_REL/'report.json'),
        'inner_audit_sha256':sha256(root/INNER_REL/'artifact_audit_completion.json'),'source_audit_protocol_sha256':sha256(root/INNER_PROTOCOL),
        'point_rule':'Exactly the frozen point_pool_raw q50; no point/generator-weight learning, no forced diffusion contribution to point.',
        'marginal_shape':'Q_center(u)=Q_generative_pool_raw(u)-Q_generative_pool_raw(.5)+point_pool_raw(.5); force q50 bitwise equal to original point.',
        'methods':{'centered_raw':'No new interval adjustment.',
            'centered_pooled_adjusted':'On same selected inner628 targets only, refit pooled signed nonconformity median/90 quantile per outer/channel/family.',
            'centered_station_guard_adjusted':'Same pooled50 delta;90 delta=max(pooled90, four individually hierarchical-weighted inner-station90 deltas). No station identity feature at inference.'},
        'calibration_limit':'Empirical heuristic, not conformal or population coverage guarantee. No untouched outer benchmark claim; design responds to previous exploratory outer results.',
        'fitting_scope':'75 outer/channel/family groups; exactly the four inner heldout stations, excluding that outer heldout. Use same supported-stratum station/example/cell weights and outerFIT4 IQR. Roanoke support exception unchanged; no clipping/mask exclusion.',
        'receipt_reuse':'Copy byte-identical audited receipts from completed inner run to NEW output only after SHA checks. Input audit contract stays original47f69...; frozen audit code rechecks every actual CSV/NPY byte hash and checkpoint. Cached physical quantile proof is reusable only for identical bytes. Missing receipt is recomputed; corrupted receipt stops.',
        'target_gate':'Audit all85 inner groups/5024 NPY and20 completed outer forecast groups plus original25 source prediction/20 checkpoint hashes before628 inner targets. Fit ONLY interval deltas. Freeze interval parameters before15 new target-free outer forecast groups. Only then read630 outer targets. Never edit old runs.',
        'expected_counts':{'inner_masks':628,'outer_masks':630,'interval_groups':75,'new_forecast_groups':15,'new_forecast_rows':1531080,
            'reused_case_scores':9720,'new_case_scores':3240,'combined_case_scores':12960,'combined_stratum_scores':6480},
        'core_outer_fold_ids':old['core_outer_fold_ids'],
        'evaluation':'Same q50 MAE/IQR/bias/WIS/coverage/width hierarchy, four core stations equal, Bad River separate, common interpolation support. Point scores must match point_pool_raw in every example/channel. Station-guard90 must contain pooled90, costs/widths reported; no automatic winner.',
        'technical_stop':'Any source/hash/grid/mask/point-invariance/nonfinite/support mismatch: stop, no clipping, retuning or task changes.',
        'base_weight_refitting_permitted':False,'optimizer_steps':0,'new_reverse_draws':0,'validation_used':False,'final_test_access_permitted':False,'final_model_selected':False}
    atomic_json(root/PROTOCOL_REL,p);files.add(PROTOCOL_REL)
    manifest={'contract_id':'centered_uncertainty_bundle_v2','protocol_sha256':sha256(root/PROTOCOL_REL),'file_sha256':{n:sha256(root/n) for n in sorted(files)}}
    content={n:(root/n).read_bytes() for n in sorted(files)};content['payload_manifest.json']=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode();content['__main__.py']=bootstrap().encode()
    package=root/BUNDLE_REL
    with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for n,raw in content.items():
            entry=zipfile.ZipInfo(n,date_time=(2026,12,13,0,0,0));entry.compress_type=zipfile.ZIP_DEFLATED;entry.external_attr=0o100644<<16;z.writestr(entry,raw)
    result={'status':'ready_centered_uncertainty_screen_v2_cpu_execution_pending','package':BUNDLE_REL,'package_sha256':sha256(package),
        'package_bytes':package.stat().st_size,'payload_file_count':len(files),'protocol':PROTOCOL_REL,'protocol_sha256':sha256(root/PROTOCOL_REL),
        'base_weight_parameters_sha256':v['pipeline_parameters_sha256'],'point_forecast_changed':False,
        'optimizer_steps_executed_locally':0,'new_reverse_draws':0,'real_targets_opened_locally':0,'validation_used':False,'final_test_used':False}
    atomic_json(root/'dist/centered_uncertainty_screen_v2_release.json',result);print(json.dumps(result,indent=2));return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);run(p.parse_args().root)
