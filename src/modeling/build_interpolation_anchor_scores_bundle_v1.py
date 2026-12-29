"""Freeze the separate CPU scoring gate for completed residual predictions."""
import argparse,json,zipfile
from pathlib import Path
from station_holdout_development_v1 import atomic_json,read_json,sha256
from interpolation_anchor_prediction_artifacts_v1_1 import PROTOCOL_REL as GENERATION_REL
from interpolation_anchor_pilot_contract_v1 import PROTOCOL_REL as PILOT_REL,MODELS
from score_interpolation_anchor_pilot_v1 import PROTOCOL_REL
from interpolation_anchor_score_references_v1 import REFERENCE_REL,REFERENCE_FILES,load_reference_scores
from validate_interpolation_anchor_prediction_report_v1_1 import REPORT_REL,validate
from validate_python_global_names_v1 import validate_file
from build_station_holdout_scores_bundle_v1 import BOOTSTRAP

BUNDLE_REL='dist/CEVRE_PRO_interpolation_anchor_scores_v1.pyz'
CODE=('validate_interpolation_anchor_prediction_report_v1_1.py','interpolation_anchor_scoring_metrics_v1.py',
    'interpolation_anchor_score_references_v1.py','score_interpolation_anchor_pilot_v1.py',
    'build_interpolation_anchor_scores_bundle_v1.py','station_holdout_scoring_metrics_v1.py',
    'audit_station_holdout_score_archive_v1.py','build_station_holdout_scores_bundle_v1.py',
    'score_station_holdout_pilot_v1.py','validate_station_holdout_prediction_report_v1.py')

def run(root):
    root=Path(root).resolve()
    _,_,_,validation=validate(root,root/REPORT_REL/'report.json')
    if validation!=read_json(root/REPORT_REL/'report_validation.json'):raise ValueError('Archived R7 validation differs')
    generation=read_json(root/GENERATION_REL);pilot=read_json(root/PILOT_REL)
    # Independently audited old archive is an immutable score reference.
    from audit_station_holdout_score_archive_v1 import validate as audit
    _,_,_,old_validation=audit(root,root/REFERENCE_REL/'results.zip')
    if old_validation!=read_json(root/REFERENCE_REL/'archive_validation.json'):
        raise ValueError('Old score independent audit differs')
    reference_hashes={f'{REFERENCE_REL}/{name}':sha256(root/REFERENCE_REL/name) for name in REFERENCE_FILES}
    _,reference_proof=load_reference_scores(root,pilot,reference_hashes)
    files={*generation['payload_dependency_sha256'],GENERATION_REL,
        *(f'{REPORT_REL}/{name}' for name in ('report.json','identity.json','completion.json','expected_manifests.json','report_validation.json')),
        *reference_hashes,*(f'src/modeling/{name}' for name in CODE)}
    for name in files:
        if name.endswith('.py'):validate_file(root/name)
    protocol={'protocol_id':'interpolation_anchor_pilot_scoring_v1','status':'ready_frozen_metric_scoring',
        'prediction_report':f'{REPORT_REL}/report.json','prediction_report_sha256':validation['report_sha256'],
        'prediction_identity_sha256':validation['reconstructed_identity_sha256'],
        'completion_manifest_sha256':validation['reconstructed_completion_sha256'],
        'prediction_run_name':validation['prediction_run_name'],'expected_completion':f'{REPORT_REL}/completion.json',
        'expected_manifests':f'{REPORT_REL}/expected_manifests.json',
        'payload_dependency_sha256':{name:sha256(root/name) for name in sorted(files)},
        'metric_specification':pilot['evaluation'],'scoring_device':'cpu_standard_library',
        'new_models':list(MODELS),'reference_scores_reused_without_old_raw_rescoring':True,
        'reference_score_file_sha256':reference_hashes,
        'reference_score_report_sha256':reference_proof['reference_report_sha256'],
        'gate':'Verify real R6/R7 identity/report/global completion, 10 terminal checkpoint SHA/markers, 10 prediction manifest/CSV SHA/key/finite/quantile/semantic/physical-coordinate records, 10 loader receipts, frozen old reference hashes and identical key/FIT-IQR scope before any target view.',
        'target_scope':'Exactly 630 fixed internal TRAIN-station-heldout masks; one raw target view per example cached for both NEW residual methods. Old four-method scores reused from audited CSV, not recomputed from raw predictions.',
        'target_access_before_gate_permitted':False,'heldout_target_access_after_gate_permitted':True,
        'optimizer_steps':0,'new_reverse_draws':0,'validation_used':False,'final_test_access_permitted':False,
        'interval_method':'Frozen WIS, inclusive central coverage/width for diffusion; TCN/interpolation intervals null.',
        'aggregation':'Unchanged target-cell -> equal example/channel -> equal 108 supported strata/fold -> equal four core folds. Bad River separate supplemental.',
        'candidate_contrasts':[['anchor_v','v'],['anchor_tcn','deterministic_tcn'],['anchor_v','anchor_tcn'],
            ['anchor_v','interpolation'],['anchor_tcn','interpolation']],
        'paired_contrast_method':'Common example/channel keys; equal strata and core folds, descriptive NMAE differences. No CI or causal attribution.',
        'expected_new_example_channel_rows':2160,'expected_reused_reference_example_channel_rows':4320,
        'expected_combined_example_channel_rows':6480,'expected_combined_stratum_rows':3240,
        'confidence_intervals_computed':False,'automatic_model_selection_performed':False,
        'model_scaler_checkpoint_hybrid_calibration_changes_permitted':False,
        'evaluation_reuse_disclosure':pilot['evaluation_reuse_disclosure'],
        'output_policy':'Publish report + gate/identity/summary + combined example/channel and stratum CSV in one results.zip only after complete scoring and source rehash. Completed outputs immutable and reused without reopening targets.',
        'next_step':'Review complete score ZIP; no tuning from partial scores. Florida is previously used validation, California remains sealed.'}
    atomic_json(root/PROTOCOL_REL,protocol);files.add(PROTOCOL_REL)
    manifest={'contract_id':'interpolation_anchor_scores_bundle_v1','scoring_protocol_sha256':sha256(root/PROTOCOL_REL),
        'file_sha256':{name:sha256(root/name) for name in sorted(files)}}
    contents={name:(root/name).read_bytes() for name in sorted(files)}
    contents['payload_manifest.json']=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    bootstrap=BOOTSTRAP.replace('from score_station_holdout_pilot_v1 import run','from score_interpolation_anchor_pilot_v1 import run')
    bootstrap=bootstrap.replace('CEVRE_PRO_scores_v1_','CEVRE_PRO_anchor_scores_v1_')
    contents['__main__.py']=bootstrap.encode('utf-8')
    package=root/BUNDLE_REL;package.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name,data in contents.items():
            entry=zipfile.ZipInfo(name,date_time=(2026,12,10,0,0,0));entry.compress_type=zipfile.ZIP_DEFLATED
            entry.external_attr=0o100644<<16;archive.writestr(entry,data)
    release={'status':'ready_interpolation_anchor_scoring_v1_actual_drive_gate_and_targets_pending',
        'package':BUNDLE_REL,'package_sha256':sha256(package),'package_bytes':package.stat().st_size,
        'payload_file_count':len(files),'scoring_protocol':PROTOCOL_REL,
        'scoring_protocol_sha256':sha256(root/PROTOCOL_REL),'prediction_report_sha256':validation['report_sha256'],
        'selected_example_count':630,'new_model_count':2,'frozen_reference_method_count':4,
        'actual_prediction_csv_bytes_verified_locally':False,'scores_computed_locally':False,
        'optimizer_steps':0,'new_reverse_draws':0,'heldout_targets_accessed_locally':False,
        'validation_used':False,'final_test_used':False}
    atomic_json(root/'dist/interpolation_anchor_scores_v1_release.json',release)
    print(json.dumps(release,indent=2))
    return release

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    run(parser.parse_args().root)
