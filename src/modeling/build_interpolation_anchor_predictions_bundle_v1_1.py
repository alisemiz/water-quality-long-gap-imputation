"""Freeze target-free generation for the completed residual pilot."""
import argparse
import ast
import json
import zipfile
from pathlib import Path
from station_holdout_development_v1 import atomic_json,read_json,sha256
from interpolation_anchor_pilot_contract_v1 import PROTOCOL_REL as PILOT_REL,MODELS
from interpolation_anchor_reference_v1 import ANCHOR_POLICY_SHA256
from interpolation_anchor_prediction_artifacts_v1_1 import PROTOCOL_REL,target_layout
from validate_interpolation_anchor_training_report_v1 import REPORT_REL,validate
from build_station_holdout_predictions_bundle_v1 import BOOTSTRAP as ORIGINAL_BOOTSTRAP

BUNDLE_REL='dist/CEVRE_PRO_interpolation_anchor_predictions_v1_1.pyz'
CODE=('validate_interpolation_anchor_training_report_v1.py',
      'interpolation_anchor_prediction_artifacts_v1_1.py','generate_interpolation_anchor_predictions_v1_1.py',
      'build_interpolation_anchor_predictions_bundle_v1_1.py',
      'station_holdout_prediction_artifacts_v1.py','build_station_holdout_predictions_bundle_v1.py',
      'validate_station_holdout_training_report_v1.py','validate_python_global_names_v1.py')

def run(root):
    root=Path(root).resolve()
    _,validation=validate(root,root/REPORT_REL/'report.json')
    if validation!=read_json(root/REPORT_REL/'validation.json'):raise ValueError('Archived new training validation differs')
    parent_release=read_json(root/'dist/interpolation_anchor_predictions_v1_release.json')
    if parent_release['package_sha256']!='f205978203d982ed5b16833a67ecaa1aacff857e7ac733e88d73e09d0193cacb' or sha256(root/parent_release['package'])!=parent_release['package_sha256']:
        raise ValueError('Original failed prediction package must remain byte-identical')
    if sha256(root/parent_release['generation_protocol'])!=parent_release['generation_protocol_sha256']:
        raise ValueError('Original failed prediction protocol changed')
    parent=read_json(root/parent_release['generation_protocol'])
    for relative,expected in parent['payload_dependency_sha256'].items():
        if sha256(root/relative)!=expected:raise ValueError('Original failed payload changed: '+relative)
    pilot=read_json(root/PILOT_REL)
    files={*pilot['payload_dependency_sha256'],PILOT_REL,
        f'{REPORT_REL}/report.json',f'{REPORT_REL}/identity.json',f'{REPORT_REL}/validation.json',
        *(f'src/modeling/{name}' for name in CODE)}
    from validate_python_global_names_v1 import validate_file
    for name in files:
        if name.endswith('.py'):
            ast.parse((root/name).read_text(encoding='utf-8'),filename=name)
            validate_file(root/name)
    masks=0;rows=0
    for fold in pilot['folds']:
        selected=read_json(root/fold['evaluation_selection'])
        masks+=len(selected['examples'])
        rows+=sum(len(target_layout(meta)) for meta in selected['examples'])
    if (masks,rows)!=(630,510360):raise ValueError('Fixed selection row universe differs')
    protocol={'protocol_id':'interpolation_anchor_predictions_v1_1','status':'ready_frozen_target_free_generation',
        'purpose':'Verify all 10 new residual terminal checkpoint bytes before target-free inference; do not retrain or score.',
        'pilot_protocol_sha256':sha256(root/PILOT_REL),'anchor_policy_sha256':ANCHOR_POLICY_SHA256,
        'candidate_models':list(MODELS),'training_report':f'{REPORT_REL}/report.json',
        'training_report_sha256':validation['report_sha256'],'training_identity_sha256':validation['reconstructed_identity_sha256'],
        'training_run_name':validation['training_run_name'],'terminal_checkpoint_byte_checks_required':10,
        'payload_dependency_sha256':{name:sha256(root/name) for name in sorted(files)},
        'implementation_revision':'v1.1_fix_unresolved_native_reference_only',
        'supersedes_generation_protocol_sha256':parent_release['generation_protocol_sha256'],
        'supersedes_package_sha256':parent_release['package_sha256'],
        'bugfix':'Use existing absolute_scaled draw matrix for raw affine inverse; prior native name was undefined. Failure was in synthetic conversion before real checkpoint/prediction work.',
        'scientific_semantics_changed':False,'training_or_checkpoint_changed':False,
        'static_name_binding_check':'Python symtable, all packaged Python modules; no unresolved global references permitted at build time. Does not substitute for mandatory Colab numeric smoke.',
        'sampling_specification':pilot['evaluation'],'source_role':'train','selected_example_count':masks,
        'learned_model_example_predictions':2*masks,'retained_diffusion_draw_count':100*masks,
        'learned_prediction_rows_expected':2*rows,'old_absolute_or_interpolation_predictions_regenerated':False,
        'optimizer_steps':0,'model_weights_updated':False,'heldout_target_access_permitted':False,
        'validation_used':False,'final_test_access_permitted':False,'checkpoint_selection_changed':False,
        'scaler_decision_changed':False,'clipping':False,'raw_draws_saved':False,
        'public_model_output_coordinates':'absolute_scaled_anchor_already_added',
        'physical_decode':'raw=center+scale*public_output; do not add anchor again; center once, only selected target cells',
        'inverse_quantile_order':'Float64 raw affine inverse before linear quantiles; each example/channel checked against fold scaler API. Sampling remains float32.',
        'synthetic_runtime_gate':'Mandatory nonzero-anchor oracle for 100-draw physical quantiles and actual zero-weight anchored point model; no optimizer steps or real targets.',
        'visible_boundary_audit':'Save per-case raw visible boundary descriptions, model float32 anchor usage counters and policy/output-coordinate flags; no blackout values.',
        'resume':'One atomic CSV/marker per model/example, with generation identity, semantic model, anchor policy, source/selection/scaler/checkpoint, example metadata and seed. Verify existing CSV keys, finite values, quantiles and hash.',
        'target_gate':'Seal TRAIN __getitem__, loss_targets_at and DevelopmentView receipt scoring API throughout the entire generation loop. Never score in this command.',
        'model_state_check':'Check state digest after inference and all original terminal checkpoint file hashes after all generation.',
        'evaluation_reuse_disclosure':pilot['evaluation_reuse_disclosure'],
        'next_phase':'After all 10 new fold/model manifests and global completion pass, separate scoring under unchanged frozen metrics. Compare with frozen absolute/interpolation references; no partial-result tuning or calibration.'}
    atomic_json(root/PROTOCOL_REL,protocol);files.add(PROTOCOL_REL)
    manifest={'contract_id':'interpolation_anchor_predictions_bundle_v1_1',
        'generation_protocol_sha256':sha256(root/PROTOCOL_REL),'file_sha256':{name:sha256(root/name) for name in sorted(files)}}
    contents={name:(root/name).read_bytes() for name in sorted(files)}
    contents['payload_manifest.json']=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    bootstrap=ORIGINAL_BOOTSTRAP.replace('from generate_station_holdout_predictions_v1 import run',
        'from generate_interpolation_anchor_predictions_v1_1 import run')
    bootstrap=bootstrap.replace('CEVRE_PRO_predictions_v1_','CEVRE_PRO_anchor_predictions_v1_1_')
    contents['__main__.py']=bootstrap.encode('utf-8')
    package=root/BUNDLE_REL;package.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name,data in contents.items():
            entry=zipfile.ZipInfo(name,date_time=(2026,12,10,0,0,0));entry.compress_type=zipfile.ZIP_DEFLATED
            entry.external_attr=0o100644<<16;archive.writestr(entry,data)
    result={'status':'ready_interpolation_anchor_target_free_prediction_bundle_v1_1_gpu_generation_pending',
        'package':BUNDLE_REL,'package_sha256':sha256(package),'package_bytes':package.stat().st_size,
        'payload_file_count':len(files),'generation_protocol':PROTOCOL_REL,
        'generation_protocol_sha256':sha256(root/PROTOCOL_REL),'training_report_sha256':validation['report_sha256'],
        'selected_example_count':masks,'learned_prediction_case_count_expected':2*masks,
        'learned_prediction_rows_expected':2*rows,'retained_diffusion_draw_count':100*masks,
        'terminal_checkpoint_bytes_verified_locally':False,'optimizer_steps':0,'heldout_targets_accessed':False,
        'validation_used':False,'final_test_used':False}
    atomic_json(root/'dist/interpolation_anchor_predictions_v1_1_release.json',result)
    print(json.dumps(result,indent=2))
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    run(parser.parse_args().root)
