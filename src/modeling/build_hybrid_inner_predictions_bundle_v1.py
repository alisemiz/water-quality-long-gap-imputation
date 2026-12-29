"""Package immutable inner OOF predictions after verified completed training."""
import argparse,json,zipfile
from pathlib import Path
from station_holdout_development_v1 import read_json,sha256,atomic_json
from train_hybrid_inner_components_v1 import preflight as training_preflight
from hybrid_inner_prediction_artifacts_v1 import PROTOCOL_REL,TRAIN_REPORT_REL,contexts,target_layout
from hybrid_inner_components_contract_v1 import PROTOCOL_REL as TRAINING_PROTOCOL_REL
from validate_hybrid_inner_training_report_v1 import validate
from validate_python_global_names_v1 import validate_file
from build_station_holdout_pilot_bundle_v1 import BOOTSTRAP as ORIGINAL_BOOTSTRAP

BUNDLE_REL='dist/CEVRE_PRO_hybrid_inner_predictions_v1.pyz'
CODE=('hybrid_inner_prediction_artifacts_v1.py','generate_hybrid_inner_predictions_v1.py',
    'hybrid_inner_prediction_runtime_v1.py','build_hybrid_inner_predictions_bundle_v1.py',
    'validate_hybrid_inner_training_report_v1.py')

def bootstrap():
    text=ORIGINAL_BOOTSTRAP.replace('from train_station_holdout_pilot_v1 import run','from generate_hybrid_inner_predictions_v1 import run')
    text=text.replace('CEVRE_PRO_pilot_v1_','CEVRE_PRO_hybrid_inner_predictions_v1_').replace('pilot_bundle_v1','hybrid_inner_predictions_bundle_v1')
    start=text.index("fields=('status'");end=text.index('print(json.dumps',start)
    return text[:start]+"fields=('status','terminal_checkpoint_bytes_verified','unique_inner_mask_count','inner_assignment_count','learned_prediction_case_count','interpolation_case_count','resumed_case_count','retained_diffusion_draw_count','optimizer_steps','heldout_targets_accessed','validation_used','final_test_used','report')\n"+text[end:]

def run(root):
    root=Path(root).resolve();identity,validation=validate(root,root/TRAIN_REPORT_REL/'report.json')
    if validation!=read_json(root/TRAIN_REPORT_REL/'validation.json'):raise ValueError('Verified training evidence differs')
    training,pools=training_preflight(root,root);views=contexts(next(iter(pools.values())).base,pools,training,root)
    counts={'inner_assignment_count':20,'unique_inner_mask_count':628,
        'learned_case_count':sum(len(v.metas)*4 for v in views),
        'learned_prediction_row_count':sum(sum(len(target_layout(m)) for m in v.metas)*4 for v in views)}
    if counts['learned_case_count']!=10048 or counts['learned_prediction_row_count']!=7904640:raise ValueError('Inner OOF task support/count differs')
    files=set(training['payload_dependency_sha256'])|{TRAINING_PROTOCOL_REL,
        *(f'{TRAIN_REPORT_REL}/{name}' for name in ('report.json','identity.json','validation.json','eligibility_audit.json')),
        *(f'src/modeling/{name}' for name in CODE)}
    for name in files:
        if name.endswith('.py'):validate_file(root/name)
    protocol={'protocol_id':'hybrid_inner_predictions_v1','status':'frozen_for_target_free_inner_generation',
        'purpose':'Generate station-disjoint inner OOF component predictions and visible interpolation, retain empirical diffusion draws for a later explicit hybrid distribution.',
        'training_protocol_sha256':sha256(root/TRAINING_PROTOCOL_REL),'training_report_sha256':validation['report_sha256'],
        'training_identity_sha256':validation['reconstructed_identity_sha256'],'training_run_name':validation['training_run_name'],
        'payload_dependency_sha256':{name:sha256(root/name) for name in sorted(files)},'expected_counts':counts,
        'candidate_models':['anchor_v','anchor_tcn','absolute_v','absolute_tcn'],'terminal_checkpoint_byte_checks_required':40,
        'sampling':{'diffusion_steps':50,'draws_per_example':100,'sample_chunk_size':8,'batch_size':1,
            'seed_rule':'First 8 SHA256 bytes of hybrid_inner_draws_v1|20261210|pool_id|example_id, big-endian modulo2**63; same seed for anchor-v and absolute-v.',
            'quantiles':[.05,.25,.5,.75,.95],'quantile_method':'linear(n-1)*p after float64 physical inverse of float32 public outputs'},
        'retained_draws':{'format':'NPY C-contiguous little-endian float32 [100, canonical_target_cell_count], no pickle',
            'coordinates':'absolute_model_scaled: anchored public sample already includes anchor; inverse raw=center+scale*x once.',
            'case_file_count':5024,'diffusion_draw_count':502400,'float32_value_count':395232000,
            'bytes_excluding_headers':1580928000,'quantile_csv_reconstructs_exactly_from_saved_draws':True,
            'rationale':'Allow a later empirical mixture distribution without regenerating diffusion samples; deterministic/interpolation points do not inherit calibrated intervals.'},
        'interpolation':'Retrospective two visible same-channel boundaries only; unavailable if either missing. Shared raw baseline once per628 mask, no median fallback.',
        'expected_group_manifest_count':85,'shared_interpolation_group_count':5,'learned_group_count':80,
        'new_inner_support_exception':'628 unique masks; Roanoke17-day full-five-channel stratum unavailable after excluding old IDs. Original outer630 frame unchanged.',
        'checkpoint_gate':'Before any real predictions: verify Drive identity/report, all40 latest markers/terminal .pt bytes, bindings, model state digests, paired fresh seed fingerprints, source exposure and visible-boundary counters.',
        'target_gate':'Full dataset example and synthetic target APIs remain sealed throughout; no target scoring/unlocking in this executable. All85 group manifests/5024 draw files must finish and be hashed before a later separate scorer can open selected TRAIN targets.',
        'resume':'Same protocol/environment/checkpoint/scaler/metadata/seed only. Verify committed CSV/draw/marker bytes; recompute only uncommitted work. Completed runs immutable.',
        'hybrid_next_step':'Before opening inner targets, version the candidate selection/gating/mixture/calibration protocol. Use only inner OOF outputs within each outer FIT set; outer630 results remain exploratory development, not untouched test.',
        'technical_stop_peak_allocated_bytes':2147483648,'technical_stop':'Nonfinite prediction, wrong mask/layout/unit, source/checkpoint/payload/hash error or OOM: stop; no automatic draw/batch/scaler/task change.',
        'optimizer_steps':0,'target_access_permitted':False,'hybrid_weights_fitted':False,'calibration_fitted':False,
        'candidate_quality_evaluated':False,'validation_used':False,'final_test_access_permitted':False}
    atomic_json(root/PROTOCOL_REL,protocol);files.add(PROTOCOL_REL)
    manifest={'contract_id':'hybrid_inner_predictions_bundle_v1','protocol_sha256':sha256(root/PROTOCOL_REL),
        'file_sha256':{name:sha256(root/name) for name in sorted(files)}}
    content={name:(root/name).read_bytes() for name in sorted(files)}
    content['payload_manifest.json']=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode();content['__main__.py']=bootstrap().encode()
    package=root/BUNDLE_REL
    with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name,raw in content.items():
            entry=zipfile.ZipInfo(name,date_time=(2026,12,10,0,0,0));entry.compress_type=zipfile.ZIP_DEFLATED;entry.external_attr=0o100644<<16;z.writestr(entry,raw)
    result={'status':'ready_hybrid_inner_target_free_predictions_v1_gpu_execution_pending','package':BUNDLE_REL,
        'package_sha256':sha256(package),'package_bytes':package.stat().st_size,'payload_file_count':len(files),
        'protocol':PROTOCOL_REL,'protocol_sha256':sha256(root/PROTOCOL_REL),'terminal_checkpoints_to_verify':40,
        'unique_inner_masks':628,'learned_prediction_cases':10048,'learned_prediction_rows':7904640,
        'retained_diffusion_draws':502400,'retained_float32_bytes_excluding_headers':1580928000,
        'optimizer_steps':0,'target_views_opened_locally':0,'validation_used':False,'final_test_used':False}
    atomic_json(root/'dist/hybrid_inner_predictions_v1_release.json',result);print(json.dumps(result,indent=2));return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);run(p.parse_args().root)
