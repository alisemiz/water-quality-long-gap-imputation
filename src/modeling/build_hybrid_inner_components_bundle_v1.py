"""Freeze fresh nested component training after completed CPU FIT3 preparation."""
import argparse,copy,json,zipfile
from pathlib import Path
from station_holdout_development_v1 import read_json,sha256,atomic_json
from hybrid_inner_components_contract_v1 import PROTOCOL_REL,PREP_REL,MODELS
from prepare_hybrid_nested_development_v1 import metadata_plan
from validate_python_global_names_v1 import validate_file
from build_station_holdout_pilot_bundle_v1 import BOOTSTRAP as ORIGINAL_BOOTSTRAP

BUNDLE_REL='dist/CEVRE_PRO_hybrid_inner_components_v1.pyz'
CODE=('hybrid_inner_components_contract_v1.py','train_hybrid_inner_components_v1.py',
    'build_hybrid_inner_components_bundle_v1.py','audit_hybrid_nested_preparation_v1.py')

def bootstrap():
    text=ORIGINAL_BOOTSTRAP.replace('from train_station_holdout_pilot_v1 import run','from train_hybrid_inner_components_v1 import run')
    text=text.replace('CEVRE_PRO_pilot_v1_','CEVRE_PRO_hybrid_inner_components_v1_')
    text=text.replace('pilot_bundle_v1','hybrid_inner_components_bundle_v1').replace('pilot package','hybrid component package')
    text=text.replace("'optimizer_steps_per_model_per_fold'","'optimizer_steps_per_model_per_pool','unique_fit3_pool_count','nested_assignment_count'")
    text=text.replace("'heldout_targets_accessed'","'excluded_station_targets_accessed','heldout_inference_performed','hybrid_weights_fitted'")
    return text

def run(root):
    root=Path(root).resolve()
    from audit_hybrid_nested_preparation_v1 import validate
    _,audit=validate(root,root/PREP_REL/'results.zip')
    if audit!=read_json(root/PREP_REL/'archive_validation.json'):raise ValueError('Prepared FIT3 evidence changed')
    pools,assignments,selections,excluded=metadata_plan(root,root)
    prior=read_json(root/'configs/modeling/interpolation_anchor_pilot_protocol_v1.json')
    diagnostic=read_json(root/'configs/modeling/residual_anchor_train_diagnostic_protocol_v1.json')
    prep=read_json(root/'configs/modeling/hybrid_nested_preparation_protocol_v1.json')
    files=set(diagnostic['payload_dependency_sha256'])|set(prep['payload_dependency_sha256'])
    files.update(('configs/modeling/residual_anchor_train_diagnostic_protocol_v1.json',
        'configs/modeling/hybrid_nested_preparation_protocol_v1.json',f'{PREP_REL}/report.json',
        f'{PREP_REL}/identity.json',f'{PREP_REL}/protocol.json',f'{PREP_REL}/nested_manifest.json',f'{PREP_REL}/archive_validation.json',
        'data/interim/modeling/reports/residual_anchor_train_diagnostic_v1/interpretation.json',
        *(f'src/modeling/{name}' for name in CODE)))
    # Include prepared sources exactly as archived, not freshly recomputed alternatives.
    prepared_report=read_json(root/PREP_REL/'report.json')
    files.update(f'{PREP_REL}/{a["path"]}' for a in prepared_report['output_artifacts'])
    entries=[]
    for number,(pid,view) in enumerate(sorted(pools.items())):
        marker=read_json(root/PREP_REL/f'pools/{pid}/pool_completion.json')
        entries.append({'pool_id':pid,'fit_view_identity':view.identity(),'fit_view_identity_sha256':view.identity_sha256,
            'scaler_report':f'{PREP_REL}/pools/{pid}/scaler.json','scaler_sha256':marker['scaler_sha256'],
            'schedule':f'{PREP_REL}/pools/{pid}/schedule.json','schedule_sha256':marker['schedule_sha256'],
            'schedule_seed':20261210+number,'initialization_seed':20270110+number,'noise_seed':20270120+number})
    for name,expected in {**prior['frozen_dependency_sha256'],**diagnostic['payload_dependency_sha256']}.items():
        if sha256(root/name)!=expected:raise ValueError('Original diagnostic dependency changed: '+name)
    for name in files:
        if name.endswith('.py'):validate_file(root/name)
    training=copy.deepcopy(prior['training']);training.pop('optimizer_steps_per_model_per_fold')
    training.update({'optimizer_steps_per_model_per_pool':2000,'planned_total_retained_optimizer_steps':80000,
        'resume':'Same FIT3/model/protocol/schedule/scaler/environment and committed SHA only; restore optimizer and CPU/CUDA/noise RNG.',
        'checkpoint_selection':'Terminal step 2000 only; no heldout inference, tuning, early stopping or automatic budget extension.'})
    protocol={'protocol_id':'hybrid_inner_components_v1','status':'frozen_for_fit3_training_only',
        'purpose':'Train station-disjoint fresh components needed to develop a multi-model/interpolation hybrid; no gate or calibration fit yet.',
        'candidate_models':list(MODELS),'component_rationale':'Keep anchored/absolute TCN and v-diffusion candidates for inner-OOF comparison: no component is universally best in prior exploratory results. No epsilon candidate, new scaler search, warm start or outlier clipping.',
        'source_identity':prep['source_identity'],'frozen_dependency_sha256':prior['frozen_dependency_sha256'],
        'payload_dependency_sha256':{name:sha256(root/name) for name in sorted(files)},
        'preparation_report_sha256':audit['report_sha256'],'preparation_protocol_sha256':audit['protocol_sha256'],
        'pools':entries,'nested_assignments':assignments,'unique_fit3_pool_count':10,'nested_assignment_count':20,
        'pool_sharing_rule':prep['shared_pool_rule'],'scaler_candidate':'robust_iqr_global_pooled',
        'scaler_fit_scope':'Exactly three FIT stations per pool; unique eligible CSV cells only, both excluded stations absent.',
        'backbone':prior['backbone'],'diffusion':{**prior['diffusion'],'native_targets':['absolute_v: a*epsilon-b*y0','anchor_v: a*epsilon-b*(y0-anchor)']},
        'training':training,'fresh_pairing':'Same per-pool architecture, initialization seed, exact initial state within TCN/v pairs, example schedule and diffusion noise seed; fresh weights only.',
        'model_public_coordinates':'absolute_scaled for all four branches; anchor added once inside anchored public entry points.',
        'synthetic_runtime_checks':'Before real optimizer steps: all four factory backward paths, paired initial states, frozen anchor/physical/sampler contracts and checkpoint/RNG exact next-step codec.',
        'inner_evaluation_mask_count':628,'inner_selection_support_exception':prep['support_exception'],
        'original_outer_evaluation_mask_count':630,'exploratory_development_only':True,
        'later_hybrid_development':'Only inner OOF predictions/targets for each outer FIT set may fit gates/mixtures/calibration. Separate versioned inference and selection protocol required. Distribution rule must be explicit; do not average quantiles and call that a mixture.',
        'heldout_inference_permitted':False,'heldout_targets_permitted':False,'warm_start_permitted':False,
        'hybrid_weights_fitted':False,'calibration_fitted':False,'final_model_selected':False,'validation_used':False,'final_test_access_permitted':False,
        'technical_stop':'Source/hash/provenance/runtime error, nonfinite loss/gradient/state, OOM or fixed memory-cap excess: stop; no automatic batch/budget/scaler/task change.'}
    atomic_json(root/PROTOCOL_REL,protocol);files.add(PROTOCOL_REL)
    manifest={'contract_id':'hybrid_inner_components_bundle_v1','protocol_sha256':sha256(root/PROTOCOL_REL),
        'file_sha256':{name:sha256(root/name) for name in sorted(files)}}
    content={name:(root/name).read_bytes() for name in sorted(files)}
    content['payload_manifest.json']=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode();content['__main__.py']=bootstrap().encode()
    package=root/BUNDLE_REL;package.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name,raw in content.items():
            entry=zipfile.ZipInfo(name,date_time=(2026,12,10,0,0,0));entry.compress_type=zipfile.ZIP_DEFLATED;entry.external_attr=0o100644<<16;z.writestr(entry,raw)
    release={'status':'ready_hybrid_inner_components_v1_gpu_training_pending','package':BUNDLE_REL,
        'package_sha256':sha256(package),'package_bytes':package.stat().st_size,'payload_file_count':len(files),
        'protocol':PROTOCOL_REL,'protocol_sha256':sha256(root/PROTOCOL_REL),'unique_fit3_pool_count':10,
        'nested_assignment_count':20,'planned_model_count':40,'planned_retained_optimizer_steps':80000,
        'optimizer_steps_executed_locally':0,'heldout_inference_performed':False,'hybrid_weights_fitted':False,'validation_used':False,'final_test_used':False}
    atomic_json(root/'dist/hybrid_inner_components_v1_release.json',release);print(json.dumps(release,indent=2));return release

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);run(parser.parse_args().root)
