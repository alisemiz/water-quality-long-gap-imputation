"""Release one resumable, zero-optimizer FIT diagnostic Colab upload."""
import argparse,json,zipfile,copy,hashlib
from pathlib import Path
from station_holdout_development_v1 import atomic_json,read_json,sha256
from residual_anchor_diagnostic_contract_v1 import PROTOCOL_REL,DRAFT_REL,SELECTION_REL,MODELS,fixed_contexts
from validate_python_global_names_v1 import validate_file
from build_station_holdout_scores_bundle_v1 import BOOTSTRAP

BUNDLE_REL='dist/CEVRE_PRO_residual_anchor_train_diagnostic_v1.pyz'
CODE=('residual_anchor_diagnostic_contract_v1.py','run_residual_anchor_train_diagnostic_v1.py',
    'build_residual_anchor_train_diagnostic_bundle_v1.py','generate_station_holdout_predictions_v1.py',
    'score_station_holdout_pilot_v1.py','station_holdout_scoring_metrics_v1.py',
    'build_station_holdout_scores_bundle_v1.py','validate_station_holdout_prediction_report_v1.py')

def execution_selection(root,pilot,original):
    """Keep V1 draft; version only metadata replacements overlapping old eval IDs."""
    from station_holdout_pilot_contract_v1 import validate_schedule
    contexts,views=fixed_contexts(root,root,pilot,original)
    excluded={e['source_dataset_index'] for f in pilot['folds']
              for e in read_json(root/f['evaluation_selection'])['examples']}
    result=copy.deepcopy(original);changes=[]
    used={e['source_dataset_index'] for e in original['selected_cases']}
    for entry in result['selected_cases']:
        if entry['source_dataset_index'] not in excluded:continue
        fold=next(f for f in pilot['folds'] if f['fold_id']==entry['fold_id'])
        fit=views[entry['fold_id']]
        batches=validate_schedule(fit,read_json(root/fold['fit_schedule']),steps=2000,batch_size=2,seed=fold['schedule_seed'])
        pool={}
        for batch in batches:
            for item in batch['examples']:
                if item['source_dataset_index'] in excluded or item['source_dataset_index'] in used:continue
                meta=fit.metadata_at(item['view_index'])
                if all(meta[k]==entry[k] for k in ('station_id','window_family','pattern_id','masked_steps_per_channel','parameter_codes')):
                    pool[meta['example_id']]=(item,meta)
        if not pool:raise ValueError('No same-station/channel/duration scheduled replacement outside evaluation masks')
        item,meta=min(pool.values(),key=lambda pair:hashlib.sha256(
            f'residual_audit_replacement_v2|20261210|{entry["fold_id"]}|{pair[1]["example_id"]}'.encode()).hexdigest())
        before={'source_dataset_index':entry['source_dataset_index'],'example_id':entry['example_id']}
        for key in list(entry):
            if key in meta:entry[key]=meta[key]
        entry['view_index']=item['view_index'];used.add(meta['source_dataset_index'])
        changes.append({'fold_id':entry['fold_id'],'before':before,
            'after':{'source_dataset_index':meta['source_dataset_index'],'example_id':meta['example_id']}})
    result.update({'protocol_id':'residual_anchor_train_diagnostic_selection_v2','status':'fixed_metadata_execution_selection',
        'original_draft_sha256':sha256(root/DRAFT_REL),'exclude_prior_development_mask_ids':True,
        'replacements':changes,'replacement_count':len(changes),
        'selection_rule':original['selection_rule']+' V2: replace only prior-evaluation source-mask overlaps with a scheduled same FIT station/channel/pattern/duration example, excluding all 630 eval IDs and already selected IDs, by fixed replacement SHA; targets/scores never read.'})
    checked,_=fixed_contexts(root,root,pilot,result)
    if len(changes)!=2 or len({c['meta']['source_dataset_index'] for c in checked})!=29:
        raise ValueError('Expected exactly two documented metadata replacements and 29 unique execution masks')
    path=root/SELECTION_REL
    if path.exists() and read_json(path)!=result:raise ValueError('Existing V2 execution selection differs')
    if not path.exists():atomic_json(path,result)
    return result,checked

def run(root):
    root=Path(root).resolve()
    from validate_interpolation_anchor_training_report_v1 import validate as new_validate
    from validate_station_holdout_training_report_v1 import validate as old_validate
    new_report='data/interim/modeling/reports/interpolation_anchor_pilot_training_v1/report.json'
    old_report='data/interim/modeling/reports/station_holdout_pilot_training_v1/report.json'
    _,nv=new_validate(root,root/new_report);_,ov=old_validate(root,root/old_report)
    pilot_rel='configs/modeling/interpolation_anchor_pilot_protocol_v1.json'
    pilot=read_json(root/pilot_rel);draft=read_json(root/DRAFT_REL)
    if sha256(root/DRAFT_REL)!='e32095d9dda1940dcc59b87d7495e22ae652aa7b24bd631f74b4aeedeaeab7a1':
        raise ValueError('Previously fixed 30-case selection must not be silently changed')
    draft,contexts=execution_selection(root,pilot,draft)
    generation_rel='configs/modeling/interpolation_anchor_predictions_protocol_v1_1.json'
    generation=read_json(root/generation_rel)
    files={*generation['payload_dependency_sha256'],generation_rel,DRAFT_REL,SELECTION_REL,
        *(f'src/modeling/{name}' for name in CODE),
        *('data/interim/modeling/reports/station_holdout_pilot_training_v1/'+n for n in ('report.json','identity.json','validation.json'))}
    # All parent payloads, model files and data contracts remain immutable.
    for relative,expected in {**generation['payload_dependency_sha256'],**pilot['frozen_dependency_sha256']}.items():
        if sha256(root/relative)!=expected:raise ValueError('Frozen parent dependency changed: '+relative)
    for relative in files:
        if relative.endswith('.py'):validate_file(root/relative)
    references={
        'anchor':{'report':new_report,'report_sha256':nv['report_sha256'],'identity_sha256':nv['reconstructed_identity_sha256'],
            'run_name':nv['training_run_name'],'protocol_sha256':nv['protocol_sha256']},
        'absolute':{'report':old_report,'report_sha256':ov['report_sha256'],'identity_sha256':ov['reconstructed_identity_sha256'],
            'run_name':ov['training_run_name'],'protocol_sha256':ov['protocol_sha256']}}
    unique={c['meta']['source_dataset_index'] for c in contexts}
    protocol={'protocol_id':'residual_anchor_train_diagnostic_v1','status':'frozen_for_fit_diagnostic_only',
        'purpose':'Understand residual correction before developing station-disjoint hybrid candidates; not hybrid fitting or final model selection.',
        'selection_draft_sha256':sha256(root/DRAFT_REL),'selected_case_count':30,'selected_target_cell_count':44640,
        'execution_selection_sha256':sha256(root/SELECTION_REL),'execution_selection_version':2,
        'prior_evaluation_mask_overlap_count':0,'metadata_only_replacement_count':2,
        'unique_train_target_view_count':len(unique),'models':list(MODELS),'training_references':references,
        'payload_dependency_sha256':{name:sha256(root/name) for name in sorted(files)},
        'diffusion_sampling':{'draws':100,'steps':50,'chunk':8,'inference_batch_size':1},
        'seed_rule':'SHA256 residual_fit_diagnostic_v1|20261210|fold_id|example_id; first 8 bytes big endian mod 2**63; same for the two v models',
        'planned_retained_real_diffusion_draws':6000,'synthetic_runtime_diffusion_draws':300,
        'anchor_v_sampling':'Invoke immutable residual DDPM sampler, save true native residual quantiles, add visible float32 anchor once exactly as frozen public sample. Check public sampler parity on synthetic actual models before real inference.',
        'physical_decode':'Use fold robust identity scaler. raw=center+scale*absolute_scaled; native residual is never recentered alone. Check actual inverse and linear quantile oracle.',
        'required_residual_coordinates':'After target gate, save both mathematical physical residual (y-anchor_raw)/scale and the actual FIT-loss float32 target cast/subtraction reference; do not conflate their rounding.',
        'target_gate':'Persist and verify all 120 method-case predictions and 30 visible-anchor files. Commit immutable prediction_completion. Only then unlock 29 unique fixed FIT raw target views; duplicate source mask reused from cache.',
        'summary':'Equal selected in-sample FIT cases within channel, NOT the 630-mask heldout macro; no population CI.',
        'resume':'Per-case JSON plus SHA marker binds diagnostic identity, exact FIT metadata, checkpoints and source protocols. Completed files and final report immutable; resume target-free cases before target gate.',
        'runtime_gate':'Mandatory synthetic actual four-branch physical prediction test, true native residual/public sample exact quantile parity and zero-weight point tests; no synthetic optimizer.',
        'hybrid_development_authorized':True,'hybrid_weights_fitted':False,'final_model_selected':False,
        'optimizer_steps':0,'development_heldout_targets_permitted':False,'validation_used':False,'final_test_access_permitted':False,
        'raw_draws_saved':False,'model_scaler_mask_or_checkpoint_changes':False,
        'technical_stop_rule':'Any hash/metadata/coordinate/nonfinite/mask/parity/environment failure: stop. No silent data/model/scaler/seed/budget change.'}
    atomic_json(root/PROTOCOL_REL,protocol);files.add(PROTOCOL_REL)
    manifest={'contract_id':'residual_anchor_train_diagnostic_bundle_v1','diagnostic_protocol_sha256':sha256(root/PROTOCOL_REL),
        'file_sha256':{name:sha256(root/name) for name in sorted(files)}}
    contents={name:(root/name).read_bytes() for name in sorted(files)}
    contents['payload_manifest.json']=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    bootstrap=BOOTSTRAP.replace('from score_station_holdout_pilot_v1 import run','from run_residual_anchor_train_diagnostic_v1 import run')
    bootstrap=bootstrap.replace("manifest['scoring_protocol_sha256']","manifest['diagnostic_protocol_sha256']")
    bootstrap=bootstrap.replace('CEVRE_PRO_scores_v1_','CEVRE_PRO_residual_fit_diagnostic_v1_')
    start=bootstrap.index("fields=('status'")
    bootstrap=bootstrap[:start]+"""fields=('status','selected_case_count','selected_target_cell_count','unique_train_target_view_count',
        'method_case_prediction_count','resumed_prediction_count','optimizer_steps','retained_diffusion_draw_count','fresh_real_diffusion_draws',
        'train_targets_accessed','development_heldout_used','validation_used','final_test_used','report','results_archive')
print(json.dumps({k:report[k] for k in fields if k in report},indent=2))
"""
    contents['__main__.py']=bootstrap.encode('utf-8')
    package=root/BUNDLE_REL;package.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name,data in contents.items():
            entry=zipfile.ZipInfo(name,date_time=(2026,12,10,0,0,0));entry.compress_type=zipfile.ZIP_DEFLATED
            entry.external_attr=0o100644<<16;archive.writestr(entry,data)
    result={'status':'ready_residual_fit_diagnostic_v1_gpu_execution_pending','package':BUNDLE_REL,
        'package_sha256':sha256(package),'package_bytes':package.stat().st_size,'payload_file_count':len(files),
        'protocol':PROTOCOL_REL,'protocol_sha256':sha256(root/PROTOCOL_REL),'selected_case_count':30,
        'unique_train_target_view_count':len(unique),'method_case_prediction_count':120,
        'optimizer_steps':0,'new_real_diffusion_draws_planned':6000,'training_started':False,
        'diagnostic_executed_locally':False,'hybrid_weights_fitted':False,'validation_used':False,'final_test_used':False}
    atomic_json(root/'dist/residual_anchor_train_diagnostic_v1_release.json',result)
    print(json.dumps(result,indent=2));return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    run(parser.parse_args().root)
