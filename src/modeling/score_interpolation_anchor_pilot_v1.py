"""Verify every completed prediction artifact before opening fixed TRAIN targets."""
from __future__ import annotations
import csv,json,platform,zipfile
from pathlib import Path
from unittest.mock import patch
from station_holdout_development_v1 import PLAN_REL,DevelopmentView,FoldSpec,atomic_json,read_json,sha256
from station_holdout_pilot_contract_v1 import verified_checkpoint_marker
from interpolation_anchor_pilot_contract_v1 import checkpoint_binding,MODELS as NEW_MODELS
from interpolation_anchor_prediction_artifacts_v1_1 import verify_csv
from interpolation_anchor_scoring_metrics_v1 import MODELS,build_summary,score_csv
from interpolation_anchor_score_references_v1 import load_reference_scores,candidate_contrasts

PROTOCOL_REL='configs/modeling/interpolation_anchor_scoring_protocol_v1.json'
_TOKEN=object()
OUTPUT_FILES=('identity.json','gate.json','summary.json','example_channel_scores.csv','stratum_scores.csv')

class VerifiedInputs:
    def __init__(self,proof,views,receipts,*,reference_examples=(),_token=None):
        if _token is not _TOKEN:raise PermissionError('Scoring proof must come from complete artifact verification')
        self.proof,self.views,self.receipts,self._token=proof,views,receipts,_token
        self.reference_examples=list(reference_examples)

class TargetGuard:
    def __init__(self,original,allowed):
        self.original,self.allowed,self.ready,self.read_indices=original,set(allowed),False,set()
    def unlock(self,verified):
        if not isinstance(verified,VerifiedInputs) or verified._token is not _TOKEN:raise PermissionError('All artifact gates must pass first')
        self.ready=True
    def __call__(self,index):
        if not self.ready or index not in self.allowed or index in self.read_indices:
            raise PermissionError('Target access is premature, outside fixed subset, or duplicated')
        self.read_indices.add(index)
        return self.original(index)

def static_preflight(root,payload):
    from generate_interpolation_anchor_predictions_v1_1 import static_preflight as generation_preflight
    root,payload=Path(root).resolve(),Path(payload).resolve()
    protocol=read_json(payload/PROTOCOL_REL)
    if protocol['protocol_id']!='interpolation_anchor_pilot_scoring_v1' or protocol['optimizer_steps']!=0 or protocol['final_test_access_permitted'] or protocol['validation_used']:
        raise ValueError('Scoring protocol/access gate differs')
    for name,expected in protocol['payload_dependency_sha256'].items():
        if sha256(payload/name)!=expected:raise ValueError('Scoring payload changed: '+name)
    generation,pilot,training=generation_preflight(root,payload)
    prediction=read_json(payload/protocol['prediction_report'])
    if sha256(payload/protocol['prediction_report'])!=protocol['prediction_report_sha256']:raise ValueError('Pinned prediction report changed')
    if protocol['metric_specification']!=pilot['evaluation']:raise ValueError('Pre-training metric specification changed')
    if prediction['heldout_targets_accessed'] or prediction['learned_prediction_case_count']!=1260:raise ValueError('Target-free prediction gate differs')
    if not protocol['reference_scores_reused_without_old_raw_rescoring'] or protocol['new_models']!=list(NEW_MODELS):raise ValueError('New/reference score scope differs')
    return protocol,generation,pilot,training,prediction

def verify_prediction_files(prediction_run,report,expected_manifests,metas_by_fold):
    """Pure file gate, no target or dataset API call."""
    prediction_run=Path(prediction_run);proof=[]
    if len(report['artifacts'])!=10 or len({(a['fold_id'],a['model']) for a in report['artifacts']})!=10:
        raise ValueError('All ten new model prediction artifacts required')
    for item in report['artifacts']:
        relative=f"{item['fold_id']}/{item['model']}/prediction_manifest.json"
        if item['model'] not in NEW_MODELS or item['prediction_manifest']!=relative or relative not in expected_manifests:
            raise ValueError('Unexpected prediction artifact path/model')
        path=prediction_run/relative
        if sha256(path)!=item['prediction_manifest_sha256']:raise ValueError('Actual prediction manifest bytes differ')
        manifest=read_json(path);expected=expected_manifests[relative]
        if expected['full_manifest'] is not None:
            if manifest!=expected['full_manifest']:raise ValueError('Actual manifest differs from reconstructed lineage')
        elif any(manifest.get(k)!=v for k,v in expected['known_fields'].items()):
            raise ValueError('Actual manifest known fields differ')
        if manifest['prediction_csv']!='predictions.csv':raise ValueError('CSV must stay within this artifact directory')
        csv_path=path.parent/'predictions.csv'
        csv_sha=sha256(csv_path)
        if csv_sha!=item['prediction_csv_sha256'] or csv_sha!=manifest['prediction_csv_sha256']:
            raise ValueError('Actual prediction CSV bytes differ')
        checked=verify_csv(csv_path,metas_by_fold[item['fold_id']],item['model'])
        if checked!=manifest['csv_checks'] or checked['row_count']!=item['prediction_row_count'] or checked['available_row_count']!=item['available_row_count']:
            raise ValueError('Actual prediction key/finite/availability counts differ')
        proof.append({'fold_id':item['fold_id'],'model':item['model'],'prediction_manifest_sha256':sha256(path),
            'prediction_csv_sha256':csv_sha,'csv_checks':checked})
        print(f'Verified prediction artifact {len(proof)}/10: {item["fold_id"]} / {item["model"]}; targets sealed.',flush=True)
    return proof

def verify_inputs(root,payload,runs_dir,base,protocol,generation,pilot,training,prediction):
    runs_dir=Path(runs_dir);payload=Path(payload)
    prediction_run=runs_dir/protocol['prediction_run_name'];training_run=runs_dir/generation['training_run_name']
    for filename,key in (('report.json','prediction_report_sha256'),('identity.json','prediction_identity_sha256'),('completion.json','completion_manifest_sha256')):
        if sha256(prediction_run/filename)!=protocol[key]:raise ValueError('Actual prediction run '+filename+' differs')
    if read_json(prediction_run/'completion.json')!=read_json(payload/protocol['expected_completion']):raise ValueError('Actual global completion differs')
    if sha256(training_run/'report.json')!=generation['training_report_sha256'] or sha256(training_run/'identity.json')!=generation['training_identity_sha256']:
        raise ValueError('Actual training run changed')
    views,metas_by_fold,checkpoint_proof={},{},[]
    for fold in pilot['folds']:
        spec=FoldSpec.from_plan(root,base,fold['fold_id'],plan_path=payload/PLAN_REL)
        held=DevelopmentView(base,spec,'heldout');selected=read_json(payload/fold['evaluation_selection'])['examples']
        metas=[]
        for item in selected:
            meta=held.metadata_at(item['view_index'])
            if any(meta[k]!=v for k,v in item.items() if k!='view_index'):raise ValueError('Selected scoring example metadata differs')
            metas.append(meta)
        views[spec.fold_id]=(held,selected);metas_by_fold[spec.fold_id]=metas
        for kind in NEW_MODELS:
            recorded=next(r for r in training['records'] if r['fold_id']==spec.fold_id and r['model']==kind)
            binding=checkpoint_binding(generation['pilot_protocol_sha256'],generation['training_identity_sha256'],spec,kind,
                fold['fit_schedule_sha256'],fold['scaler_report_sha256'],2000)
            folder=training_run/spec.fold_id/kind;marker=verified_checkpoint_marker(folder,binding)
            if marker is None or marker['step']!=2000 or marker['checkpoint_file']!='checkpoint_0002000.pt' or marker['checkpoint_sha256']!=recorded['checkpoint_sha256']:
                raise ValueError('Actual terminal checkpoint byte/marker gate differs')
            checkpoint_proof.append({'fold_id':spec.fold_id,'model':kind,'checkpoint_sha256':marker['checkpoint_sha256']})
    expected=read_json(payload/protocol['expected_manifests'])
    csv_proof=verify_prediction_files(prediction_run,prediction,expected,metas_by_fold)
    references,reference_proof=load_reference_scores(payload,pilot,protocol['reference_score_file_sha256'])
    receipts={}
    for fold_id,(held,selected) in views.items():
        for kind in NEW_MODELS:
            item=next(a for a in prediction['artifacts'] if a['fold_id']==fold_id and a['model']==kind)
            receipts[(fold_id,kind)]=held.targets_after_predictions(prediction_run/item['prediction_manifest'],
                expected_manifest_sha256=item['prediction_manifest_sha256'])
    if len(checkpoint_proof)!=10 or len(csv_proof)!=10 or len(receipts)!=10:raise ValueError('Global scoring gate is incomplete')
    proof={'status':'passed_all_bytes_before_any_target_access','prediction_report_sha256':protocol['prediction_report_sha256'],
        'prediction_identity_sha256':protocol['prediction_identity_sha256'],'completion_manifest_sha256':protocol['completion_manifest_sha256'],
        'checkpoints':checkpoint_proof,'prediction_artifacts':csv_proof,'verified_receipt_count':10,'frozen_reference_scores':reference_proof,
        'selected_example_count':630,'target_views_opened_at_gate':0,'validation_used':False,'final_test_used':False}
    return VerifiedInputs(proof,views,receipts,reference_examples=references,_token=_TOKEN)

def write_table(path,rows):
    path=Path(path);temporary=path.with_name(path.name+'.tmp')
    if not rows:raise ValueError('Cannot publish an empty score table')
    with temporary.open('w',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    temporary.replace(path)

def run(root,payload,output_dir,*,preflight_only=False):
    root,payload,runs_dir=Path(root).resolve(),Path(payload).resolve(),Path(output_dir).resolve()
    print('Checking original frozen metrics and completed prediction lineage...',flush=True)
    protocol,generation,pilot,training,prediction=static_preflight(root,payload)
    if preflight_only:
        return {'status':'passed_interpolation_anchor_scoring_static_preflight_v1','expected_prediction_artifact_checks':10,
            'actual_prediction_csv_bytes_verified':0,'optimizer_steps':0,'heldout_targets_accessed':False,'validation_used':False,'final_test_used':False}
    from multistation_dataset import MultistationMaskedDataset
    print('Loading frozen TRAIN; every selected target view remains sealed until all actual files pass.',flush=True)
    base=MultistationMaskedDataset(root,'train')
    allowed=set()
    for fold in pilot['folds']:
        allowed.update(e['source_dataset_index'] for e in read_json(payload/fold['evaluation_selection'])['examples'])
    if len(allowed)!=630:raise ValueError('Fixed scoring target scope is not exactly 630 examples')
    guard=TargetGuard(base.loss_targets_at,allowed)
    with patch.object(MultistationMaskedDataset,'__getitem__',side_effect=PermissionError('Full example access is blocked during scoring')),patch.object(base,'loss_targets_at',side_effect=guard):
        verified=verify_inputs(root,payload,runs_dir,base,protocol,generation,pilot,training,prediction)
        if guard.read_indices:raise AssertionError('A target was opened before the global gate')
        output=runs_dir/('interpolation_anchor_scores_v1_'+sha256(payload/PROTOCOL_REL)[:12])
        if root==output or root in output.parents or payload==output or payload in output.parents:raise ValueError('Score output must be separate from source/payload')
        identity={'contract_id':'interpolation_anchor_score_run_v1','scoring_protocol_sha256':sha256(payload/PROTOCOL_REL),
            'payload_manifest_sha256':sha256(payload/'payload_manifest.json'),'prediction_report_sha256':protocol['prediction_report_sha256'],
            'prediction_identity_sha256':protocol['prediction_identity_sha256'],'completion_manifest_sha256':protocol['completion_manifest_sha256'],
            'reference_score_report_sha256':protocol['reference_score_report_sha256'],
            'environment':{'python':platform.python_version(),'implementation':platform.python_implementation(),'device':'cpu'}}
        identity_path=output/'identity.json'
        if identity_path.exists() and read_json(identity_path)!=identity:raise ValueError('Existing scoring run identity differs')
        atomic_json(identity_path,identity)
        completed=output/'report.json'
        if completed.exists():
            previous=read_json(completed)
            if previous['identity_sha256']!=sha256(identity_path) or previous['status']!='completed_interpolation_anchor_pilot_scoring_v1' or previous['target_view_count']!=630:
                raise ValueError('Completed score identity differs')
            if [item['path'] for item in previous['output_artifacts']]!=list(OUTPUT_FILES):
                raise ValueError('Completed score output file allowlist differs')
            for item in previous['output_artifacts']:
                if sha256(output/item['path'])!=item['sha256']:raise ValueError('Completed score artifact changed')
            if previous['summary']!=read_json(output/'summary.json'):raise ValueError('Completed report summary differs from committed artifact')
            if not (output/'results.zip').exists():package_results(output,previous)
            print('Completed scoring report verified and reused; no new target views opened.',flush=True)
            return previous
        atomic_json(output/'gate.json',verified.proof)
        guard.unlock(verified)
        examples=[]
        for fold in pilot['folds']:
            held,selected=verified.views[fold['fold_id']]
            metas=[held.metadata_at(item['view_index']) for item in selected]
            scaler_report=read_json(payload/fold['scaler_report'])
            normalizers=scaler_report['metric_normalizer_iqr_by_channel']
            if normalizers!=fold['metric_normalizer_iqr_by_channel'] or scaler_report['fit_station_ids']!=fold['fold_identity']['fit_station_ids'] or scaler_report['heldout_used_for_fit']:
                raise ValueError('FIT-only raw-channel metric normalizer differs')
            receipt=verified.receipts[(fold['fold_id'],'anchor_tcn')]
            truths={meta['example_id']:receipt.loss_targets_at(item['view_index']) for item,meta in zip(selected,metas)}
            for kind in NEW_MODELS:
                csv_path=runs_dir/protocol['prediction_run_name']/fold['fold_id']/kind/'predictions.csv'
                examples.extend(score_csv(csv_path,metas,truths,kind,normalizers,fold['fold_id']))
            del truths
            print(f'Scored {fold["fold_id"]}: 126 fixed TRAIN-heldout targets; both new residual methods; old scores remain frozen.',flush=True)
        if guard.read_indices!=allowed:raise ValueError('Scoring did not read exactly the fixed 630 target views')
        if len(examples)!=2160:raise ValueError('New example/channel score grid incomplete')
        examples=verified.reference_examples+examples
        summary,strata=build_summary(examples,pilot['folds'])
        summary['paired_candidate_point_contrasts']=candidate_contrasts(examples,pilot['folds'])
        summary['reference_scores_reused_without_old_raw_rescoring']=True
        summary['evaluation_reuse_disclosure']=pilot['evaluation_reuse_disclosure']
        if len(examples)!=6480 or len(strata)!=3240 or any(r['selected_stratum_count']!=108 for r in summary['fold_metrics']):
            raise ValueError('Scored task/channel grid differs from frozen 108 strata per fold/model')
        # Source predictions/checkpoints must remain byte-identical while targets are scored.
        prediction_run=runs_dir/protocol['prediction_run_name']
        for item in prediction['artifacts']:
            manifest_path=prediction_run/item['prediction_manifest']
            if sha256(manifest_path)!=item['prediction_manifest_sha256'] or sha256(manifest_path.parent/'predictions.csv')!=item['prediction_csv_sha256']:
                raise ValueError('Prediction artifact changed during scoring')
        for item in training['records']:
            path=runs_dir/generation['training_run_name']/item['fold_id']/item['model']/'checkpoint_0002000.pt'
            if sha256(path)!=item['checkpoint_sha256']:raise ValueError('Checkpoint changed during scoring')
        for relative,expected in protocol['reference_score_file_sha256'].items():
            if sha256(payload/relative)!=expected:raise ValueError('Frozen old score bytes changed during scoring')
        atomic_json(output/'summary.json',summary)
        write_table(output/'example_channel_scores.csv',examples);write_table(output/'stratum_scores.csv',strata)
        files=OUTPUT_FILES
        report={'status':'completed_interpolation_anchor_pilot_scoring_v1','identity_sha256':sha256(identity_path),
            'scoring_protocol_sha256':sha256(payload/PROTOCOL_REL),'prediction_report_sha256':protocol['prediction_report_sha256'],
            'completion_manifest_sha256':protocol['completion_manifest_sha256'],'summary':summary,
            'selected_example_count':630,'target_view_count':len(guard.read_indices),'actual_prediction_csv_bytes_verified':10,
            'actual_terminal_checkpoint_bytes_verified':10,'all_sources_unchanged_after_scoring':True,
            'new_example_channel_score_rows':2160,'old_reference_example_channel_rows_reused':4320,
            'reference_score_report_sha256':protocol['reference_score_report_sha256'],
            'old_raw_predictions_rescored':False,'output_artifacts':[{'path':name,'sha256':sha256(output/name)} for name in files],
            'optimizer_steps':0,'new_reverse_draws':0,'heldout_targets_accessed':True,
            'target_scope':'Only the 630 frozen internal TRAIN-station-heldout synthetic masks, after the global byte/content gate.',
            'validation_used':False,'final_test_used':False,'confidence_intervals_computed':False,
            'final_model_selected':False,'hybrid_or_calibration_fitted':False,
            'report':str(completed),'results_archive':str(output/'results.zip')}
        atomic_json(completed,report);package_results(output,report)
        return report

def package_results(output,report):
    output=Path(output);temporary=output/'results.zip.tmp'
    if [r['path'] for r in report['output_artifacts']]!=list(OUTPUT_FILES):raise ValueError('Score ZIP output allowlist differs')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name in ('report.json',*[r['path'] for r in report['output_artifacts']]):archive.write(output/name,arcname=name)
    temporary.replace(output/'results.zip')
