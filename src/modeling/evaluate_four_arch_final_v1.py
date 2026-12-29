"""Verify four terminal models -> valid final-freeze -> bounded final inference -> score."""
import json
import platform
import zipfile
from pathlib import Path
from unittest.mock import patch
from station_holdout_development_v1 import read_json,sha256,digest_json
from four_arch_final_contract_v1 import (PROTOCOL_REL,TRAIN_REL,MODELS,METHODS,REASON,preflight,
    freeze_decisions,stage_sealed_inputs,metadata_frame,FinalTargets,immutable_json,immutable_bytes,relative,verify_freeze)
from four_arch_final_artifacts_v1 import (sample_seed,case_binding,commit_case,verify_case,complete,save_npy,verify_completion_bytes)
from four_arch_final_scoring_v1 import apply_hybrid,score_cells,write_report
from station_holdout_prediction_artifacts_v1 import target_layout,interpolate_visible,safe_example_id
from multistation_dataset import CHANNEL_CODES

OUTPUTS=('identity.json','protocol.json','metadata_frame.json','fusion_transfer.json','source_gate.json','runtime_contracts.json',
    'final_freeze.json','frozen_artifact_index.json','input_stage_receipt.json','forecasts_completion.json',
    'target_access_log.json','scored_cells.npz','example_channel_scores.csv','stratum_scores.csv','summary.json','final_summary.md')


def load_models(torch,payload,runs,p,train_p,trained,batches):
    from four_arch_full_training_contract_v1 import binding_for,validate_checkpoint
    from station_holdout_pilot_contract_v1 import verified_checkpoint_marker
    from train_four_arch_full_v1 import make_model
    from train_interpolation_anchor_pilot_v1 import model_digest
    folder=Path(runs)/p['training_run_name']
    if sha256(folder/'report.json')!=p['training_report_sha256']:raise ValueError('Drive training report differs')
    if any(sha256(folder/a['path'])!=a['sha256'] for a in trained['output_artifacts']):raise ValueError('Drive training artifact differs')
    models={};records=[]
    for r in trained['records']:
        kind=r['model'];binding=binding_for(train_p,kind,trained['protocol_sha256'],trained['identity_sha256'])
        marker=verified_checkpoint_marker(folder/kind,binding);path=folder/kind/'checkpoint_0020000.pt'
        if marker is None or marker['step']!=20000 or marker['checkpoint_file']!=path.name or sha256(path)!=r['checkpoint_sha256']:raise ValueError('Terminal checkpoint bytes differ')
        saved=torch.load(path,map_location='cpu',weights_only=True);validate_checkpoint(saved,binding,batches)
        if (saved['step']!=20000 or marker['model_state_sha256']!=r['model_state_sha256']
            or saved['model_state_sha256']!=r['model_state_sha256'] or model_digest(saved['model_state_dict'])!=r['model_state_sha256']
            or not all(torch.isfinite(v).all() for v in saved['model_state_dict'].values())):raise ValueError('Terminal tensor state differs')
        torch.manual_seed(binding['initialization_seed']);torch.cuda.manual_seed_all(binding['initialization_seed'])
        model=make_model(kind,train_p)
        if model_digest(model)!=r['initial_state_sha256'] or saved['initial_state_sha256']!=r['initial_state_sha256']:raise ValueError('Fresh initialization lineage differs')
        model.load_state_dict(saved['model_state_dict']);models[kind]=model.to('cuda:0').eval()
        records.append({'model':kind,'checkpoint':str(path),'checkpoint_sha256':r['checkpoint_sha256'],
            'model_state_sha256':r['model_state_sha256'],'initial_state_sha256':r['initial_state_sha256'],'step':saved['step'],
            'fit_station_ids':saved['fit_station_ids'],'validation_used':False,'final_test_used_for_training':False})
        del saved;print(f'Verified terminal model bytes/state: {len(records)}/4; California sealed.',flush=True)
    return models,{'status':'passed_four_arch_final_model_gate_v1','training_report_sha256':p['training_report_sha256'],
        'checkpoints':records,'checkpoint_bytes_and_states_verified':4,'optimizer_steps':0,'final_test_loader_constructed':False}


def predict_case(torch,np,models,scaler,meta,inputs,rules,iqrs):
    from multistation_torch_data import collate_model_inputs
    from generate_four_arch_predictions_v1 import predict_point
    condition=collate_model_inputs([inputs],scaler).to('cuda:0')
    layout=target_layout(meta,inputs);indices=np.asarray([i for _,i in layout],dtype=np.int64);channels=indices%5;codes=[key[3] for key,_ in layout]
    _,line,boundaries=interpolate_visible(inputs,meta)
    available=np.asarray([v is not None for v in line],dtype=np.uint8)
    q=np.zeros((len(layout),6,5),dtype='<f8');q[:,0,:]=np.asarray([v if v is not None else 0. for v in line])[:,None]
    for kind,index in [('anchor_tcn',1),('anchor_bigru',3),('anchor_patch_transformer',4)]:
        q[:,index,:]=predict_point(torch,np,models[kind],condition,scaler,meta,inputs)[:,None]
    noise=torch.Generator(device='cuda:0').manual_seed(sample_seed(meta['example_id']))
    with torch.no_grad():sampled=models['anchor_v'].sample(condition,num_samples=100,sample_chunk_size=8,generator=noise)
    if tuple(sampled.shape)!=(1,100,5,inputs.shape[0]) or not torch.isfinite(sampled).all():raise ValueError('Final diffusion shape/finite output differs')
    scaled=sampled[0].detach().cpu().numpy().transpose(0,2,1).reshape(100,-1)[:,indices].astype('<f8')
    centers=np.asarray([scaler.parameters_by_channel[c].center for c in CHANNEL_CODES]);scales=np.asarray([scaler.parameters_by_channel[c].scale for c in CHANNEL_CODES])
    draws=scaled*scales[channels][None,:]+centers[channels][None,:]
    if not np.isfinite(draws).all():raise ValueError('Nonfinite final physical draws')
    q[:,2,:]=np.quantile(draws,[.05,.25,.5,.75,.95],axis=0,method='linear').T
    # Positive affine inversion must commute with every reported quantile.
    inverted=np.quantile(scaled,[.05,.25,.5,.75,.95],axis=0,method='linear').T*scales[channels,None]+centers[channels,None]
    if not np.allclose(q[:,2,:],inverted,rtol=1e-12,atol=1e-12):raise AssertionError('Diffusion inverse/channel alignment differs')
    q[:,5,:]=apply_hybrid(np,q[:,[1,2,3,4],:],codes,meta['window_family'],rules,iqrs)
    del condition,sampled,scaled,noise
    return q,np.asarray(draws,dtype='<f8'),available,boundaries


def verify_hybrid(np,meta,q,rules,iqrs):
    codes=[c for c in CHANNEL_CODES if c in meta['parameter_codes']]*meta['masked_steps_per_channel']
    expected=apply_hybrid(np,q[:,[1,2,3,4],:],codes,meta['window_family'],rules,iqrs)
    if not np.array_equal(q[:,5,:],expected):raise ValueError('Saved final hybrid differs from frozen rule')
    for i in (0,1,3,4):
        if not np.array_equal(q[:,i,:],np.repeat(q[:,i,2:3],5,axis=1)):raise ValueError('Saved point quantiles are not constant')


def collect_targets(np,base,output,frame,completion):
    from four_arch_development_io_v1 import target
    verify_completion_bytes(output,frame,completion)
    completion_sha=sha256(output/'forecasts_completion.json');allowed={m['source_dataset_index'] for m in frame['examples']}
    gate=FinalTargets(base,base.loss_targets_at,allowed,completion_sha);collected=[];resumed=0
    with patch.object(base,'loss_targets_at',side_effect=gate):
        for i,meta in enumerate(frame['examples']):
            folder=output/'scored_targets'/safe_example_id(meta['example_id']);mf_path=folder/'target_manifest.json'
            binding={'completion_sha256':completion_sha,'metadata_sha256':digest_json(meta),
                'prediction_manifest_sha256':completion['artifacts'][i]['manifest_sha256']}
            if mf_path.exists():
                mf=read_json(mf_path)
                if mf['binding']!=binding or sha256(folder/'targets.npy')!=mf['target_sha256']:raise ValueError('Committed scoring target changed')
                y=np.load(folder/'targets.npy',allow_pickle=False);resumed+=1
            else:
                y,_=target(np,base,meta);y=np.asarray(y,dtype='<f8');save_npy(np,folder/'targets.npy',y)
                immutable_json(mf_path,{'contract_id':'four_arch_committed_final_target_view_v1','binding':binding,'target_sha256':sha256(folder/'targets.npy')})
            expected_count=meta['masked_steps_per_channel']*len(meta['parameter_codes'])
            if y.shape!=(expected_count,) or y.dtype.str!='<f8' or not np.isfinite(y).all():raise ValueError('Invalid committed final target array')
            collected.append(y)
            if (i+1)%10==0 or i+1==126:print(f'Final scoring target views committed: {i+1}/126 (reused {resumed}); all choices frozen.',flush=True)
    log={'contract_id':'four_arch_final_target_access_v1','completion_sha256':completion_sha,
        'allowed_source_indices':sorted(allowed),'opened_source_indices_this_process':gate.opened,
        'committed_target_examples':126,'reused_committed_target_examples':resumed,
        'all_forecasts_verified_before_target_views':True,'no_post_test_refitting':True,
        'validation_used':False,'final_test_used':True,'optimizer_steps':0}
    return np.concatenate(collected),log


def package_results(output,report):
    if [a['path'] for a in report['output_artifacts']]!=list(OUTPUTS):raise ValueError('Final result allowlist differs')
    tmp=output/'results.zip.tmp'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in ('report.json',*OUTPUTS):z.write(output/name,arcname=name)
    tmp.replace(output/'results.zip')


def run(root,payload,output_dir,*,preflight_only=False):
    root,payload,runs=Path(root).resolve(),Path(payload).resolve(),Path(output_dir).resolve()
    print('Checking completed four-model training and frozen bounded final protocol; California not opened yet.',flush=True)
    p,train_p,trained,batches,frame=preflight(root,payload)
    if preflight_only:return {'status':'passed_four_arch_final_preflight_v1','planned_final_masks':126,'target_views_opened':0,'optimizer_steps':0}
    import numpy as np
    import torch
    env={'python':platform.python_version(),'numpy':np.__version__,'torch':str(torch.__version__),
        'cuda':torch.version.cuda,'gpu_name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    if not env['python'].startswith('3.13.') or any(env[k]!=trained['environment'][k] for k in ('numpy','torch','cuda','gpu_name')):raise RuntimeError('Use existing Colab Python3.13.x/NumPy2.1.3/Torch2.11.0/CUDA13/T4; do not install Torch/CUDA')
    torch.set_num_threads(2);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    protocol_sha=sha256(payload/PROTOCOL_REL);output=runs/('four_arch_final_evaluation_v1_'+protocol_sha[:12])
    if root==output or root in output.parents or payload==output or payload in output.parents:raise ValueError('Output must be separate')
    identity={'contract_id':'four_arch_final_evaluation_run_v1','protocol_sha256':protocol_sha,
        'payload_manifest_sha256':sha256(payload/'payload_manifest.json'),'training_report_sha256':p['training_report_sha256'],'environment':env}
    immutable_json(output/'identity.json',identity);immutable_bytes(output/'protocol.json',(payload/PROTOCOL_REL).read_bytes())
    immutable_bytes(output/'metadata_frame.json',(payload/p['frame']).read_bytes());immutable_bytes(output/'fusion_transfer.json',(payload/p['fusion_transfer']).read_bytes())
    from generate_four_arch_predictions_v1 import runtime_checks
    print('Checking synthetic physical inverse and anchor-once contract before final access...',flush=True)
    immutable_json(output/'runtime_contracts.json',runtime_checks(torch,np))
    models,source_gate=load_models(torch,payload,runs,p,train_p,trained,batches)
    source_gate['runtime_contracts_sha256']=sha256(output/'runtime_contracts.json');immutable_json(output/'source_gate.json',source_gate)
    freeze_rel,freeze_sha=freeze_decisions(root,payload,output,p,trained,source_gate)
    immutable_json(output/'frozen_artifact_index.json',read_json(output/'final_freeze.json')['frozen_artifacts'])
    checkpoints={r['model']:r['checkpoint_sha256'] for r in trained['records']};identity_sha=sha256(output/'identity.json')
    if (output/'report.json').exists():
        done=read_json(output/'report.json')
        if done['status']!='completed_four_arch_bounded_final_evaluation_v1' or done['identity_sha256']!=identity_sha or any(sha256(output/a['path'])!=a['sha256'] for a in done['output_artifacts']):raise ValueError('Completed final report changed')
        complete(np,output,frame,identity_sha,freeze_sha,checkpoints);package_results(output,done);return done
    print('Valid final-freeze committed. Staging only sealed California inputs; no model/scaler/rule changes allowed.',flush=True)
    stage=stage_sealed_inputs(root,payload,p,freeze_rel);immutable_json(output/'input_stage_receipt.json',stage)
    with (root/p['final_mask_path']).open(encoding='utf-8') as f:records=[json.loads(line) for line in f if line.strip()]
    if metadata_frame(records,frame['source_csv_sha256'],frame['mask_jsonl_sha256'])!=frame:raise ValueError('Staged final metadata differs from frozen frame')
    del records
    from multistation_dataset import MultistationMaskedDataset
    from multistation_scaling import MultistationScaler
    print('Opening frozen final-test loader for target-free model inputs; target-view API remains sealed.',flush=True)
    base=MultistationMaskedDataset(root,'final_test',allow_final_test=True,final_test_access_reason=REASON,final_freeze_manifest_rel=freeze_rel)
    if base.final_freeze_manifest_sha256!=freeze_sha:raise ValueError('Loader used another freeze')
    scaler=MultistationScaler.from_train_report(payload,p['scaler_candidate']);rules=read_json(payload/p['fusion_transfer']);iqrs=p['metric_normalizer_iqr_by_channel']
    deny=PermissionError('Final targets sealed until all126 forecast/draw receipts pass')
    resumed=0
    with patch.object(base,'loss_targets_at',side_effect=deny),patch.object(MultistationMaskedDataset,'__getitem__',side_effect=deny):
        for number,meta in enumerate(frame['examples'],1):
            index=meta['source_dataset_index'];sid,actual=base.examples[index]
            if actual!={k:v for k,v in meta.items() if k!='source_dataset_index'} or sid!=meta['station_id']:raise ValueError('Final loader source ordering differs')
            folder=output/'forecasts'/safe_example_id(meta['example_id']);binding=case_binding(meta,identity_sha,freeze_sha,checkpoints)
            if (folder/'prediction_manifest.json').exists():
                _,q,_=verify_case(np,folder,meta,binding);resumed+=1
            else:
                q,draws,a,boundaries=predict_case(torch,np,models,scaler,meta,base.model_inputs_at(index),rules,iqrs)
                commit_case(np,folder,meta,binding,q,draws,a,boundaries);del draws,a
            verify_hybrid(np,meta,q,rules,iqrs)
            print(f'Final target-free forecast saved: {number}/126 (reused {resumed}); target views sealed.',flush=True)
        completion,quantiles,available=complete(np,output,frame,identity_sha,freeze_sha,checkpoints)
    del models;torch.cuda.empty_cache()
    verify_freeze(root,freeze_rel)
    for name,h in p['final_input_sha256'].items():
        if sha256(root/name)!=h:raise ValueError('Frozen final input changed after generation')
    print('All126 physical forecasts/draws hashed. Opening only the frozen126 target views for final scoring; no refitting.',flush=True)
    with patch.object(MultistationMaskedDataset,'__getitem__',side_effect=PermissionError('Use final target gate')):
        targets,access=collect_targets(np,base,output,frame,completion)
    rows,strata,summary=score_cells(np,frame,quantiles,targets,available,iqrs)
    npz=output/'scored_cells.npz'
    if not npz.exists():
        tmp=output/'scored_cells.npz.tmp'
        with tmp.open('wb') as f:np.savez_compressed(f,quantiles=quantiles,targets=targets,interpolation_available=available)
        tmp.replace(npz)
    else:
        with np.load(npz,allow_pickle=False) as saved:
            if set(saved.files)!={'quantiles','targets','interpolation_available'} or not np.array_equal(saved['quantiles'],quantiles) or not np.array_equal(saved['targets'],targets) or not np.array_equal(saved['interpolation_available'],available):raise ValueError('Committed scored-cell archive changed')
    from evaluate_hybrid_outer_v1 import table
    # Derived tables are regenerated only before the terminal report is committed.
    table(output/'example_channel_scores.csv',rows);table(output/'stratum_scores.csv',strata)
    access_path=output/'target_access_log.json'
    if access_path.exists():
        prior=read_json(access_path)
        process_fields={'opened_source_indices_this_process','reused_committed_target_examples'}
        if {k:v for k,v in prior.items() if k not in process_fields}!={k:v for k,v in access.items() if k not in process_fields}:raise ValueError('Committed scoring access proof changed')
        access=prior  # Preserve the first complete scoring receipt after a crash.
    immutable_json(access_path,access);immutable_json(output/'summary.json',summary)
    immutable_bytes(output/'final_summary.md',write_report(summary).encode('utf-8'))
    report={'status':'completed_four_arch_bounded_final_evaluation_v1','identity_sha256':identity_sha,'protocol_sha256':protocol_sha,
        'training_report_sha256':p['training_report_sha256'],'final_freeze_sha256':freeze_sha,'selected_final_masks':126,
        'universe_final_masks':46608,'target_cells':102072,'channel_strata':108,'methods':list(METHODS),
        'primary':'four_weighted_adjusted','case_score_rows':len(rows),'stratum_score_rows':len(strata),
        'target_free_forecast_cases':126,'resumed_forecast_cases_this_process':resumed,'retained_diffusion_draws_per_case':100,
        'optimizer_steps':0,'validation_used':False,'final_test_used':True,'final_full_training_completed':True,
        'all_decisions_frozen_before_final_access':True,'all_forecasts_committed_before_target_views':True,
        'post_test_refitting':False,'full_46608_benchmark_completed':False,'confidence_intervals_computed':False,
        'output_artifacts':[{'path':n,'sha256':sha256(output/n)} for n in OUTPUTS],
        'report':str(output/'report.json'),'results_archive':str(output/'results.zip')}
    immutable_json(output/'report.json',report);package_results(output,report);return report
