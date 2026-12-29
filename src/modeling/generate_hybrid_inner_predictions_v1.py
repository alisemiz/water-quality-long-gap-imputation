"""Target-free inner OOF generation; no training, scoring or hybrid fitting."""
import hashlib,json,math,platform,time
from pathlib import Path
from unittest.mock import patch
from station_holdout_development_v1 import read_json,sha256,atomic_json,digest_json
from train_hybrid_inner_components_v1 import preflight as training_preflight,make_model
from hybrid_inner_components_contract_v1 import MODELS,PREP_REL,binding_for,validate_checkpoint,boundary_prefix
from hybrid_nested_data_v1 import Fit3Scaler
from hybrid_inner_prediction_artifacts_v1 import (
    PROTOCOL_REL,TRAIN_REPORT_REL,QUANTILES,contexts,station_metas,case_binding,baseline_binding,
    sample_seed,target_layout,safe_example_id,verify_case,write_case,assemble)

def static_preflight(root,payload):
    root,payload=Path(root),Path(payload);p=read_json(payload/PROTOCOL_REL)
    if p['protocol_id']!='hybrid_inner_predictions_v1' or p['status']!='frozen_for_target_free_inner_generation':raise ValueError('Inner prediction protocol differs')
    for key in ('optimizer_steps','target_access_permitted','hybrid_weights_fitted','validation_used','final_test_access_permitted'):
        if p[key]:raise ValueError('Inner prediction scope differs')
    for name,expected in p['payload_dependency_sha256'].items():
        if sha256(payload/name)!=expected:raise ValueError('Inner prediction payload changed: '+name)
    training,pools=training_preflight(root,payload);report=read_json(payload/TRAIN_REPORT_REL/'report.json')
    if sha256(payload/TRAIN_REPORT_REL/'report.json')!=p['training_report_sha256'] or report['identity_sha256']!=p['training_identity_sha256'] or report['completed_model_count']!=40 or report['total_retained_optimizer_steps']!=80000 or report['heldout_inference_performed']:
        raise ValueError('Completed inner training gate differs')
    views=contexts(next(iter(pools.values())).base,pools,training,payload)
    counts={'inner_assignment_count':len(views),'unique_inner_mask_count':628,'learned_case_count':sum(len(v.metas)*4 for v in views),
        'learned_prediction_row_count':sum(sum(len(target_layout(m)) for m in v.metas)*4 for v in views)}
    if counts!=p['expected_counts']:raise ValueError('Frozen inner prediction grid differs')
    return p,training,report,pools

def verified_terminals(torch,base,pools,training,report,p,runs):
    from station_holdout_pilot_contract_v1 import verified_checkpoint_marker
    from train_interpolation_anchor_pilot_v1 import model_digest
    training_run=Path(runs)/p['training_run_name']
    if sha256(training_run/'report.json')!=p['training_report_sha256'] or sha256(training_run/'identity.json')!=p['training_identity_sha256']:raise ValueError('Drive training report/identity bytes differ')
    verified={}
    for entry in training['pools']:
        view=pools[entry['pool_id']];batches=read_json(Path(p['payload_root'])/entry['schedule'])['batches'];prefix=boundary_prefix(view,batches)
        for kind in MODELS:
            record=next(r for r in report['records'] if (r['pool_id'],r['model'])==(view.pool_id,kind))
            binding=binding_for(p['training_protocol_sha256'],p['training_identity_sha256'],view,kind,entry)
            folder=training_run/view.pool_id/kind;marker=verified_checkpoint_marker(folder,binding)
            if marker is None or marker['step']!=2000 or marker['checkpoint_file']!='checkpoint_0002000.pt' or marker['checkpoint_sha256']!=record['checkpoint_sha256']:raise ValueError('Expected inner terminal marker missing/different')
            path=folder/marker['checkpoint_file'];saved=torch.load(path,map_location='cpu',weights_only=True)
            validate_checkpoint(saved,binding,batches=batches,prefix=prefix)
            for key in ('step','initial_state_sha256','model_state_sha256','seen_station_counts','visible_boundary_usage','loss_trace','first_step_measurements','elapsed_training_seconds','excluded_station_target_views_opened'):
                if saved[key]!=record[key]:raise ValueError('Inner checkpoint metadata differs from completed report: '+key)
            if model_digest(saved['model_state_dict'])!=record['model_state_sha256'] or not all(torch.isfinite(t).all() for t in saved['model_state_dict'].values()):raise ValueError('Inner terminal tensor state differs/nonfinite')
            torch.manual_seed(entry['initialization_seed']);fresh=make_model(torch,training,kind,torch.device('cpu'))
            if model_digest(fresh)!=record['initial_state_sha256']:raise ValueError('Fresh initialization fingerprint differs')
            verified[view.pool_id,kind]={**record,'path':str(path)};del saved,fresh
            print(f'Verified inner terminal checkpoint {len(verified)}/40: {view.pool_id} / {kind}.',flush=True)
    return verified

def load_model(torch,training,kind,info):
    from train_interpolation_anchor_pilot_v1 import model_digest
    path=Path(info['path'])
    if sha256(path)!=info['checkpoint_sha256']:raise ValueError('Inner checkpoint changed after verification')
    saved=torch.load(path,map_location='cpu',weights_only=True);model=make_model(torch,training,kind,torch.device('cpu'))
    model.load_state_dict(saved['model_state_dict'],strict=True);del saved
    if model_digest(model)!=info['model_state_sha256']:raise ValueError('Loaded inner state differs')
    return model.to('cuda:0').eval()

def predict_case(torch,np,model,kind,condition,scaler,meta,inputs,pool_id):
    from multistation_dataset import CHANNEL_CODES
    from profile_station_holdout_candidates_v1 import tensor_digest
    from station_holdout_prediction_artifacts_v1 import linear_quantile
    layout=target_layout(meta,inputs);indices=np.asarray([i for key,i in layout],dtype=np.int64);channels=indices%5
    if kind not in MODELS or tuple(condition.shape)!=(1,25,inputs.shape[0]) or not torch.isfinite(condition).all() or not torch.all(condition[:,:5][condition[:,5:10]==0]==0):raise ValueError('Invalid target-free model condition/branch')
    parameters=scaler.parameters_by_channel
    if any(p.transform!='identity' or p.scale<=0 for p in parameters.values()):raise ValueError('Expected identity robust FIT3 scaling')
    centers=np.asarray([parameters[c].center for c in CHANNEL_CODES],dtype=np.float64)
    scales=np.asarray([parameters[c].scale for c in CHANNEL_CODES],dtype=np.float64)
    draws=None;started=time.perf_counter()
    with torch.no_grad():
        if kind.endswith('_v'):
            samples=model.sample(condition,num_samples=100,sample_chunk_size=8,generator=torch.Generator(device=condition.device).manual_seed(sample_seed(pool_id,meta['example_id'])))
            if tuple(samples.shape)!=(1,100,5,inputs.shape[0]) or not torch.isfinite(samples).all() or not torch.all(samples.masked_select(~condition[:,10:15].bool().unsqueeze(1).expand_as(samples))==0):raise ValueError('Inner diffusion sample layout/mask/nonfinite error')
            draws=np.ascontiguousarray(samples[0].detach().cpu().numpy().transpose(0,2,1).reshape(100,-1)[:,indices],dtype='<f4');del samples
            absolute_scaled=draws.astype(np.float64)
            raw=absolute_scaled*scales[channels][None,:]+centers[channels][None,:]
            values=np.quantile(raw,[.05,.25,.5,.75,.95],axis=0,method='linear').T
            for i,q in enumerate((.05,.25,.5,.75,.95)):
                if not math.isclose(float(values[0,i]),linear_quantile(raw[:,0].tolist(),q),rel_tol=1e-12,abs_tol=1e-12):raise AssertionError('Inner physical quantile rank oracle differs')
            del raw
        else:
            prediction=model(condition)
            if tuple(prediction.shape)!=(1,5,inputs.shape[0]) or not torch.isfinite(prediction).all():raise ValueError('Invalid inner point prediction')
            absolute_scaled=prediction[0].detach().cpu().numpy().transpose(1,0).reshape(1,-1)[:,indices].astype(np.float64);del prediction
            values=(absolute_scaled[0]*scales[channels]+centers[channels])[:,None]
    if not np.isfinite(values).all():raise ValueError('Nonfinite physical output; no clipping')
    for channel in sorted(set(channels.tolist())):
        first=next(i for i,c in enumerate(channels) if c==channel);small=[0.]*5;small[channel]=float(absolute_scaled[0,first]);include=[0]*5;include[channel]=1
        expected=scaler.inverse_predictions(small,CHANNEL_CODES,include_mask=include)[channel]
        if not math.isclose(expected,float(absolute_scaled[0,first]*scales[channel]+centers[channel]),rel_tol=1e-12,abs_tol=1e-12):raise AssertionError('Inner physical inverse differs from scaler API')
    rows=[[*key,*[float(v) for v in value]] for (key,index),value in zip(layout,values)]
    return rows,{'condition_sha256':tensor_digest(condition),'physical_inverse_checked':True,'physical_quantile_oracle_checked':kind.endswith('_v'),
        'model_public_output_coordinates':'absolute_scaled','anchor_added_by_generator':False,'raw_center_added_once':True,
        'samples_per_example':100 if draws is not None else None,'prediction_compute_seconds':time.perf_counter()-started},draws

def run(root,payload,output_dir,*,preflight_only=False):
    root,payload,runs=Path(root).resolve(),Path(payload).resolve(),Path(output_dir).resolve()
    print('Checking completed 40-model training, frozen inner masks and station partitions...',flush=True)
    p,training,report,metadata_pools=static_preflight(root,payload)
    if preflight_only:return {'status':'passed_hybrid_inner_predictions_preflight_v1',**p['expected_counts'],'optimizer_steps':0,'heldout_targets_accessed':False,'validation_used':False,'final_test_used':False}
    import numpy as np
    import torch
    from multistation_dataset import MultistationMaskedDataset
    from multistation_torch_data import collate_model_inputs
    from train_interpolation_anchor_pilot_v1 import model_digest
    from hybrid_nested_data_v1 import nested_pools,PLAN_REL
    from prepare_hybrid_nested_development_v1 import source_identity
    from station_holdout_prediction_artifacts_v1 import interpolate_visible
    environment={'python':platform.python_version(),'numpy':np.__version__,'torch':str(torch.__version__),'cuda':torch.version.cuda,
        'gpu_name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    if environment!=report['environment']:raise RuntimeError('Use same Colab2026.10/Python3.13.16/NumPy2.1.3/Torch2.11.0/TeslaT4; do not pip-change Torch/CUDA')
    torch.set_num_threads(2);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    from hybrid_inner_prediction_runtime_v1 import runtime_checks
    print('Checking four physical output branches and retained draw round-trip using synthetic inputs...',flush=True)
    runtime=runtime_checks(torch,np)
    protocol_sha=sha256(payload/PROTOCOL_REL);output=runs/('hybrid_inner_predictions_v1_'+protocol_sha[:12])
    if root==output or root in output.parents or payload==output or payload in output.parents:raise ValueError('Prediction output must be separate')
    identity={'contract_id':'hybrid_inner_predictions_run_v1','protocol_sha256':protocol_sha,
        'payload_manifest_sha256':sha256(payload/'payload_manifest.json'),'training_report_sha256':p['training_report_sha256'],'environment':environment}
    if (output/'identity.json').exists() and read_json(output/'identity.json')!=identity:raise ValueError('Inner prediction run identity differs')
    atomic_json(output/'identity.json',identity);identity_sha=sha256(output/'identity.json');(output/'protocol.json').write_bytes((payload/PROTOCOL_REL).read_bytes())
    base=MultistationMaskedDataset(root,'train');pools,assignments=nested_pools(base,read_json(payload/PLAN_REL),source_identity(root))
    if {k:v.identity_sha256 for k,v in pools.items()}!={k:v.identity_sha256 for k,v in metadata_pools.items()}:raise ValueError('Inner real/metadata pool differs')
    artifacts=[];fresh_count=0;resumed_count=0
    deny=PermissionError('All synthetic targets/full examples sealed during inner OOF generation')
    with patch.object(MultistationMaskedDataset,'__getitem__',side_effect=deny),patch.object(base,'loss_targets_at',side_effect=deny):
        checkpoints=verified_terminals(torch,base,pools,training,report,{**p,'payload_root':str(payload)},runs)
        views=contexts(base,pools,training,payload)
        def save_group(folder,metas,kind,bindings,group_binding,predict):
            nonlocal fresh_count,resumed_count
            for i,meta in enumerate(metas):
                case=folder/'cases'/safe_example_id(meta['example_id']);binding=bindings[meta['example_id']]
                if verify_case(case,binding,meta,kind) is not None:resumed_count+=1
                else:
                    if (output/'completion.json').exists():raise ValueError('Completed inner run is missing a case; restore its artifacts')
                    rows,details,draws=predict(i,meta)
                    write_case(case,binding,meta,kind,rows,details,draws=draws,np=np);fresh_count+=1;del rows,draws
                    if torch.cuda.max_memory_allocated()>p['technical_stop_peak_allocated_bytes']:raise RuntimeError('Inner sampler exceeded frozen allocator cap')
                if (i+1)%5==0 or i+1==len(metas):print(f'{folder.relative_to(output)}: {i+1}/{len(metas)} saved; targets sealed.',flush=True)
            manifest=assemble(folder,metas,kind,bindings,group_binding)
            artifacts.append({'path':str((folder/'prediction_manifest.json').relative_to(output)).replace(chr(92),'/'),
                'sha256':sha256(folder/'prediction_manifest.json'),'model':kind,'example_count':len(metas),
                'prediction_row_count':manifest['csv_checks']['row_count'],'available_row_count':manifest['csv_checks']['available_row_count'],
                'prediction_csv_sha256':manifest['prediction_csv_sha256'],'binding':group_binding})
        for sid in sorted(base.stations):
            selection_path=payload/PREP_REL/f'selections/{sid}.json';metas=station_metas(base,read_json(selection_path))
            bindings={m['example_id']:baseline_binding(identity_sha,m,sha256(selection_path)) for m in metas}
            def linear(i,meta):
                inputs=base.model_inputs_at(meta['source_dataset_index']);layout,values,boundaries=interpolate_visible(inputs,meta)
                return [[*key,v if v is not None else '',int(v is not None)] for (key,index),v in zip(layout,values)],{'visible_boundaries':boundaries,'retrospective':True},None
            save_group(output/'baselines'/sid,metas,'interpolation',bindings,{'identity_sha256':identity_sha,'station_id':sid,'selection_sha256':sha256(selection_path)},linear)
        for entry in training['pools']:
            view=pools[entry['pool_id']];scaler=Fit3Scaler.from_report(payload/entry['scaler_report'],view,entry['scaler_sha256'])
            for kind in MODELS:
                info=checkpoints[view.pool_id,kind];model=None
                for held in (v for v in views if v.fit.pool_id==view.pool_id):
                    bindings={m['example_id']:case_binding(identity_sha,held,kind,m,info,entry['scaler_sha256']) for m in held.metas}
                    def predict(i,meta):
                        nonlocal model
                        if model is None:model=load_model(torch,training,kind,info)
                        inputs=held.model_inputs_at(i);condition=collate_model_inputs([inputs],scaler).to('cuda:0')
                        return predict_case(torch,np,model,kind,condition,scaler,meta,inputs,view.pool_id)
                    save_group(output/'models'/view.pool_id/held.assignment['inner_heldout_station_id']/kind,
                        held.metas,kind,bindings,{'identity_sha256':identity_sha,'inner_view':held.identity(),'checkpoint_sha256':info['checkpoint_sha256'],'scaler_sha256':entry['scaler_sha256']},predict)
                if model is not None:
                    if model_digest(model)!=info['model_state_sha256']:raise AssertionError('Inner inference changed model tensors')
                    del model;torch.cuda.empty_cache()
        if len(artifacts)!=85 or fresh_count+resumed_count!=10676 or sum(a['example_count'] for a in artifacts if a['model']!='interpolation')!=10048 or sum(a['prediction_row_count'] for a in artifacts if a['model']!='interpolation')!=7904640 or sum(a['prediction_row_count'] for a in artifacts if a['model']=='interpolation')!=494040:raise ValueError('Incomplete inner prediction grid')
        for info in checkpoints.values():
            if sha256(info['path'])!=info['checkpoint_sha256']:raise ValueError('Inner checkpoint changed during generation')
        for info in read_json(payload/TRAIN_REPORT_REL/'eligibility_audit.json')['source_train_csv'].values():
            if sha256(root/info['path'])!=info['sha256']:raise ValueError('TRAIN CSV changed during generation')
    completion={'contract_id':'hybrid_inner_all_target_free_predictions_v1','identity_sha256':identity_sha,'training_report_sha256':p['training_report_sha256'],
        'artifacts':artifacts,'retained_draw_file_count':5024,'heldout_targets_accessed':False}
    completion_path=output/'completion.json'
    if completion_path.exists() and read_json(completion_path)!=completion:raise ValueError('Completed inner artifacts changed')
    if not completion_path.exists():atomic_json(completion_path,completion)
    result={'status':'completed_hybrid_inner_target_free_predictions_v1','identity_sha256':identity_sha,'protocol_sha256':protocol_sha,
        'training_report_sha256':p['training_report_sha256'],'completion_manifest_sha256':sha256(completion_path),'environment':environment,'runtime_contracts':runtime,
        'terminal_checkpoint_bytes_verified':40,'unique_inner_mask_count':628,'inner_assignment_count':20,'learned_prediction_case_count':10048,
        'interpolation_case_count':628,'learned_prediction_row_count':7904640,'interpolation_prediction_row_count':494040,
        'retained_diffusion_draw_count':502400,'retained_draw_file_count':5024,'retained_float32_draw_bytes_excluding_headers':1580928000,
        'fresh_case_count':fresh_count,'resumed_case_count':resumed_count,'artifacts':artifacts,'model_weights_updated':False,
        'optimizer_steps':0,'heldout_targets_accessed':False,'hybrid_weights_fitted':False,'calibration_fitted':False,
        'candidate_quality_evaluated':False,'validation_used':False,'final_test_used':False,'report':str(output/'report.json')}
    if (output/'report.json').exists():
        old=read_json(output/'report.json');omit=lambda r:{k:v for k,v in r.items() if k not in ('fresh_case_count','resumed_case_count')}
        if omit(old)!=omit(result):raise ValueError('Completed inner prediction report changed')
        return old
    atomic_json(output/'report.json',result);return result
