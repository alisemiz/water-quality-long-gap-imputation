"""Generate fixed pilot heldout predictions with target access sealed throughout.

This phase never scores, trains, changes a checkpoint, or constructs Florida/
California datasets. All 10 new terminal checkpoint bytes are checked first.
"""
from __future__ import annotations
import hashlib
import json
import math
import platform
from pathlib import Path
from unittest.mock import patch

from station_holdout_development_v1 import PLAN_REL, DevelopmentView, FoldScaler, FoldSpec, atomic_json, read_json, sha256
from station_holdout_pilot_contract_v1 import verified_checkpoint_marker
from interpolation_anchor_pilot_contract_v1 import MODELS, MODEL_IDS, PROTOCOL_REL as PILOT_REL, checkpoint_binding, validate_checkpoint_metadata
from interpolation_anchor_reference_v1 import ANCHOR_POLICY_SHA256
from interpolation_anchor_prediction_artifacts_v1_1 import (
    PROTOCOL_REL, QUANTILES, assemble, case_binding, commit_completed_run, interpolate_visible, linear_quantile,
    safe_example_id, sample_seed, target_layout, verify_case, verify_csv, write_case,
)


def static_preflight(root,payload):
    from train_interpolation_anchor_pilot_v1 import preflight as pilot_preflight
    root,payload=Path(root).resolve(),Path(payload).resolve()
    protocol=read_json(payload/PROTOCOL_REL)
    if protocol['protocol_id']!='interpolation_anchor_predictions_v1_1' or protocol['optimizer_steps']!=0 or protocol['heldout_target_access_permitted']:
        raise ValueError('Unexpected target-free generation protocol')
    for name,expected in protocol['payload_dependency_sha256'].items():
        if sha256(payload/name)!=expected:raise ValueError('Generation payload differs: '+name)
    pilot=pilot_preflight(root,payload)
    if sha256(payload/PILOT_REL)!=protocol['pilot_protocol_sha256']:raise ValueError('Pilot protocol differs')
    report=read_json(payload/protocol['training_report'])
    if sha256(payload/protocol['training_report'])!=protocol['training_report_sha256'] or report['identity_sha256']!=protocol['training_identity_sha256']:
        raise ValueError('Pinned completed training report differs')
    if report['completed_model_count']!=10 or report['total_retained_optimizer_steps']!=20000 or report['heldout_targets_accessed']:
        raise ValueError('Training did not complete the frozen gate')
    if protocol['sampling_specification']!=pilot['evaluation']:raise ValueError('Predeclared sampling/evaluation specification changed')
    if protocol['anchor_policy_sha256']!=ANCHOR_POLICY_SHA256 or report['anchor_policy_sha256']!=ANCHOR_POLICY_SHA256:raise ValueError('Generation anchor policy differs')
    expected={(f['fold_id'],m) for f in pilot['folds'] for m in MODELS}
    if {(r['fold_id'],r['model']) for r in report['records']}!=expected or len(report['records'])!=10:raise ValueError('Completed model grid differs')
    if protocol['validation_used'] or protocol['final_test_access_permitted']:raise ValueError('Global holdout access prohibited')
    return protocol,pilot,report


def verified_terminals(torch,training_run,pilot,report,protocol):
    from train_interpolation_anchor_pilot_v1 import model_digest
    training_run=Path(training_run)
    if sha256(training_run/'identity.json')!=protocol['training_identity_sha256'] or sha256(training_run/'report.json')!=protocol['training_report_sha256']:
        raise ValueError('Drive training report/identity bytes differ from uploaded completed run')
    verified={}
    for fold in pilot['folds']:
        spec=FoldSpec(**{**fold['fold_identity'],'fit_station_ids':tuple(fold['fold_identity']['fit_station_ids'])})
        for kind in MODELS:
            item=next(r for r in report['records'] if r['fold_id']==fold['fold_id'] and r['model']==kind)
            folder=training_run/fold['fold_id']/kind
            binding=checkpoint_binding(protocol['pilot_protocol_sha256'],protocol['training_identity_sha256'],spec,kind,
                fold['fit_schedule_sha256'],fold['scaler_report_sha256'],2000)
            marker=verified_checkpoint_marker(folder,binding)
            if marker is None or marker['step']!=2000 or marker['checkpoint_file']!='checkpoint_0002000.pt' or marker['checkpoint_sha256']!=item['checkpoint_sha256']:
                raise ValueError('Expected terminal Drive checkpoint/marker is missing or different')
            path=folder/marker['checkpoint_file']
            checkpoint=torch.load(path,map_location='cpu',weights_only=True)
            validate_checkpoint_metadata(checkpoint,binding)
            for field in ('initial_state_sha256','model_state_sha256','seen_station_counts','loss_trace','first_step_measurements','anchor_usage','anchor_policy_sha256','semantic_model_id'):
                if checkpoint[field]!=item[field]:raise ValueError('Checkpoint metadata differs from completed report: '+field)
            if checkpoint['step']!=2000 or model_digest(checkpoint['model_state_dict'])!=item['model_state_sha256']:
                raise ValueError('Terminal checkpoint model state hash differs')
            if not all(torch.isfinite(t).all() for t in checkpoint['model_state_dict'].values()):raise ValueError('Nonfinite terminal state')
            verified[(fold['fold_id'],kind)]={**item,'path':str(path)}
            del checkpoint
            print(f'Verified terminal checkpoint {len(verified)}/10: {fold["fold_id"]} / {kind}.',flush=True)
    if len(verified)!=10:raise ValueError('All ten checkpoints must pass before predictions')
    return verified


def load_model(torch,pilot,kind,checkpoint_info):
    from interpolation_anchored_models_v1 import InterpolationAnchoredTCN,InterpolationAnchoredVDiffusion
    from train_interpolation_anchor_pilot_v1 import model_digest
    backbone,diffusion=pilot['backbone'],pilot['diffusion']
    common={'base_channels':backbone['base_channels'],'groups':backbone['groups'],'dilations':tuple(backbone['dilations'])}
    model=(InterpolationAnchoredTCN(**common) if kind=='anchor_tcn' else
        InterpolationAnchoredVDiffusion(**common,diffusion_steps=diffusion['steps'],
            beta_start=diffusion['beta_start'],beta_end=diffusion['beta_end'],timestep_embedding_dim=backbone['diffusion_timestep_embedding_dim']))
    path=Path(checkpoint_info['path'])
    if sha256(path)!=checkpoint_info['checkpoint_sha256']:raise ValueError('Checkpoint changed after global verification')
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'],strict=True);del checkpoint
    if model_digest(model)!=checkpoint_info['model_state_sha256']:raise ValueError('Loaded model state differs')
    return model.to('cuda:0').eval()


def predict_case(torch,np,model,kind,condition,scaler,meta,inputs):
    from multistation_dataset import CHANNEL_CODES
    from profile_station_holdout_candidates_v1 import tensor_digest
    if kind not in MODELS or getattr(model,'semantic_model_id',None)!=MODEL_IDS[kind] or getattr(model,'anchor_policy_sha256',None)!=ANCHOR_POLICY_SHA256:
        raise ValueError('Loaded model has wrong anchor/output semantics')
    from interpolation_anchored_models_v1 import visible_anchor
    anchor=visible_anchor(condition)
    layout=target_layout(meta,inputs)
    indices=np.asarray([i for _,i in layout],dtype=np.int64)
    channels=indices%5
    for parameter in scaler.parameters_by_channel.values():
        if parameter.transform!='identity':raise ValueError('This frozen robust-IQR inverse requires identity transforms')
    centers=np.asarray([scaler.parameters_by_channel[c].center for c in CHANNEL_CODES],dtype=np.float64)
    scales=np.asarray([scaler.parameters_by_channel[c].scale for c in CHANNEL_CODES],dtype=np.float64)
    with torch.no_grad():
        if kind=='anchor_v':
            draws=model.sample(condition,num_samples=100,sample_chunk_size=8,
                generator=torch.Generator(device=condition.device).manual_seed(sample_seed(meta['development_fold_id'],meta['example_id'])))
            mask=condition[:,10:15].bool().unsqueeze(1).expand_as(draws)
            if tuple(draws.shape)!=(1,100,5,inputs.shape[0]) or not torch.all(draws.masked_select(~mask)==0):
                raise AssertionError('Unexpected sampled shape or nonzero output outside target')
            absolute_scaled=draws[0].detach().cpu().numpy().transpose(0,2,1).reshape(100,-1)[:,indices].astype(np.float64)
            raw=absolute_scaled*scales[channels][None,:]+centers[channels][None,:]
            if not np.isfinite(raw).all():raise ValueError('Nonfinite physical draw; no clipping applied')
            values=np.quantile(raw,[.05,.25,.5,.75,.95],axis=0,method='linear').transpose(1,0)
            for q,column in zip((.05,.25,.5,.75,.95),range(5)):
                if not math.isclose(float(values[0,column]),linear_quantile(raw[:,0].tolist(),q),rel_tol=1e-12,abs_tol=1e-12):
                    raise AssertionError('Physical quantile differs from independent linear-rank oracle')
            raw_hash=hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()
            del draws,mask,raw
        else:
            prediction=model(condition)
            if tuple(prediction.shape)!=(1,5,inputs.shape[0]) or not torch.isfinite(prediction).all():raise ValueError('Invalid deterministic prediction')
            absolute_scaled=prediction[0].detach().cpu().numpy().transpose(1,0).reshape(1,-1)[:,indices].astype(np.float64)
            values=(absolute_scaled[0]*scales[channels]+centers[channels])[:,None]
            raw_hash=None
            del prediction
    # Cross-check affine physical inversion against the frozen scaler API for
    # one actual predicted cell of every target channel, before saving outputs.
    for code in meta['parameter_codes']:
        channel=CHANNEL_CODES.index(code)
        first=next(i for i,c in enumerate(channels) if c==channel)
        small=[0.0]*5;small[channel]=float(absolute_scaled[0,first]);include=[0]*5;include[channel]=1
        expected=scaler.inverse_predictions(small,CHANNEL_CODES,include_mask=include)[channel]
        affine=float(absolute_scaled[0,first]*scales[channel]+centers[channel])
        if not math.isclose(affine,expected,rel_tol=1e-12,abs_tol=1e-12):raise AssertionError('Physical inverse differs from checked scaler API')
    rows=[[*key,*[float(v) for v in value]] for (key,_),value in zip(layout,values)]
    return rows,{'condition_sha256':tensor_digest(condition),'raw_target_draws_sha256':raw_hash,
        'raw_draws_saved':False,'samples_per_example':100 if kind=='anchor_v' else None,
        'physical_inverse_checked':True,'linear_quantile_oracle_checked':kind=='anchor_v',
        'anchor_policy_sha256':ANCHOR_POLICY_SHA256,'anchor_usage':anchor.counts(),
        'boundaries_by_channel':interpolate_visible(inputs,meta)[2],
        'public_model_output_coordinates':'absolute_scaled_anchor_already_added',
        'raw_center_added_once':True}


def conversion_smoke(torch,np):
    """Synthetic nonzero-anchor oracle; catches extra anchor/center additions."""
    import array
    from multistation_dataset import CHANNEL_CODES,ModelInputs
    from multistation_scaling import ChannelScaler,MultistationScaler
    from multistation_torch_data import collate_model_inputs
    from interpolation_anchored_models_v1 import visible_anchor,InterpolationAnchoredTCN
    parameters={c:ChannelScaler('identity',10.0*(i+1),float(i+2)) for i,c in enumerate(CHANNEL_CODES)}
    scaler=MultistationScaler('synthetic_only',CHANNEL_CODES,parameters,'synthetic')
    values=array.array('d',[parameters[c].center+parameters[c].scale*(7+2*i) for t in range(3) for i,c in enumerate(CHANNEL_CODES)])
    visible=bytearray([1]*15);artificial=bytearray(15)
    for index in (5,7):values[index]=float('nan');visible[index]=0;artificial[index]=1
    inputs=ModelInputs((3,5),CHANNEL_CODES,values,visible,artificial,bytearray(15),bytearray(15))
    meta={'station_id':'SYNTHETIC','example_id':'synthetic_conversion_only','development_fold_id':'synthetic_fold',
        'window_steps':3,'window_start_utc':'2020-01-01T00:00:00Z','mask_start_utc':'2020-01-01T00:15:00Z',
        'masked_steps_per_channel':1,'parameter_codes':['00300','00010']}
    condition=collate_model_inputs([inputs],scaler)
    class Oracle:
        anchor_policy_sha256=ANCHOR_POLICY_SHA256
        def sample(self,condition,**kwargs):
            if kwargs['num_samples']!=100 or kwargs['sample_chunk_size']!=8:raise AssertionError('Draw budget changed')
            anchor=visible_anchor(condition).values.unsqueeze(1)
            return (anchor+torch.arange(100,dtype=condition.dtype).reshape(1,100,1,1))*condition[:,10:15].unsqueeze(1)
        def __call__(self,condition):return visible_anchor(condition).values+.25*condition[:,10:15]
    oracle=Oracle()
    for kind in MODELS:
        oracle.semantic_model_id=MODEL_IDS[kind]
        rows,details=predict_case(torch,np,oracle,kind,condition,scaler,meta,inputs)
        if [row[3] for row in rows]!=['00010','00300']:raise AssertionError('Output channel order differs')
        for row,center,scale,anchor in zip(rows,(10.,30.),(2.,4.),(7.,11.)):
            expected=[center+scale*(anchor+99*p) for p in (.05,.25,.5,.75,.95)] if kind=='anchor_v' else [center+scale*(anchor+.25)]
            if not all(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12) for a,b in zip(row[4:],expected)):
                raise AssertionError('Synthetic absolute physical prediction added anchor or center incorrectly')
        if details['anchor_usage']['median_fallback_draws']!=0:raise AssertionError('Unexpected synthetic fallback')
    point=InterpolationAnchoredTCN(base_channels=8,groups=2,dilations=(1,))
    with torch.no_grad():
        for p in point.parameters():p.zero_()
    rows,_=predict_case(torch,np,point,'anchor_tcn',condition,scaler,meta,inputs)
    if [r[4] for r in rows]!=[24.,74.]:raise AssertionError('Zero-residual actual point model did not recover physical anchor')
    return True


def run(root,payload,output_dir,*,preflight_only=False):
    root,payload,output_dir=Path(root).resolve(),Path(payload).resolve(),Path(output_dir).resolve()
    print('Checking frozen pilot, completed training identity and fixed 630-mask selection...',flush=True)
    protocol,pilot,training=static_preflight(root,payload)
    if preflight_only:
        return {'status':'passed_interpolation_anchor_prediction_static_preflight_v1_1','selected_example_count':630,
            'expected_terminal_checkpoint_byte_checks':10,'terminal_checkpoint_bytes_verified':0,
            'optimizer_steps':0,'heldout_targets_accessed':False,'validation_used':False,'final_test_used':False}
    import numpy as np
    import torch
    from multistation_dataset import MultistationMaskedDataset
    from multistation_torch_data import collate_model_inputs
    from train_interpolation_anchor_pilot_v1 import model_digest
    env={'python':platform.python_version(),'numpy':np.__version__,'torch':str(torch.__version__),'cuda':torch.version.cuda,
         'gpu_name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    if not env['python'].startswith('3.13.') or env['numpy']!='2.1.3' or env['torch'].split('+')[0]!='2.11.0' or env['gpu_name']!='Tesla T4':
        raise RuntimeError('Use existing Colab 2026.10/Python 3.13.x/NumPy 2.1.3/Torch 2.11.0/Tesla T4; do not pip-change Torch/CUDA')
    torch.set_num_threads(2);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    conversion_smoke(torch,np)
    training_run=output_dir/protocol['training_run_name']
    checkpoints=verified_terminals(torch,training_run,pilot,training,protocol)
    output=output_dir/('interpolation_anchor_predictions_v1_1_'+sha256(payload/PROTOCOL_REL)[:12])
    if output==training_run or root==output or root in output.parents or payload==output or payload in output.parents:
        raise ValueError('Generation output must be separate from sources and training run')
    identity={'contract_id':'interpolation_anchor_prediction_run_v1_1','generation_protocol_sha256':sha256(payload/PROTOCOL_REL),
        'payload_manifest_sha256':sha256(payload/'payload_manifest.json'),'training_report_sha256':protocol['training_report_sha256'],
        'training_identity_sha256':protocol['training_identity_sha256'],'environment':env,
        'anchor_policy_sha256':ANCHOR_POLICY_SHA256}
    identity_path=output/'identity.json'
    if identity_path.exists() and read_json(identity_path)!=identity:raise ValueError('Existing prediction run has another identity/environment')
    atomic_json(identity_path,identity);identity_sha=sha256(identity_path)
    print('All 10 new checkpoint bytes passed. Loading TRAIN; heldout loss/scoring APIs stay sealed throughout.',flush=True)
    base=MultistationMaskedDataset(root,'train')
    learned_completed,resumed_learned=0,0
    artifacts=[]
    deny=PermissionError('Target views are sealed during the entire prediction phase')
    with patch.object(MultistationMaskedDataset,'__getitem__',side_effect=deny),patch.object(base,'loss_targets_at',side_effect=deny),patch.object(DevelopmentView,'targets_after_predictions',side_effect=deny):
        for fold in pilot['folds']:
            spec=FoldSpec.from_plan(root,base,fold['fold_id'],plan_path=payload/PLAN_REL)
            fit,held=DevelopmentView(base,spec,'fit'),DevelopmentView(base,spec,'heldout')
            scaler=FoldScaler.from_report(payload/fold['scaler_report'],fit,pilot['scaler_candidate'],expected_sha256=fold['scaler_report_sha256'])
            selected=read_json(payload/fold['evaluation_selection'])
            metas=[]
            for chosen in selected['examples']:
                meta=held.metadata_at(chosen['view_index'])
                if any(meta[k]!=v for k,v in chosen.items() if k!='view_index'):raise ValueError('Fixed heldout selection identity differs')
                metas.append(meta)
            lookup={m['example_id']:e['view_index'] for m,e in zip(metas,selected['examples'])}
            for kind in MODELS:
                info=checkpoints[(spec.fold_id,kind)]
                folder=output/spec.fold_id/kind
                bindings={m['example_id']:case_binding(identity_sha,spec.fold_id,kind,m,info,fold['evaluation_selection_sha256'],fold['scaler_report_sha256']) for m in metas}
                model=None;fresh,resumed=0,0
                for position,meta in enumerate(metas):
                    case=folder/'cases'/safe_example_id(meta['example_id'])
                    binding=bindings[meta['example_id']]
                    marker=verify_case(case,binding,meta,kind)
                    if marker is not None:resumed+=1
                    else:
                        if (output/'completion.json').exists():raise ValueError('A completed run is missing a case marker; restore its artifacts instead of regenerating it')
                        inputs=held.model_inputs_at(lookup[meta['example_id']])
                        target_layout(meta,inputs)
                        if model is None:model=load_model(torch,pilot,kind,info)
                        condition=collate_model_inputs([inputs],scaler).to('cuda:0')
                        if not torch.isfinite(condition).all() or not torch.all(condition[:,:5][condition[:,5:10]==0]==0):
                            raise AssertionError('Invalid target-free model condition')
                        rows,details=predict_case(torch,np,model,kind,condition,scaler,meta,inputs)
                        del condition
                        write_case(case,binding,meta,kind,rows,details)
                        fresh+=1
                        del inputs,rows
                    if (position+1)%5==0 or position+1==len(metas):
                        print(f'{spec.fold_id} / {kind}: {position+1}/{len(metas)} saved (resumed {resumed}); targets sealed.',flush=True)
                if model is not None:
                    if model_digest(model)!=info['model_state_sha256']:raise AssertionError('Inference changed model state')
                    del model;torch.cuda.empty_cache()
                manifest=assemble(folder,metas,kind,bindings,view_identity_sha=held.identity_sha256,identity_sha=identity_sha,
                    selection_sha=fold['evaluation_selection_sha256'],checkpoint=info)
                artifacts.append({'fold_id':spec.fold_id,'model':kind,'prediction_manifest':str((folder/'prediction_manifest.json').relative_to(output)).replace('\\','/'),
                    'prediction_manifest_sha256':sha256(folder/'prediction_manifest.json'),'prediction_csv_sha256':manifest['prediction_csv_sha256'],
                    'prediction_row_count':manifest['prediction_row_count'],'available_row_count':manifest['csv_checks']['available_row_count'],
                    'example_count':len(metas),'resumed_case_count':resumed,'fresh_case_count':fresh})
                learned_completed+=len(metas);resumed_learned+=resumed
    # Recheck immutable checkpoints after generation; do not open any targets.
    for info in checkpoints.values():
        if sha256(Path(info['path']))!=info['checkpoint_sha256']:raise ValueError('Checkpoint bytes changed during generation')
    if learned_completed!=1260 or len(artifacts)!=10 or sum(a['prediction_row_count'] for a in artifacts)!=protocol['learned_prediction_rows_expected']:
        raise ValueError('Incomplete global prediction grid')
    completion={'contract_id':'interpolation_anchor_all_predictions_v1_1','status':'completed_all_target_free_predictions',
        'identity_sha256':identity_sha,'training_report_sha256':protocol['training_report_sha256'],
        'terminal_checkpoint_byte_checks':10,
        'artifacts':[{k:v for k,v in a.items() if k not in ('resumed_case_count','fresh_case_count')} for a in artifacts],
        'heldout_targets_accessed':False}
    report={'status':'completed_interpolation_anchor_target_free_predictions_v1_1','identity_sha256':identity_sha,
        'generation_protocol_sha256':sha256(payload/PROTOCOL_REL),'training_report_sha256':protocol['training_report_sha256'],
        'terminal_checkpoint_bytes_verified':10,'selected_example_count':630,'learned_prediction_case_count':learned_completed,
        'interpolation_case_count':0,'resumed_learned_case_count':resumed_learned,
        'resumed_interpolation_case_count':0,'retained_diffusion_draw_count':63000,
        'learned_prediction_row_count':sum(a['prediction_row_count'] for a in artifacts if a['model']!='interpolation'),
        'artifacts':artifacts,'environment':env,'anchor_policy_sha256':ANCHOR_POLICY_SHA256,
        'old_absolute_or_interpolation_predictions_regenerated':False,
        'optimizer_steps':0,'model_weights_updated':False,'raw_draws_saved':False,'heldout_targets_accessed':False,
        'conversion_smoke_passed':True,'validation_used':False,'final_test_used':False,'candidate_quality_evaluated':False,'report':str(output/'report.json')}
    return commit_completed_run(output,completion,report)
