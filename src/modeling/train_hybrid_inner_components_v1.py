"""Fresh FIT3 components for nested hybrid development; no heldout inference."""
import argparse,json,math,platform,statistics,time
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from station_holdout_development_v1 import read_json,sha256,digest_json,atomic_json
from hybrid_nested_data_v1 import Fit3Scaler,PLAN_REL,nested_pools,fit3_schedule
from prepare_hybrid_nested_development_v1 import source_identity,metadata_plan
from hybrid_inner_components_contract_v1 import (
    PROTOCOL_REL,PREP_REL,MODELS,COUNTERS,binding_for,validate_checkpoint,Fit3TargetGate,boundary_prefix)

def preflight(root,payload):
    root,payload=Path(root),Path(payload);p=read_json(payload/PROTOCOL_REL)
    if p['protocol_id']!='hybrid_inner_components_v1' or p['status']!='frozen_for_fit3_training_only' or p['candidate_models']!=list(MODELS):
        raise ValueError('Inner model training protocol differs')
    for key in ('heldout_inference_permitted','heldout_targets_permitted','hybrid_weights_fitted','validation_used','final_test_access_permitted','warm_start_permitted'):
        if p[key]:raise ValueError('Inner training access scope differs')
    for name,expected in p['frozen_dependency_sha256'].items():
        if sha256(root/name)!=expected:raise ValueError('Original frozen dependency differs: '+name)
    for name,expected in p['payload_dependency_sha256'].items():
        if sha256(payload/name)!=expected:raise ValueError('Inner training payload differs: '+name)
    if source_identity(root)!=p['source_identity']:raise ValueError('Inner source manifest differs')
    pools,assignments,selections,excluded=metadata_plan(root,payload)
    if assignments!=p['nested_assignments'] or sorted(pools)!=[e['pool_id'] for e in p['pools']]:raise ValueError('Inner station partitions differ')
    if p['training']['optimizer_steps_per_model_per_pool']!=2000 or p['training']['planned_total_retained_optimizer_steps']!=80000:
        raise ValueError('Inner model budget differs')
    for entry in p['pools']:
        view=pools[entry['pool_id']]
        if entry['fit_view_identity']!=view.identity() or entry['fit_view_identity_sha256']!=view.identity_sha256:
            raise ValueError('Inner FIT3 view differs')
        if sha256(payload/entry['scaler_report'])!=entry['scaler_sha256'] or sha256(payload/entry['schedule'])!=entry['schedule_sha256']:
            raise ValueError('Inner scaler/schedule bytes differ')
        if read_json(payload/entry['schedule'])!=fit3_schedule(view,seed=entry['schedule_seed']):raise ValueError('Inner schedule differs')
    return p,pools

def make_model(torch,p,kind,device):
    from interpolation_anchored_models_v1 import InterpolationAnchoredTCN,InterpolationAnchoredVDiffusion
    from multistation_control_tcn import MaskConditionedResidualDilatedTCN
    from multistation_parameterized_diffusion_v1 import ParameterizedDiffusion
    if kind not in MODELS:raise ValueError('Unknown inner model')
    b,d=p['backbone'],p['diffusion'];common={'base_channels':b['base_channels'],'groups':b['groups'],'dilations':tuple(b['dilations'])}
    if kind.endswith('_tcn'):
        model=(InterpolationAnchoredTCN if kind=='anchor_tcn' else MaskConditionedResidualDilatedTCN)(**common)
    else:
        extra={'diffusion_steps':d['steps'],'beta_start':d['beta_start'],'beta_end':d['beta_end'],
            'timestep_embedding_dim':b['diffusion_timestep_embedding_dim']}
        model=InterpolationAnchoredVDiffusion(**common,**extra) if kind=='anchor_v' else ParameterizedDiffusion(prediction_type='v',**common,**extra)
    return model.to(device)

def summarize(saved,path,resumed):
    names=('pool_id','model','step','initial_state_sha256','model_state_sha256','seen_station_counts',
        'visible_boundary_usage','loss_trace','first_step_measurements','elapsed_training_seconds','excluded_station_target_views_opened')
    return {**{k:saved[k] for k in names},'status':'completed_fixed_fit3_budget_only',
        'resumed_from_step':resumed,'checkpoint':str(path),'checkpoint_sha256':sha256(path)}

def train_one(torch,view,scaler,batches,prefix,entry,p,protocol_sha,identity_sha,output):
    from multistation_dataset import MaskedExample
    from multistation_torch_data import collate_masked_examples,masked_huber_loss
    from interpolation_anchored_models_v1 import visible_anchor
    from train_interpolation_anchor_pilot_v1 import model_digest
    from station_holdout_pilot_contract_v1 import verified_checkpoint_marker
    device=torch.device('cuda:0');kind=entry['model'];settings=p['training'];total=2000
    binding=binding_for(protocol_sha,identity_sha,view,kind,entry)
    folder=Path(output)/view.pool_id/kind;folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(entry['initialization_seed']);torch.cuda.manual_seed_all(entry['initialization_seed'])
    model=make_model(torch,p,kind,device);initial=model_digest(model)
    marker=verified_checkpoint_marker(folder,binding);saved=None
    if marker is None and (Path(output)/'report.json').exists():raise ValueError('Completed inner run is missing a committed checkpoint')
    if marker:
        path=folder/marker['checkpoint_file'];saved=torch.load(path,map_location='cpu',weights_only=True)
        validate_checkpoint(saved,binding,batches=batches,prefix=prefix)
        if saved['step']!=marker['step'] or model_digest(saved['model_state_dict'])!=saved['model_state_sha256'] or saved['initial_state_sha256']!=initial:
            raise ValueError('Inner checkpoint state/seed/step differs')
        if not all(torch.isfinite(v).all() for v in saved['model_state_dict'].values()):raise ValueError('Nonfinite inner checkpoint')
        if saved['step']==total:
            result=summarize(saved,path,total);del model,saved;torch.cuda.empty_cache()
            print(f'{view.pool_id} / {kind}: terminal checkpoint verified; reused.',flush=True);return result
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings['learning_rate'],weight_decay=settings['weight_decay'],
        betas=tuple(settings['betas']),eps=settings['epsilon'],foreach=False)
    noise=torch.Generator(device=device).manual_seed(entry['noise_seed']) if kind.endswith('_v') else None
    completed=0;elapsed=0.;counts=Counter();trace=[];pending=[];measurements=[]
    if saved:
        model.load_state_dict(saved['model_state_dict']);optimizer.load_state_dict(saved['optimizer_state_dict'])
        torch.set_rng_state(saved['torch_rng_state']);torch.cuda.set_rng_state_all(saved['cuda_rng_state_all'])
        if noise is not None:noise.set_state(saved['noise_generator_state'])
        completed=saved['step'];elapsed=saved['elapsed_training_seconds'];counts=Counter(saved['seen_station_counts'])
        trace=saved['loss_trace'];pending=[tuple(r) for r in saved['pending_loss_records']];measurements=saved['first_step_measurements']
        print(f'{view.pool_id} / {kind}: resuming {completed}/{total}.',flush=True)
    resumed=completed;del saved;started=time.perf_counter();model.train()
    for position in range(completed,total):
        record=batches[position];examples=[]
        for item in record['examples']:
            meta=view.metadata_at(item['view_index'])
            if any(meta[k]!=item[k] for k in ('station_id','example_id','source_dataset_index')):raise ValueError('Inner batch source differs')
            targets,loss_mask=view.base.loss_targets_at(item['source_dataset_index'])
            examples.append(MaskedExample(meta,view.model_inputs_at(item['view_index']),targets,loss_mask));counts[meta['station_id']]+=1
        batch=collate_masked_examples(examples,scaler,expected_window_family=record['window_family'])
        condition=batch.model_inputs.to(device);target=batch.loss_targets_scaled.to(device);mask=batch.loss_mask.to(device)
        if not torch.equal(condition[:,10:15],mask) or not torch.all(condition[:,:5][condition[:,5:10]==0]==0):
            raise AssertionError('Inner condition/blackout separation failed')
        measure=position<3
        if measure:torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();measure_start=time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        anchor=visible_anchor(condition)
        observed=anchor.counts();expected={key:prefix[position+1][key]-prefix[position][key] for key in COUNTERS}
        if observed!=expected:raise AssertionError('Inner visible boundaries differ from independent eligible flags')
        del anchor
        if kind.endswith('_tcn'):loss=masked_huber_loss(model(condition),target,mask)
        else:loss=model.training_loss(condition,target,mask,generator=noise)
        if not torch.isfinite(loss):raise ValueError('Nonfinite inner training loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),settings['gradient_clip_global_norm'],error_if_nonfinite=True)
        optimizer.step();value=float(loss.detach().cpu());pending.append((record['window_family'],value));step=position+1
        if torch.cuda.max_memory_allocated()>settings['technical_stop_peak_allocated_bytes']:raise RuntimeError('Inner training exceeded fixed allocator cap')
        if measure:
            torch.cuda.synchronize();measurements.append({'step':step,'family':record['window_family'],
                'optimizer_inclusive_compute_seconds':time.perf_counter()-measure_start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                'optimizer_state_tensor_bytes':sum(v.numel()*v.element_size() for state in optimizer.state.values() for v in state.values() if torch.is_tensor(v))})
        if step%settings['log_interval']==0:
            trace.append({'step':step,'mean_native_training_loss':statistics.fmean(v for f,v in pending),
                'native_training_loss_by_family':{f:statistics.fmean(v for family,v in pending if family==f) for f in ('short','medium','long') if any(family==f for family,v in pending)},
                'losses_across_objectives_comparable':False});pending.clear()
            print(f'{view.pool_id} / {kind}: {step}/{total}; inner/outer heldout targets sealed.',flush=True)
        del examples,batch,condition,target,mask,loss
        if step%settings['checkpoint_interval']==0 or step==total:
            state={k:v.detach().cpu() for k,v in model.state_dict().items()}
            if not all(torch.isfinite(v).all() for v in state.values()):raise ValueError('Nonfinite inner state')
            checkpoint={**binding,'step':step,'initial_state_sha256':initial,'model_state_dict':state,
                'model_state_sha256':model_digest(state),'optimizer_state_dict':optimizer.state_dict(),
                'torch_rng_state':torch.get_rng_state(),'cuda_rng_state_all':torch.cuda.get_rng_state_all(),
                'noise_generator_state':noise.get_state() if noise is not None else None,'seen_station_counts':dict(counts),
                'visible_boundary_usage':prefix[step],'loss_trace':trace,'pending_loss_records':pending,
                'first_step_measurements':measurements,'elapsed_training_seconds':elapsed+time.perf_counter()-started,
                'excluded_station_target_views_opened':0}
            validate_checkpoint(checkpoint,binding,batches=batches,prefix=prefix)
            path=folder/f'checkpoint_{step:07d}.pt';temporary=path.with_suffix('.pt.tmp');torch.save(checkpoint,temporary);temporary.replace(path)
            atomic_json(folder/'latest.json',{'binding_sha256':digest_json(binding),'step':step,'checkpoint_file':path.name,
                'checkpoint_sha256':sha256(path),'model_state_sha256':checkpoint['model_state_sha256']})
            if step==total:result=summarize(checkpoint,path,resumed)
            del checkpoint,state
    del model,optimizer,noise;torch.cuda.empty_cache();return result

def runtime_checks(torch):
    from interpolation_anchor_runtime_checks_v1 import run_checks
    from train_interpolation_anchor_pilot_v1 import checkpoint_codec_smoke,model_digest
    device=torch.device('cuda:0');checks=run_checks(torch,device);checkpoint_codec_smoke(torch)
    small={'backbone':{'base_channels':8,'groups':2,'dilations':[1],'diffusion_timestep_embedding_dim':16},
        'diffusion':{'steps':4,'beta_start':.0001,'beta_end':.5}}
    condition=torch.zeros(2,25,12,device=device);condition[:,5:10]=1;condition[:,5:10,4:7]=0;condition[:,10:15,4:7]=1
    condition[:,:5]=condition[:,5:10]*.3;mask=condition[:,10:15];target=.6*mask
    from multistation_torch_data import masked_huber_loss
    initial={}
    for kind in MODELS:
        torch.manual_seed(91);model=make_model(torch,small,kind,device);initial[kind]=model_digest(model)
        model.zero_grad(set_to_none=True)
        loss=masked_huber_loss(model(condition),target,mask) if kind.endswith('_tcn') else model.training_loss(condition,target,mask,generator=torch.Generator(device=device).manual_seed(92))
        loss.backward()
        if not torch.isfinite(loss) or not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):raise AssertionError('Inner factory branch backward failed')
        del model,loss
    if initial['anchor_v']!=initial['absolute_v'] or initial['anchor_tcn']!=initial['absolute_tcn']:raise AssertionError('Inner fresh paired initialization differs')
    torch.cuda.empty_cache()
    return {'status':'passed_hybrid_inner_components_runtime_v1','anchor_contracts':checks,
        'all_four_factory_backward_paths_checked':True,'paired_initialization_checked':True,'checkpoint_resume_codec_passed':True,
        'synthetic_cpu_codec_optimizer_steps':3,'real_data_optimizer_steps':0,'synthetic_cases_only':True}

def run(root,payload,output_dir,*,preflight_only=False):
    root,payload=Path(root).resolve(),Path(payload).resolve();p,metadata_pools=preflight(root,payload)
    if preflight_only:return {'status':'passed_hybrid_inner_components_preflight_v1','pool_count':10,'model_count':40,'planned_optimizer_steps':80000,'optimizer_steps_executed':0,'validation_used':False,'final_test_used':False}
    import numpy as np
    import torch
    from multistation_dataset import MultistationMaskedDataset
    environment={'python':platform.python_version(),'numpy':np.__version__,'torch':str(torch.__version__),'cuda':torch.version.cuda,
        'gpu_name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    if not environment['python'].startswith('3.13.') or environment['numpy']!='2.1.3' or environment['torch'].split('+')[0]!='2.11.0' or environment['gpu_name']!='Tesla T4':
        raise RuntimeError('Use existing Colab 2026.10 / Python3.13.x / NumPy2.1.3 / Torch2.11.0 / TeslaT4; do not pip-change Torch/CUDA')
    torch.set_num_threads(2);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    print('Checking synthetic four-component backward, anchor coordinates and checkpoint resume...',flush=True)
    runtime=runtime_checks(torch);protocol_sha=sha256(payload/PROTOCOL_REL)
    output=Path(output_dir).resolve()/('hybrid_inner_components_v1_'+protocol_sha[:12])
    if root==output or root in output.parents or payload==output or payload in output.parents:raise ValueError('Inner training output must be separate')
    identity={'contract_id':'hybrid_inner_components_training_run_v1','protocol_sha256':protocol_sha,
        'payload_manifest_sha256':sha256(payload/'payload_manifest.json'),'environment':environment}
    if (output/'identity.json').exists() and read_json(output/'identity.json')!=identity:raise ValueError('Inner run identity differs')
    atomic_json(output/'identity.json',identity);identity_sha=sha256(output/'identity.json')
    (output/'protocol.json').write_bytes((payload/PROTOCOL_REL).read_bytes());atomic_json(output/'runtime_contracts.json',runtime)
    print('Loading frozen TRAIN; training only each FIT3 allowlist, both excluded station targets sealed.',flush=True)
    base=MultistationMaskedDataset(root,'train');pools,assignments=nested_pools(base,read_json(payload/PLAN_REL),source_identity(root))
    if {k:v.identity_sha256 for k,v in pools.items()}!={k:v.identity_sha256 for k,v in metadata_pools.items()}:raise ValueError('Inner real/metadata loader identity differs')
    gate=Fit3TargetGate(base,base.loss_targets_at);results=[]
    with patch.object(base,'loss_targets_at',side_effect=gate),patch.object(MultistationMaskedDataset,'__getitem__',side_effect=PermissionError('Full dataset examples forbidden; use FIT3-gated targets')):
        for entry in p['pools']:
            view=pools[entry['pool_id']];scaler=Fit3Scaler.from_report(payload/entry['scaler_report'],view,entry['scaler_sha256'])
            batches=read_json(payload/entry['schedule'])['batches'];prefix=boundary_prefix(view,batches);gate.select(view)
            for kind in MODELS:
                result=train_one(torch,view,scaler,batches,prefix,{**entry,'model':kind},p,protocol_sha,identity_sha,output)
                paired='anchor_v' if kind=='absolute_v' else 'anchor_tcn' if kind=='absolute_tcn' else None
                if paired and result['initial_state_sha256']!=next(r['initial_state_sha256'] for r in results if r['pool_id']==view.pool_id and r['model']==paired):raise ValueError('Actual fresh paired initial state differs')
                results.append(result);atomic_json(output/'progress.json',{'protocol_sha256':protocol_sha,'completed_models':results,
                    'excluded_station_targets_accessed':False,'heldout_inference_performed':False,'validation_used':False,'final_test_used':False})
            gate.seal()
    report={'status':'completed_hybrid_inner_components_training_v1','protocol_sha256':protocol_sha,'identity_sha256':identity_sha,
        'environment':environment,'runtime_contracts':runtime,'unique_fit3_pool_count':10,'nested_assignment_count':20,
        'completed_model_count':len(results),'optimizer_steps_per_model_per_pool':2000,
        'total_retained_optimizer_steps':sum(r['step'] for r in results),'records':results,
        'old_checkpoint_loaded':False,'excluded_station_targets_accessed':False,'heldout_inference_performed':False,
        'hybrid_weights_fitted':False,'calibration_fitted':False,'candidate_quality_evaluated':False,'final_model_selected':False,
        'validation_used':False,'final_test_used':False,'report':str(output/'report.json')}
    if (output/'report.json').exists():
        old=read_json(output/'report.json')
        omit=lambda r:{k:v for k,v in r.items() if k!='resumed_from_step'}
        if old['identity_sha256']!=identity_sha or old['protocol_sha256']!=protocol_sha or [omit(r) for r in old['records']]!=[omit(r) for r in results]:
            raise ValueError('Completed inner training report/checkpoints differ')
        return old
    atomic_json(output/'report.json',report);return report

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--root',type=Path,required=True);a.add_argument('--payload-root',type=Path,required=True);a.add_argument('--output-dir',type=Path,required=True);a.add_argument('--preflight-only',action='store_true');args=a.parse_args()
    print(json.dumps(run(args.root,args.payload_root,args.output_dir,preflight_only=args.preflight_only),indent=2))
