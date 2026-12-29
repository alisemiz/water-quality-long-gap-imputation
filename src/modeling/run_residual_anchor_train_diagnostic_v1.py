"""Four frozen models plus two anchors on 30 scheduled FIT cases, zero training."""
import csv,hashlib,json,math,platform,zipfile
from pathlib import Path
from unittest.mock import patch
from station_holdout_development_v1 import (
    PLAN_REL,DevelopmentView,FoldScaler,FoldSpec,atomic_json,read_json,sha256)
from station_holdout_prediction_artifacts_v1 import target_layout,interpolate_visible,linear_quantile
from residual_anchor_diagnostic_contract_v1 import (
    PROTOCOL_REL,DRAFT_REL,SELECTION_REL,MODELS,QUANTILES,BASELINE,static_preflight,fixed_contexts,
    seed,folder_for,binding_for,verify_artifact,commit_artifact,seal_predictions,FitTargetGuard,score_series,
    training_residual_float32)

OUTPUT_FILES=('identity.json','protocol.json','prediction_completion.json','summary.json',
              'example_method_scores.csv','cell_trace.csv')

def verify_terminals(torch,payload,runs_dir,pilot,protocol):
    from station_holdout_pilot_contract_v1 import (
        checkpoint_binding as old_binding,validate_checkpoint_metadata as old_validate,verified_checkpoint_marker)
    from interpolation_anchor_pilot_contract_v1 import (
        checkpoint_binding as new_binding,validate_checkpoint_metadata as new_validate)
    from train_interpolation_anchor_pilot_v1 import model_digest
    verified={}
    for family in ('absolute','anchor'):
        ref=protocol['training_references'][family]
        report=read_json(Path(payload)/ref['report'])
        run=Path(runs_dir)/ref['run_name']
        if sha256(run/'report.json')!=ref['report_sha256'] or sha256(run/'identity.json')!=ref['identity_sha256']:
            raise ValueError('Drive training identity/report differs: '+family)
        for fold in pilot['folds']:
            spec=FoldSpec(**{**fold['fold_identity'],'fit_station_ids':tuple(fold['fold_identity']['fit_station_ids'])})
            pairs=(('absolute_v','v'),('absolute_tcn','deterministic_tcn')) if family=='absolute' else (('anchor_v','anchor_v'),('anchor_tcn','anchor_tcn'))
            for label,kind in pairs:
                record=next(r for r in report['records'] if (r['fold_id'],r['model'])==(spec.fold_id,kind))
                bind=(old_binding if family=='absolute' else new_binding)(
                    ref['protocol_sha256'],ref['identity_sha256'],spec,kind,fold['fit_schedule_sha256'],fold['scaler_report_sha256'],2000)
                folder=run/spec.fold_id/kind;marker=verified_checkpoint_marker(folder,bind)
                if marker is None or marker['step']!=2000 or marker['checkpoint_file']!='checkpoint_0002000.pt' or marker['checkpoint_sha256']!=record['checkpoint_sha256']:
                    raise ValueError('Expected diagnostic terminal checkpoint is missing/different')
                path=folder/marker['checkpoint_file'];saved=torch.load(path,map_location='cpu',weights_only=True)
                (old_validate if family=='absolute' else new_validate)(saved,bind)
                fields=['initial_state_sha256','model_state_sha256','seen_station_counts','loss_trace','first_step_measurements']
                if family=='anchor':fields+=['anchor_usage','semantic_model_id','anchor_policy_sha256']
                if any(saved[k]!=record[k] for k in fields) or saved['step']!=2000 or model_digest(saved['model_state_dict'])!=record['model_state_sha256']:
                    raise ValueError('Terminal diagnostic checkpoint metadata/state differs')
                if not all(torch.isfinite(t).all() for t in saved['model_state_dict'].values()):raise ValueError('Nonfinite checkpoint')
                verified[(spec.fold_id,label)]={**record,'path':str(path),'source_model_kind':kind}
                del saved
                print(f'Verified diagnostic terminal {len(verified)}/20: {spec.fold_id} / {label}.',flush=True)
    if len(verified)!=20:raise ValueError('All 20 used checkpoint files must pass')
    return verified

def load_model(torch,pilot,label,info):
    if label.startswith('anchor_'):
        from generate_interpolation_anchor_predictions_v1_1 import load_model as load
    else:
        from generate_station_holdout_predictions_v1 import load_model as load
    return load(torch,pilot,info['source_model_kind'],info)

def baseline_body(torch,np,condition,inputs,meta,scaler,binding):
    from interpolation_anchored_models_v1 import visible_anchor
    from profile_station_holdout_candidates_v1 import tensor_digest
    code=meta['parameter_codes'][0];parameter=scaler.parameters_by_channel[code]
    if parameter.transform!='identity' or parameter.scale<=0:raise ValueError('Diagnostic requires frozen identity robust-IQR scaler')
    layout,linear,boundaries=interpolate_visible(inputs,meta)
    indices=np.asarray([i for key,i in layout],dtype=np.int64)
    anchor=visible_anchor(condition)
    scaled=anchor.values[0].detach().cpu().numpy().T.reshape(-1)[indices].astype(np.float64)
    raw=parameter.center+parameter.scale*scaled
    available=all(v is not None for v in linear)
    if not available and any(v is not None for v in linear):raise ValueError('Partial interpolation support in a single channel')
    discrepancy=max(abs(float(a)-b)/parameter.scale for a,b in zip(raw,linear)) if available else None
    return {'binding':binding,'kind':BASELINE,'target_views_opened':0,
        'output_coordinates':'visible_anchor_scaled_and_physical',
        'columns':{'anchor_scaled':scaled.tolist(),'anchor_raw':raw.tolist(),'interpolation_raw':linear},
        'details':{'condition_sha256':tensor_digest(condition),'anchor_tensor_sha256':tensor_digest(anchor.values),
            'center':parameter.center,'scale':parameter.scale,'boundaries':boundaries,'anchor_usage':anchor.counts(),
            'interpolation_available':available,'anchor_vs_raw_interpolation_max_scaled_difference':discrepancy}}

def predict_body(torch,np,model,label,condition,inputs,meta,scaler,baseline,binding):
    from interpolation_anchored_models_v1 import visible_anchor
    from multistation_parameterized_diffusion_v1 import ParameterizedDiffusion
    from interpolation_anchor_pilot_contract_v1 import MODEL_IDS
    from profile_station_holdout_candidates_v1 import tensor_digest
    if label not in MODELS:raise ValueError('Unknown diagnostic model')
    if tensor_digest(condition)!=baseline['details']['condition_sha256']:raise ValueError('Model and anchor conditions differ')
    if label.startswith('anchor_'):
        if getattr(model,'semantic_model_id',None)!=MODEL_IDS[label]:raise ValueError('Wrong anchored model semantic ID')
    elif hasattr(model,'anchor_policy_sha256'):raise ValueError('Absolute model may not silently use anchored coordinates')
    code=meta['parameter_codes'][0];param=scaler.parameters_by_channel[code]
    layout=target_layout(meta,inputs);indices=np.asarray([i for key,i in layout],dtype=np.int64)
    details={'condition_sha256':tensor_digest(condition),'raw_draws_saved':False,
             'sampling_seed':seed(meta['development_fold_id'],meta['example_id']) if label.endswith('_v') else None}
    columns={}
    with torch.no_grad():
        if label.endswith('_v'):
            generator=torch.Generator(device=condition.device).manual_seed(details['sampling_seed'])
            native=None
            if label=='anchor_v':
                # Invoke the immutable residual sampler; apply its public decoder once.
                # This saves true native residual quantiles without subtracting after f32 rounding.
                native=ParameterizedDiffusion.sample(model,condition,num_samples=100,sample_chunk_size=8,generator=generator)
                anchor=visible_anchor(condition)
                if tensor_digest(anchor.values)!=baseline['details']['anchor_tensor_sha256']:raise ValueError('Anchor changed before sampling')
                absolute=native+anchor.values.unsqueeze(1)
            else:
                absolute=model.sample(condition,num_samples=100,sample_chunk_size=8,generator=generator)
            mask=condition[:,10:15].bool().unsqueeze(1).expand_as(absolute)
            if tuple(absolute.shape)!=(1,100,5,inputs.shape[0]) or not torch.all(absolute.masked_select(~mask)==0):
                raise ValueError('Diagnostic sample mask/layout differs')
            scaled=absolute[0].detach().cpu().numpy().transpose(0,2,1).reshape(100,-1)[:,indices].astype(np.float64)
            raw=param.center+param.scale*scaled
            if not np.isfinite(raw).all():raise ValueError('Nonfinite diagnostic physical sample')
            q=np.quantile(raw,[.05,.25,.5,.75,.95],axis=0,method='linear')
            for i,name in enumerate(QUANTILES):
                columns[name]=q[i].tolist()
                if not math.isclose(float(q[i,0]),linear_quantile(raw[:,0].tolist(),(.05,.25,.5,.75,.95)[i]),rel_tol=1e-12,abs_tol=1e-12):
                    raise ValueError('Diagnostic physical quantile oracle differs')
            details['raw_target_draws_sha256']=hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()
            details['samples_per_example']=100
            if native is not None:
                residual=native[0].detach().cpu().numpy().transpose(0,2,1).reshape(100,-1)[:,indices].astype(np.float64)
                rq=np.quantile(residual,[.05,.25,.5,.75,.95],axis=0,method='linear')
                for i,name in enumerate(QUANTILES):columns['native_residual_'+name]=rq[i].tolist()
                a=np.asarray(baseline['columns']['anchor_scaled'],dtype=np.float64)
                difference=float(np.max(np.abs((q-param.center)/param.scale-(rq+a[None,:]))))
                bound=8*np.finfo(np.float32).eps*(1+float(np.max(np.abs(residual)))+float(np.max(np.abs(a))))
                bound+=16*np.finfo(np.float64).eps*(1+abs(param.center/param.scale)+float(np.max(np.abs(scaled))))
                bound=float(bound)
                if difference>bound:raise ValueError('Native residual/absolute decode exceeds f32 rounding bound')
                details.update(native_residual_draws_sha256=hashlib.sha256(np.ascontiguousarray(residual).tobytes()).hexdigest(),
                    native_decode_max_scaled_quantile_difference=difference,native_decode_rounding_bound=bound,
                    native_state_coordinates='residual_scaled',anchor_added_once=True)
        else:
            prediction=model(condition)
            if tuple(prediction.shape)!=(1,5,inputs.shape[0]) or not torch.isfinite(prediction).all():raise ValueError('Invalid diagnostic point prediction')
            scaled=prediction[0].detach().cpu().numpy().T.reshape(1,-1)[:,indices].astype(np.float64)
            columns['point']=(param.center+param.scale*scaled[0]).tolist()
            details['samples_per_example']=None
    # Use one actual cell to independently check the fold inverse implementation.
    from multistation_dataset import CHANNEL_CODES
    c=CHANNEL_CODES.index(code);small=[0.0]*5;small[c]=float(scaled[0,0]);include=[0]*5;include[c]=1
    checked=scaler.inverse_predictions(small,CHANNEL_CODES,include_mask=include)[c]
    if not math.isclose(checked,param.center+param.scale*float(scaled[0,0]),rel_tol=1e-12,abs_tol=1e-12):
        raise ValueError('Diagnostic physical inverse differs from scaler API')
    details['physical_inverse_checked']=True
    return {'binding':binding,'kind':label,'target_views_opened':0,'output_coordinates':'physical_absolute',
            'columns':columns,'details':details}

def runtime_checks(torch,np,device):
    """Exercise all new real prediction branches and residual/public sampler parity."""
    import array
    from multistation_dataset import ModelInputs,CHANNEL_CODES
    from multistation_scaling import ChannelScaler,MultistationScaler
    from multistation_torch_data import collate_model_inputs
    from interpolation_anchored_models_v1 import InterpolationAnchoredTCN,InterpolationAnchoredVDiffusion
    from multistation_control_tcn import MaskConditionedResidualDilatedTCN
    from multistation_parameterized_diffusion_v1 import ParameterizedDiffusion
    params={c:ChannelScaler('identity',10.0*(i+1),float(i+2)) for i,c in enumerate(CHANNEL_CODES)}
    scaler=MultistationScaler('synthetic_only',CHANNEL_CODES,params,'synthetic')
    values=array.array('d',[params[c].center+params[c].scale*(3+t) for t in range(8) for c in CHANNEL_CODES])
    visible=bytearray([1]*40);artificial=bytearray(40)
    for t in range(2,6):visible[t*5]=0;artificial[t*5]=1;values[t*5]=float('nan')
    inputs=ModelInputs((8,5),CHANNEL_CODES,values,visible,artificial,bytearray(40),bytearray(40))
    meta={'station_id':'SYNTHETIC','example_id':'synthetic','development_fold_id':'holdout_USGS-SYNTHETIC',
        'development_role':'development_fit','source_dataset_index':0,'window_steps':8,
        'window_start_utc':'2020-01-01T00:00:00Z','mask_start_utc':'2020-01-01T00:30:00Z',
        'masked_steps_per_channel':4,'parameter_codes':['00010']}
    condition=collate_model_inputs([inputs],scaler).to(device)
    base=baseline_body(torch,np,condition,inputs,meta,scaler,{'synthetic':True})
    if base['columns']['anchor_raw']!=[20.,22.,24.,26.]:raise AssertionError('Synthetic visible anchor shifted')
    common={'base_channels':8,'groups':2,'dilations':(1,)}
    diffusion={**common,'diffusion_steps':50,'beta_start':.0001,'beta_end':.5,'timestep_embedding_dim':8}
    torch.manual_seed(841)
    models={'anchor_v':InterpolationAnchoredVDiffusion(**diffusion),
        'absolute_v':ParameterizedDiffusion(prediction_type='v',**diffusion),
        'anchor_tcn':InterpolationAnchoredTCN(**common),'absolute_tcn':MaskConditionedResidualDilatedTCN(**common)}
    for label,model in models.items():
        model=model.to(device).eval()
        if label.endswith('tcn'):
            with torch.no_grad():
                for p in model.parameters():p.zero_()
        body=predict_body(torch,np,model,label,condition,inputs,meta,scaler,base,{'synthetic':True})
        if label=='anchor_tcn' and body['columns']['point']!=[20.,22.,24.,26.]:raise AssertionError('Residual point center/anchor duplicated')
        if label=='absolute_tcn' and body['columns']['point']!=[10.]*4:raise AssertionError('Absolute point got an anchor')
        if label=='anchor_v':
            draws=model.sample(condition,num_samples=100,sample_chunk_size=8,
                generator=torch.Generator(device=device).manual_seed(seed(meta['development_fold_id'],meta['example_id'])))
            public=draws[0,:,0,2:6].detach().cpu().numpy().astype(np.float64)*2+10
            q=np.quantile(public,[.05,.25,.5,.75,.95],axis=0,method='linear')
            for i,name in enumerate(QUANTILES):np.testing.assert_array_equal(q[i],np.asarray(body['columns'][name]))
    return {'status':'passed_residual_fit_diagnostic_runtime_v1','all_four_prediction_branches_checked':True,
        'true_native_residual_and_public_sampler_exact_physical_quantile_parity':True,
        'zero_weight_point_and_visible_anchor_physical_decode_checked':True,
        'synthetic_diffusion_draws':300,'real_data_optimizer_steps':0,'synthetic_optimizer_steps':0,
        'synthetic_targets_only':True}

def package_results(output,report):
    output=Path(output)
    if [a['path'] for a in report['output_artifacts']]!=list(OUTPUT_FILES):raise ValueError('Diagnostic ZIP allowlist differs')
    temporary=output/'results.zip.tmp'
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name in ('report.json',*OUTPUT_FILES):archive.write(output/name,arcname=name)
    temporary.replace(output/'results.zip')

def run(root,payload,output_dir,*,preflight_only=False):
    root,payload,runs=Path(root).resolve(),Path(payload).resolve(),Path(output_dir).resolve()
    print('Checking frozen TRAIN, fixed 30 FIT cases and both completed model lineages...',flush=True)
    protocol,pilot,draft=static_preflight(root,payload)
    if preflight_only:
        return {'status':'passed_residual_anchor_train_diagnostic_preflight_v1','selected_case_count':30,
            'unique_train_target_view_count':protocol['unique_train_target_view_count'],'optimizer_steps':0,
            'train_targets_accessed':False,'development_heldout_used':False,'validation_used':False,'final_test_used':False}
    import torch,numpy as np
    from multistation_dataset import MultistationMaskedDataset
    from multistation_torch_data import collate_model_inputs
    from train_interpolation_anchor_pilot_v1 import model_digest
    env={'python':platform.python_version(),'numpy':np.__version__,'torch':str(torch.__version__),
         'cuda':torch.version.cuda,'gpu_name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    if not env['python'].startswith('3.13.') or env['numpy']!='2.1.3' or env['torch'].split('+')[0]!='2.11.0' or env['gpu_name']!='Tesla T4':
        raise RuntimeError('Use existing Colab 2026.10/Python 3.13.x/NumPy 2.1.3/Torch 2.11.0/Tesla T4; do not pip-change Torch/CUDA')
    torch.set_num_threads(2);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    print('Checking synthetic native residual/public sampler and all four physical output paths...',flush=True)
    smoke=runtime_checks(torch,np,torch.device('cuda:0'))
    checkpoints=verify_terminals(torch,payload,runs,pilot,protocol)
    protocol_sha=sha256(payload/PROTOCOL_REL)
    output=runs/('residual_anchor_train_diagnostic_v1_'+protocol_sha[:12])
    if root==output or root in output.parents or payload==output or payload in output.parents:raise ValueError('Diagnostic output must be separate')
    identity={'contract_id':'residual_anchor_train_diagnostic_run_v1','protocol_sha256':protocol_sha,
        'payload_manifest_sha256':sha256(payload/'payload_manifest.json'),'selection_sha256':sha256(payload/SELECTION_REL),
        'environment':env}
    if (output/'identity.json').exists() and read_json(output/'identity.json')!=identity:raise ValueError('Diagnostic run identity differs')
    atomic_json(output/'identity.json',identity);identity_sha=sha256(output/'identity.json')
    base=MultistationMaskedDataset(root,'train')
    contexts,views=fixed_contexts(root,payload,pilot,draft,base)
    allowed={c['meta']['source_dataset_index'] for c in contexts};guard=FitTargetGuard(base.loss_targets_at,allowed)
    bindings={};resumed=0;fresh=0;fresh_draws=0
    with patch.object(MultistationMaskedDataset,'__getitem__',side_effect=PermissionError('Full examples blocked')), \
         patch.object(DevelopmentView,'__getitem__',side_effect=PermissionError('Full FIT examples blocked')), \
         patch.object(DevelopmentView,'targets_after_predictions',side_effect=PermissionError('Heldout receipt access blocked')), \
         patch.object(base,'loss_targets_at',side_effect=guard):
        for fold in pilot['folds']:
            fit=views[fold['fold_id']]
            scaler=FoldScaler.from_report(payload/fold['scaler_report'],fit,pilot['scaler_candidate'],expected_sha256=fold['scaler_report_sha256'])
            selected=[c for c in contexts if c['fold']['fold_id']==fold['fold_id']]
            for kind in (BASELINE,*MODELS):
                model=None
                for context in selected:
                    meta=context['meta'];info=checkpoints.get((fold['fold_id'],kind),{})
                    binding=binding_for(identity_sha,protocol_sha,meta,kind,info)
                    bindings[(fold['fold_id'],meta['example_id'],kind)]=binding
                    folder=folder_for(output,meta,kind);body=verify_artifact(folder,binding,meta,kind)
                    if body is not None:
                        if kind!=BASELINE:resumed+=1
                        continue
                    if (output/'prediction_completion.json').exists():raise ValueError('Completed diagnostic prediction is missing; restore artifacts')
                    inputs=fit.model_inputs_at(context['selection']['view_index'])
                    target_layout(meta,inputs)
                    condition=collate_model_inputs([inputs],scaler).to('cuda:0')
                    if kind==BASELINE:body=baseline_body(torch,np,condition,inputs,meta,scaler,binding)
                    else:
                        anchor=read_json(folder_for(output,meta,BASELINE)/'prediction.json')
                        if model is None:model=load_model(torch,pilot,kind,info)
                        body=predict_body(torch,np,model,kind,condition,inputs,meta,scaler,anchor,binding);fresh+=1
                        if kind.endswith('_v'):fresh_draws+=100
                    commit_artifact(folder,body,meta,kind)
                    del inputs,condition,body
                if model is not None:
                    if model_digest(model)!=info['model_state_sha256']:raise ValueError('Diagnostic inference changed checkpoint state')
                    del model;torch.cuda.empty_cache()
                if kind!=BASELINE:print(f'FIT predictions saved: {fresh+resumed}/120 (resumed {resumed}); targets sealed.',flush=True)
        permit=seal_predictions(output,contexts,bindings)
        completion={'contract_id':'residual_fit_all_predictions_v1','identity_sha256':identity_sha,
            'protocol_sha256':protocol_sha,'prediction_artifact_count':150,'method_case_count':120,
            'allowed_unique_train_target_indices':sorted(permit.allowed),'artifacts':permit.proof,
            'train_targets_accessed':False,'development_heldout_used':False,'validation_used':False,'final_test_used':False}
        path=output/'prediction_completion.json'
        if path.exists() and read_json(path)!=completion:raise ValueError('Completed target-free diagnostic artifacts differ')
        if not path.exists():atomic_json(path,completion)
        completed=output/'report.json'
        if completed.exists():
            previous=read_json(completed)
            if previous['identity_sha256']!=identity_sha or previous['prediction_completion_sha256']!=sha256(path):raise ValueError('Completed diagnostic identity differs')
            if previous['status']!='completed_residual_anchor_train_diagnostic_v1' or [a['path'] for a in previous['output_artifacts']]!=list(OUTPUT_FILES):
                raise ValueError('Completed diagnostic status/output allowlist differs')
            for a in previous['output_artifacts']:
                if a['path'] not in OUTPUT_FILES or sha256(output/a['path'])!=a['sha256']:raise ValueError('Completed diagnostic output changed')
            if not (output/'results.zip').exists():package_results(output,previous)
            print('Completed FIT diagnostic verified and reused; no new target views.',flush=True)
            return previous
        if guard.cache:raise AssertionError('Diagnostic targets opened before all predictions were persisted')
        print('All 150 target-free artifacts verified; opening only the 29 allowed unique FIT target views.',flush=True)
        guard.unlock(permit)
        scores=[];trace_rows=0;trace_path=output/'cell_trace.csv.tmp'
        with trace_path.open('w',encoding='utf-8',newline='') as handle:
            writer=None
            for context in contexts:
                meta=context['meta'];n=meta['masked_steps_per_channel']
                anchor=read_json(folder_for(output,meta,BASELINE)/'prediction.json')
                bodies={kind:read_json(folder_for(output,meta,kind)/'prediction.json') for kind in MODELS}
                target,mask=guard(meta['source_dataset_index'])
                # target_layout without inputs uses gap-relative indices; add the UTC window offset.
                from multistation_dataset import parse_utc
                offset=int((parse_utc(meta['mask_start_utc'])-parse_utc(meta['window_start_utc'])).total_seconds()//900)
                layout=target_layout(meta);indices=[i+offset*5 for key,i in layout]
                if set(indices)!={i for i,v in enumerate(mask) if v}:raise ValueError('FIT diagnostic loss layout differs')
                truth=[float(target[i]) for i in indices]
                if not all(math.isfinite(y) for y in truth):raise ValueError('Nonfinite FIT target')
                code=meta['parameter_codes'][0];scale=anchor['details']['scale'];center=anchor['details']['center']
                metric_iqr=context['fold']['metric_normalizer_iqr_by_channel'][code]
                anchor_raw=anchor['columns']['anchor_raw']
                training_r0=[training_residual_float32(y,center,scale,a) for y,a in zip(truth,anchor['columns']['anchor_scaled'])]
                r0_difference=max(abs((y-a)/scale-r) for y,a,r in zip(truth,anchor_raw,training_r0))
                methods={'zero_residual_anchor':anchor_raw,'interpolation':anchor['columns']['interpolation_raw']}
                for kind in MODELS:methods[kind]=bodies[kind]['columns']['q50' if kind.endswith('_v') else 'point']
                for kind,point in methods.items():
                    available=all(v is not None for v in point)
                    q=bodies[kind]['columns'] if kind in ('anchor_v','absolute_v') else None
                    native=bodies[kind]['columns']['native_residual_q50'] if kind=='anchor_v' else None
                    metrics=score_series(truth,point,metric_iqr,anchor_raw,scale,q,native) if available else {}
                    scores.append({'fold_id':meta['development_fold_id'],'station_id':meta['station_id'],
                        'example_id':meta['example_id'],'parameter_code':code,'masked_steps_per_channel':n,
                        'model':kind,'available':available,'metric_iqr_raw':metric_iqr,'model_scaler_scale_raw':scale,
                        'training_residual_float32_mean':sum(training_r0)/len(training_r0),
                        'physical_vs_training_residual_max_scaled_difference':r0_difference,
                        **metrics})
                for i,(key,unused) in enumerate(layout):
                    row={'fold_id':meta['development_fold_id'],'station_id':key[0],'example_id':key[1],
                        'timestamp_utc':key[2],'parameter_code':key[3],'target_raw':truth[i],
                        'anchor_scaled':anchor['columns']['anchor_scaled'][i],'anchor_raw':anchor_raw[i],
                        'interpolation_raw':anchor['columns']['interpolation_raw'][i],
                        'required_residual_scaled':(truth[i]-anchor_raw[i])/scale,
                        'required_training_residual_float32':training_r0[i]}
                    for kind,body in bodies.items():
                        row.update({kind+'_'+name:values[i] for name,values in body['columns'].items()})
                    if writer is None:writer=csv.DictWriter(handle,fieldnames=list(row),lineterminator='\n');writer.writeheader()
                    writer.writerow(row)
                    trace_rows+=1
        if len(scores)!=180 or trace_rows!=44640 or len(guard.cache)!=protocol['unique_train_target_view_count']:
            raise ValueError('Incomplete FIT diagnostic scoring grid')
        trace_path.replace(output/'cell_trace.csv')
        from score_station_holdout_pilot_v1 import write_table
        write_table(output/'example_method_scores.csv',scores)
        metric_names=[k for k in scores[0] if k not in ('fold_id','station_id','example_id','parameter_code','masked_steps_per_channel','model','available','metric_iqr_raw','model_scaler_scale_raw')]
        grouped=[]
        for code in ('00010','00300','63680'):
            for kind in ('zero_residual_anchor','interpolation',*MODELS):
                rows=[r for r in scores if r['parameter_code']==code and r['model']==kind and r['available']]
                from station_holdout_scoring_metrics_v1 import average
                grouped.append({'parameter_code':code,'model':kind,'case_count':len(rows),
                    **{name:average(r.get(name) for r in rows) for name in metric_names}})
        summary={'by_channel_equal_selected_case':grouped,'aggregation':'Equal selected FIT cases within channel; in-sample diagnosis, not the 630-mask heldout macro or station-population CI.',
            'hybrid_weights_fitted':False,'final_model_selected':False,'diagnostic_is_in_sample':True}
        atomic_json(output/'summary.json',summary)
        (output/'protocol.json').write_bytes((payload/PROTOCOL_REL).read_bytes())
        # Protect immutable inputs after FIT target comparisons as well.
        seal_predictions(output,contexts,bindings)
        for info in checkpoints.values():
            if sha256(info['path'])!=info['checkpoint_sha256']:raise ValueError('Checkpoint changed during FIT diagnostic')
        report={'status':'completed_residual_anchor_train_diagnostic_v1','identity_sha256':identity_sha,
            'protocol_sha256':protocol_sha,'prediction_completion_sha256':sha256(path),
            'selected_case_count':30,'selected_target_cell_count':44640,'cell_trace_row_count':trace_rows,'unique_train_target_view_count':len(guard.cache),
            'method_case_prediction_count':120,'resumed_prediction_count':resumed,'fresh_prediction_count':fresh,
            'actual_terminal_checkpoint_bytes_verified':20,'runtime_contracts':smoke,'environment':env,
            'optimizer_steps':0,'retained_diffusion_draw_count':6000,'fresh_real_diffusion_draws':fresh_draws,'train_targets_accessed':True,
            'train_targets_opened_only_after_all_predictions':True,'development_heldout_used':False,
            'validation_used':False,'final_test_used':False,'hybrid_weights_fitted':False,'final_model_selected':False,
            'diagnostic_is_in_sample':True,'summary':summary,
            'output_artifacts':[{'path':name,'sha256':sha256(output/name)} for name in OUTPUT_FILES],
            'report':str(completed),'results_archive':str(output/'results.zip')}
        atomic_json(completed,report);package_results(output,report)
        return report
