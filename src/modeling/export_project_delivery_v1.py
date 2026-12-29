"""Export frozen weights and verified application; TRAIN-only target-free parity, no refit."""
import io
import json
import platform
import zipfile
from pathlib import Path
from unittest.mock import patch
from station_holdout_development_v1 import read_json,sha256,digest_json
from four_arch_final_contract_v1 import immutable_bytes,immutable_json
from impute_window_v1 import MODELS

PROTOCOL_REL='configs/modeling/project_delivery_export_protocol_v1.json'
OUTPUTS=('identity.json','protocol.json','runtime_parity_checks.json','manifest_summary.json','CEVRE_PRO_DELIVERY.zip')


def preflight(root,payload):
    root,payload=Path(root),Path(payload);p=read_json(payload/PROTOCOL_REL)
    if p['protocol_id']!='project_delivery_export_v1' or p['optimizer_steps'] or p['final_test_inference_permitted'] or p['validation_used']:raise ValueError('Delivery export scope differs')
    for n,h in p['payload_dependency_sha256'].items():
        if sha256(payload/n)!=h:raise ValueError('Delivery export payload changed: '+n)
    for n,h in p['frozen_root_sha256'].items():
        if sha256(root/n)!=h:raise ValueError('Frozen TRAIN source changed: '+n)
    config=read_json(payload/'delivery_template/config/model_bundle.json')
    if config['final_evaluation_report_sha256']!=p['final_report_sha256'] or config['post_test_model_or_weight_refitting']:raise ValueError('Delivery model decision differs')
    from station_holdout_pilot_contract_v1 import metadata_train
    base=metadata_train(root)
    for m in p['smoke_examples']:
        sid,r=base.examples[m['source_dataset_index']]
        if r!={k:v for k,v in m.items() if k!='source_dataset_index'} or sid!=m['station_id']:raise ValueError('TRAIN smoke metadata differs')
    if len(p['smoke_examples'])!=3 or {m['window_family'] for m in p['smoke_examples']}!={'short','medium','long'}:raise ValueError('Three TRAIN smoke families required')
    return p,config


def copy_weights(output,payload,runs,p,config):
    output,payload,runs=Path(output),Path(payload),Path(runs);bundle=output/'CEVRE_PRO_DELIVERY'
    for name,h in p['delivery_template_sha256'].items():
        raw=(payload/'delivery_template'/name).read_bytes()
        if __import__('hashlib').sha256(raw).hexdigest()!=h:raise ValueError('Delivery template changed')
        immutable_bytes(bundle/name,raw)
    if sha256(runs/p['final_run_name']/'report.json')!=p['final_report_sha256']:raise ValueError('Completed Drive final report changed')
    final=read_json(runs/p['final_run_name']/'report.json')
    for a in final['output_artifacts']:
        if sha256(runs/p['final_run_name']/a['path'])!=a['sha256']:raise ValueError('Completed Drive final artifact changed')
    for index,kind in enumerate(MODELS,1):
        entry=config['checkpoints'][kind];source=runs/p['training_run_name']/kind/'checkpoint_0020000.pt'
        if sha256(source)!=entry['sha256']:raise ValueError('Frozen model checkpoint changed')
        immutable_bytes(bundle/entry['path'],source.read_bytes())
        if sha256(bundle/entry['path'])!=entry['sha256']:raise ValueError('Copied checkpoint changed')
        print(f'Copied frozen model bytes: {index}/4; no training or final inference.',flush=True)
    return bundle


def parity_one(torch,np,models,config,meta,inputs,folder):
    from impute_window_v1 import infer_window,scaler_from_config
    from evaluate_four_arch_final_v1 import predict_case
    binding={'metadata_sha256':digest_json(meta),'config_sha256':digest_json(config),
        'checkpoint_sha256':{k:config['checkpoints'][k]['sha256'] for k in MODELS},'target_views_opened':0}
    path=Path(folder)/'check.json'
    if path.exists():
        saved=read_json(path)
        if saved['binding']!=binding or saved['status']!='passed_frozen_application_parity_v1':raise ValueError('Saved application parity changed')
        return saved
    reference,reference_draws,reference_support,_=predict_case(torch,np,models,scaler_from_config(config),meta,inputs,
        config['fusion_rules'],config['metric_normalizer_iqr_by_channel'])
    actual,draws,support,detail=infer_window(torch,np,models,config,meta,inputs,'cuda:0')
    np.testing.assert_allclose(actual,reference,rtol=1e-7,atol=1e-7)
    np.testing.assert_allclose(draws,reference_draws,rtol=1e-7,atol=1e-7)
    np.testing.assert_array_equal(support,reference_support)
    def digest_array(value):
        import hashlib
        b=io.BytesIO();np.save(b,value,allow_pickle=False);return hashlib.sha256(b.getvalue()).hexdigest()
    result={'status':'passed_frozen_application_parity_v1','binding':binding,'example_id':meta['example_id'],
        'window_family':meta['window_family'],'query_cells':len(actual),'sample_seed':detail['sample_seed'],
        'max_quantile_difference':float(np.max(np.abs(actual-reference))),'max_draw_difference':float(np.max(np.abs(draws-reference_draws))),
        'relative_tolerance':1e-7,'absolute_tolerance':1e-7,'reference_quantile_sha256':digest_array(reference),
        'application_quantile_sha256':digest_array(actual),'reference_draw_sha256':digest_array(reference_draws),
        'application_draw_sha256':digest_array(draws),'target_views_opened':0,'optimizer_steps':0,'validation_used':False,'final_test_used':False}
    immutable_json(path,result);return result


def package(output,bundle,manifest):
    path=output/'CEVRE_PRO_DELIVERY.zip';tmp=path.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name in sorted((*manifest['file_sha256'],'bundle_manifest.json')):z.write(bundle/name,arcname='CEVRE_PRO_DELIVERY/'+name)
    tmp.replace(path)


def results_zip(output,report):
    tmp=output/'results.zip.tmp'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_STORED) as z:
        for name in ('report.json',*OUTPUTS):z.write(output/name,arcname=name)
    tmp.replace(output/'results.zip')


def run(root,payload,output_dir,*,preflight_only=False):
    root,payload,runs=Path(root).resolve(),Path(payload).resolve(),Path(output_dir).resolve()
    print('Delivery export: checking frozen results/weights; no optimizer or California inference.',flush=True)
    p,config=preflight(root,payload)
    if preflight_only:return {'status':'passed_project_delivery_export_preflight_v1','optimizer_steps':0,'final_test_used':False}
    protocol_sha=sha256(payload/PROTOCOL_REL);output=runs/('project_delivery_export_v1_'+protocol_sha[:12])
    if root==output or root in output.parents or payload==output or payload in output.parents:raise ValueError('Output must be separate')
    identity={'contract_id':'project_delivery_export_run_v1','protocol_sha256':protocol_sha,'payload_manifest_sha256':sha256(payload/'payload_manifest.json'),
        'final_report_sha256':p['final_report_sha256']}
    immutable_json(output/'identity.json',identity);immutable_bytes(output/'protocol.json',(payload/PROTOCOL_REL).read_bytes())
    bundle=copy_weights(output,payload,runs,p,config)
    if (output/'report.json').exists():
        r=read_json(output/'report.json')
        if r['status']!='completed_project_delivery_export_v1' or r['identity_sha256']!=sha256(output/'identity.json') or any(sha256(output/a['path'])!=a['sha256'] for a in r['output_artifacts']):raise ValueError('Completed delivery output changed')
        manifest=read_json(bundle/'bundle_manifest.json')
        for name,h in manifest['file_sha256'].items():
            if sha256(bundle/name)!=h:raise ValueError('Completed model bundle changed')
        results_zip(output,r);return r
    import numpy as np
    import torch
    env={'python':platform.python_version(),'numpy':np.__version__,'torch':str(torch.__version__),'cuda':torch.version.cuda,
        'gpu_name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    if not env['python'].startswith('3.13.') or any(env[k]!=p['environment'][k] for k in ('numpy','torch','cuda','gpu_name')):raise RuntimeError('Use existing Colab3.13.x/NumPy2.1.3/Torch2.11.0/CUDA13/T4; no package changes')
    torch.set_num_threads(2);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    from impute_window_v1 import load_models,prepare_csv_window
    from multistation_dataset import MultistationMaskedDataset
    models=load_models(torch,bundle,config,'cuda:0')
    print('Four model tensors verified. Loading only TRAIN visible input windows for4 parity checks; all target APIs sealed.',flush=True)
    base=MultistationMaskedDataset(root,'train');checks=[];deny=PermissionError('Delivery parity may not read target views')
    with patch.object(base,'loss_targets_at',side_effect=deny),patch.object(MultistationMaskedDataset,'__getitem__',side_effect=deny):
        for meta in p['smoke_examples']:
            checks.append(parity_one(torch,np,models,config,meta,base.model_inputs_at(meta['source_dataset_index']),output/'parity'/meta['window_family']))
            print(f'Target-free runtime parity passed: {len(checks)}/4; {meta["window_family"]}; no scoring.',flush=True)
        meta,inputs,source,_,_=prepare_csv_window(bundle/'examples/natural_demo.csv',read_json(bundle/'examples/query.json'),config)
        checks.append(parity_one(torch,np,models,config,meta,inputs,output/'parity'/'natural_demo'))
        if sha256(bundle/'examples/natural_demo.csv')!=source['source_sha256']:raise ValueError('Natural demo source changed')
    print('Target-free runtime parity passed:4/4. Creating final portable model archive.',flush=True)
    proof={'status':'passed_project_delivery_runtime_v1','environment':env,'checks':checks,'real_train_target_views':0,
        'real_natural_gap_quality_measured':False,'synthetic_natural_csv_adapter_checked':True,'optimizer_steps':0,'validation_used':False,'final_test_used':False}
    immutable_json(output/'runtime_parity_checks.json',proof);immutable_json(bundle/'runtime_parity_checks.json',proof)
    expected=set(p['delivery_template_sha256'])|{config['checkpoints'][k]['path'] for k in MODELS}|{'runtime_parity_checks.json'}
    files={name:sha256(bundle/name) for name in sorted(expected)}
    manifest={'contract_id':'cevre_pro_portable_delivery_v1','status':'complete_frozen_model_bundle','protocol_sha256':protocol_sha,
        'final_evaluation_report_sha256':p['final_report_sha256'],'final_freeze_sha256':config['benchmark_final_freeze_sha256'],
        'models_included':list(MODELS),'runtime_parity_sha256':sha256(output/'runtime_parity_checks.json'),'file_sha256':files,
        'new_model_or_weight_fit':False,'new_final_test_inference':False,'application_adapter_added_after_frozen_benchmark':True}
    immutable_json(bundle/'bundle_manifest.json',manifest);package(output,bundle,manifest)
    summary={'model_file_count':4,'bundle_file_count':len(files)+1,'bundle_manifest_sha256':sha256(bundle/'bundle_manifest.json'),
        'delivery_zip_sha256':sha256(output/'CEVRE_PRO_DELIVERY.zip'),'delivery_zip_bytes':(output/'CEVRE_PRO_DELIVERY.zip').stat().st_size}
    immutable_json(output/'manifest_summary.json',summary)
    r={'status':'completed_project_delivery_export_v1','identity_sha256':sha256(output/'identity.json'),'protocol_sha256':protocol_sha,
        'final_evaluation_report_sha256':p['final_report_sha256'],'models_included':4,'runtime_parity_checks':4,
        'model_optimizer_steps':0,'validation_used':False,'final_test_used':False,'benchmark_decisions_changed':False,
        'portable_model_bundle_completed':True,'delivery_archive':str(output/'CEVRE_PRO_DELIVERY.zip'),
        'output_artifacts':[{'path':n,'sha256':sha256(output/n)} for n in OUTPUTS],
        'report':str(output/'report.json'),'results_archive':str(output/'results.zip')}
    immutable_json(output/'report.json',r);results_zip(output,r);return r
