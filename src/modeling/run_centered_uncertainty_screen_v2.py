"""Frozen point + generative marginal shape; inner-only pooled/station90 fit."""
import csv,math,platform,zipfile
from pathlib import Path
from unittest.mock import patch
from station_holdout_development_v1 import read_json,sha256,atomic_json
from run_hybrid_inner_development_v1 import preflight as inner_preflight
from hybrid_inner_development_io_v1 import audit_generation,records_after_audit,validate_target_source
from hybrid_outer_application_v1 import outer_contexts,commit_forecast_group,verify_forecast_files
from hybrid_inner_development_io_v1 import read_predictions
from centered_uncertainty_math_v2 import METHODS,fit_intervals,apply_intervals
from hybrid_quantile_pool_development_v1 import METRICS,score
from audit_hybrid_outer_archive_v1 import independent_summary
from multistation_dataset import CHANNEL_CODES,parse_utc
from station_holdout_prediction_artifacts_v1 import target_layout

PROTOCOL_REL='configs/modeling/centered_uncertainty_screen_protocol_v2.json'
INNER_REL='data/interim/modeling/reports/hybrid_inner_development_v1'
OUTER_REL='data/interim/modeling/reports/hybrid_outer_evaluation_v1'
OUTPUTS=('identity.json','protocol.json','artifact_audit_completion.json','outer_input_gate.json','interval_parameters.json',
    'interval_freeze.json','prediction_completion.json','summary.json','example_channel_scores.csv','stratum_scores.csv','target_access_log.json')

def preflight(root,payload):
    root,payload=Path(root),Path(payload);p=read_json(payload/PROTOCOL_REL)
    if p['protocol_id']!='centered_uncertainty_screen_v2' or p['status']!='frozen_before_new_interval_fit' or p['base_weight_refitting_permitted'] or p['optimizer_steps'] or p['new_reverse_draws'] or p['validation_used'] or p['final_test_access_permitted']:raise ValueError('Centered screen scope differs')
    for name,expected in p['payload_dependency_sha256'].items():
        if sha256(payload/name)!=expected:raise ValueError('Centered payload changed: '+name)
    old,training,pools=inner_preflight(root,payload)
    if sha256(payload/INNER_REL/'pipeline_parameters.json')!=p['base_weight_parameters_sha256']:raise ValueError('Original point/shape weights changed')
    return p,old,training,pools,outer_contexts(root,payload)

def audit_old_outer(np,payload,runs,contexts,p):
    payload,runs=Path(payload),Path(runs);folder=runs/p['outer_run_name']
    report=read_json(payload/OUTER_REL/'report.json');completion=read_json(folder/'prediction_completion.json')
    if sha256(folder/'report.json')!=p['outer_report_sha256'] or sha256(folder/'identity.json')!=report['identity_sha256'] or sha256(folder/'prediction_completion.json')!=p['outer_completion_sha256']:raise ValueError('Completed outer source run changed')
    verify_forecast_files(folder,completion['artifacts'])
    source_gate=read_json(folder/'source_gate.json')
    if sha256(folder/'source_gate.json')!=p['outer_source_gate_sha256']:raise ValueError('Original outer source gate changed')
    for row in source_gate['prediction_inputs']:
        if sha256(row['manifest_path'])!=row['manifest_sha256'] or sha256(row['csv_path'])!=row['csv_sha256']:raise ValueError('Original model predictions changed')
    for row in source_gate['checkpoints']:
        if sha256(row['path'])!=row['sha256']:raise ValueError('Outer FIT4 checkpoint changed')
    data={}
    for a in completion['artifacts']:
        context=next(c for c in contexts if c['spec'].fold_id==a['fold_id']);path=folder/a['manifest']
        data[a['fold_id'],a['method']]=read_predictions(np,path.parent/'predictions.csv',context['metas'],'anchor_v')[0]
    if len(data)!=20:raise ValueError('Need all20 original outer forecast groups')
    return data,{'outer_report_sha256':p['outer_report_sha256'],'completed_forecast_groups':completion['artifacts'],
        'source_prediction_byte_checks':25,'source_checkpoint_byte_checks':20,'outer_targets_accessed':False}

def copy_audit_receipts(payload,runs,output,p):
    payload,runs,output=Path(payload),Path(runs),Path(output);old=runs/p['inner_development_run_name']
    if sha256(old/'report.json')!=p['inner_report_sha256'] or sha256(old/'artifact_audit_completion.json')!=p['inner_audit_sha256'] or sha256(old/'pipeline_parameters.json')!=p['base_weight_parameters_sha256']:raise ValueError('Completed inner fit run changed')
    proof=read_json(payload/INNER_REL/'artifact_audit_completion.json')
    for receipt in proof['group_receipts']:
        src=old/receipt['path'];dst=output/receipt['path']
        if dst.exists() and sha256(dst)!=receipt['sha256']:raise ValueError('New audit cache changed')
        if src.exists():
            if sha256(src)!=receipt['sha256']:raise ValueError('Old audit receipt changed')
            dst.parent.mkdir(parents=True,exist_ok=True)
            if not dst.exists():dst.write_bytes(src.read_bytes())

def runtime_checks(np,parameters):
    records=[]
    for spec in parameters['pipelines']['point_pool']:
        for i,sid in enumerate(spec['fit_station_ids']):
            q=np.zeros((5,5,5),dtype=np.float64);q[:,3:,:]=np.asarray([-2.,-1.,0.,1.,2.])[None,None,:]
            y=np.asarray([0.,0.,0.,0.,10. if i==3 else 0.])
            records.append({'outer_id':spec['outer_id'],'outer_heldout_station_id':spec['outer_id'].removeprefix('holdout_'),
                'parameter_code':spec['parameter_code'],'window_family':spec['window_family'],'station_id':sid,
                'pattern_id':'synthetic','duration':5,'iqr':1.,'target':y,'q':q,'interpolation_available':True})
    fitted=fit_intervals(np,records,parameters)
    for spec in fitted['groups']:
        if spec['delta90_station_guard_iqr']<=spec['delta90_pooled_iqr']:raise AssertionError('Known sparse worst-station tail did not widen90')
        point=np.zeros((2,5));shape=np.tile(np.asarray([-2.,-1.,0.,1.,2.]),(2,1));out=apply_intervals(np,point,shape,1.,spec)
        if any(not np.array_equal(q[:,2],point[:,2]) for q in out.values()):raise AssertionError('Frozen point changed')
    return {'status':'passed_centered_uncertainty_synthetic_v2','groups_checked':75,'known_sparse_station_tail_checked':True,
        'point_unchanged_and_nested_intervals_checked':True,'real_targets_accessed':False,'optimizer_steps':0}

def generate(np,output,contexts,data,fit,p):
    output=Path(output);artifacts=[];saved={}
    for c in contexts:
        fold=c['spec'].fold_id;case_values={}
        for meta in c['metas']:
            eid=meta['example_id'];point=data[fold,'point_pool_raw'][eid];shape=data[fold,'generative_pool_raw'][eid]
            per_method={m:np.empty_like(point) for m in METHODS};codes=[key[3] for key,index in target_layout(meta)]
            for code in CHANNEL_CODES:
                idx=[i for i,x in enumerate(codes) if x==code]
                if not idx:continue
                spec=next(s for s in fit['groups'] if (s['outer_id'],s['parameter_code'],s['window_family'])==(fold,code,meta['window_family']))
                if spec['fit_station_ids']!=sorted(c['spec'].fit_station_ids):raise PermissionError('Outer station entered new interval fitting')
                results=apply_intervals(np,point[idx],shape[idx],c['entry']['metric_normalizer_iqr_by_channel'][code],spec)
                for name in METHODS:per_method[name][idx]=results[name]
            case_values[eid]=per_method
        for name in METHODS:
            folder=output/'forecasts'/fold/name
            binding={'protocol_sha256':p['protocol_sha256'],'interval_freeze_sha256':sha256(output/'interval_freeze.json'),
                'base_weight_parameters_sha256':p['base_weight_parameters_sha256'],'method':name,'fold_identity':c['spec'].identity(),
                'outer_input_gate_sha256':sha256(output/'outer_input_gate.json')}
            mf,values=commit_forecast_group(np,folder,c['metas'],{m['example_id']:case_values[m['example_id']][name] for m in c['metas']},binding,
                run_completed=(output/'prediction_completion.json').exists())
            saved[fold,name]=values;artifacts.append({'fold_id':fold,'method':name,'manifest':str((folder/'prediction_manifest.json').relative_to(output)).replace(chr(92),'/'),
                'manifest_sha256':sha256(folder/'prediction_manifest.json'),'prediction_csv_sha256':mf['prediction_csv_sha256'],'row_count':mf['csv_checks']['row_count']})
            print(f'Centered target-free forecast groups saved: {len(artifacts)}/15.',flush=True)
    if len(artifacts)!=15 or sum(a['row_count'] for a in artifacts)!=1531080:raise ValueError('Incomplete centered forecast grid')
    completion={'contract_id':'all_centered_forecasts_before_outer_targets_v2','protocol_sha256':p['protocol_sha256'],'new_forecast_group_count':15,
        'selected_outer_mask_count':630,'outer_targets_accessed':False,'artifacts':artifacts,'interval_freeze_sha256':sha256(output/'interval_freeze.json')}
    path=output/'prediction_completion.json'
    if path.exists() and read_json(path)!=completion:raise ValueError('Completed centered forecasts changed')
    if not path.exists():atomic_json(path,completion)
    verify_forecast_files(output,artifacts);return saved,completion

class OuterTargetsV2:
    def __init__(self,reader,allowed,proof):
        if proof.get('contract_id')!='all_centered_forecasts_before_outer_targets_v2' or proof.get('new_forecast_group_count')!=15 or len(proof.get('artifacts',[]))!=15 or proof.get('selected_outer_mask_count')!=630 or proof.get('outer_targets_accessed') is not False:raise PermissionError('Centered forecasts must finish before outer targets')
        self.reader,self.allowed,self.cache,self.opened=reader,frozenset(allowed),{},[]
        if len(self.allowed)!=630:raise PermissionError('Exactly630 outer masks required')
    def __call__(self,index):
        if type(index) is not int or index not in self.allowed:raise PermissionError('Outer target outside frozen630')
        if index not in self.cache:self.cache[index]=self.reader(index);self.opened.append(index)
        return self.cache[index]

def score_new(np,base,payload,contexts,saved,proof):
    rows=list(csv.DictReader((Path(payload)/OUTER_REL/'example_channel_scores.csv').open(encoding='utf-8',newline='')))
    for r in rows:
        for k in ('duration','target_cell_count'):r[k]=int(r[k])
        for k in ('available','interpolation_common_support'):r[k]=r[k]=='True'
        for k in METRICS:r[k]=float(r[k]) if r[k]!='' else None
    if len(rows)!=9720:raise ValueError('Frozen nine-method reference scope changed')
    lookup={(r['outer_id'],r['example_id'],r['parameter_code'],r['method']):r for r in rows}
    guard=OuterTargetsV2(base.loss_targets_at,{m['source_dataset_index'] for c in contexts for m in c['metas']},proof)
    from multistation_dataset import MultistationMaskedDataset
    with patch.object(base,'loss_targets_at',side_effect=guard),patch.object(MultistationMaskedDataset,'__getitem__',side_effect=PermissionError('Full examples forbidden')):
        for c in contexts:
            fold=c['spec'].fold_id
            for meta in c['metas']:
                validate_target_source(base,meta);raw,mask=base.loss_targets_at(meta['source_dataset_index']);layout=target_layout(meta)
                offset=int((parse_utc(meta['mask_start_utc'])-parse_utc(meta['window_start_utc'])).total_seconds()//900);flat=np.asarray([offset*5+i for key,i in layout])
                if set(flat.tolist())!={i for i,v in enumerate(mask) if v}:raise ValueError('Outer mask mismatch')
                y=np.frombuffer(raw,dtype=np.float64)[flat];codes=[key[3] for key,i in layout]
                if not np.isfinite(y).all():raise ValueError('Nonfinite eligible outer targets')
                for code in CHANNEL_CODES:
                    idx=[i for i,v in enumerate(codes) if v==code]
                    if not idx:continue
                    old=lookup[fold,meta['example_id'],code,'point_pool_raw'];common={k:v for k,v in old.items() if k not in (*METRICS,'method','available')}
                    for method in METHODS:
                        metrics=score(np,y[idx],saved[fold,method][meta['example_id']][idx],c['entry']['metric_normalizer_iqr_by_channel'][code],probabilistic=True)
                        if any(not math.isclose(metrics[k],old[k],rel_tol=1e-10,abs_tol=1e-10) for k in ('nmae','mae_raw','bias_iqr','bias_raw')):raise AssertionError('Centered screen changed frozen point accuracy')
                        rows.append({**common,'method':method,'available':True,**metrics})
    if len(rows)!=12960 or len(guard.opened)!=630:raise ValueError('Centered outer score scope incomplete')
    return rows,{'outer_target_views':630,'outer_opened_source_indices':guard.opened,'new_forecasts_completed_before_targets':True,'validation_used':False,'final_test_used':False}

def package_results(output,report):
    output=Path(output);temporary=output/'results.zip.tmp'
    if [a['path'] for a in report['output_artifacts']]!=list(OUTPUTS):raise ValueError('Centered output allowlist differs')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in ('report.json',*OUTPUTS):z.write(output/name,arcname=name)
    temporary.replace(output/'results.zip')

def freeze_interval_parameters(output,fit,protocol_sha,weight_sha):
    output=Path(output);path=output/'interval_parameters.json'
    if path.exists() and read_json(path)!=fit:raise ValueError('Already committed interval parameters changed; do not overwrite')
    if not path.exists():atomic_json(path,fit)
    freeze={'contract_id':'centered_interval_freeze_before_outer_targets_v2','protocol_sha256':protocol_sha,
        'base_weight_parameters_sha256':weight_sha,'interval_parameters_sha256':sha256(path),
        'inner_target_scope':628,'outer_targets_used_for_fit':False,'final_test_access_permitted':False}
    fp=output/'interval_freeze.json'
    if fp.exists() and read_json(fp)!=freeze:raise ValueError('Frozen interval fit changed on resume')
    if not fp.exists():atomic_json(fp,freeze)
    return freeze

def run(root,payload,output_dir,*,preflight_only=False):
    root,payload,runs=Path(root).resolve(),Path(payload).resolve(),Path(output_dir).resolve();p,old,training,pools,contexts=preflight(root,payload)
    if preflight_only:return {'status':'passed_centered_uncertainty_preflight_v2','new_forecast_methods':3,'inner_masks':628,'outer_masks':630,'optimizer_steps':0}
    import numpy as np
    if np.__version__!='2.1.3' or not platform.python_version().startswith('3.13.'):raise RuntimeError('Use existing Colab Python3.13.x / NumPy2.1.3; no Torch/CUDA changes')
    parameters=read_json(payload/INNER_REL/'pipeline_parameters.json');runtime=runtime_checks(np,parameters);protocol_sha=sha256(payload/PROTOCOL_REL);p={**p,'protocol_sha256':protocol_sha}
    output=runs/('centered_uncertainty_screen_v2_'+protocol_sha[:12])
    if root==output or root in output.parents or payload==output or payload in output.parents:raise ValueError('Centered output must be separate')
    identity={'contract_id':'centered_uncertainty_run_v2','protocol_sha256':protocol_sha,'payload_manifest_sha256':sha256(payload/'payload_manifest.json'),
        'base_weight_parameters_sha256':p['base_weight_parameters_sha256'],'outer_report_sha256':p['outer_report_sha256'],
        'environment':{'python':platform.python_version(),'numpy':np.__version__,'device':'cpu'}}
    if (output/'identity.json').exists() and read_json(output/'identity.json')!=identity:raise ValueError('Centered run identity changed')
    atomic_json(output/'identity.json',identity);(output/'protocol.json').write_bytes((payload/PROTOCOL_REL).read_bytes())
    print('Auditing immutable inner85 groups and completed outer20 forecasts; all target APIs sealed.',flush=True)
    copy_audit_receipts(payload,runs,output,p)
    data,views,proof=audit_generation(np,payload,runs,output,{**old,'protocol_sha256':p['source_audit_protocol_sha256']},training,pools)
    if sha256(output/'artifact_audit_completion.json')!=p['inner_audit_sha256']:raise ValueError('Source audit proof changed')
    outer,outer_gate=audit_old_outer(np,payload,runs,contexts,p);atomic_json(output/'outer_input_gate.json',outer_gate)
    if (output/'report.json').exists():
        result=read_json(output/'report.json')
        if result.get('status')!='completed_centered_uncertainty_screen_v2' or result.get('identity_sha256')!=sha256(output/'identity.json') or result.get('protocol_sha256')!=protocol_sha or result.get('base_weight_parameters_sha256')!=p['base_weight_parameters_sha256'] or result.get('point_forecast_changed') is not False or [a['path'] for a in result['output_artifacts']]!=list(OUTPUTS):raise ValueError('Completed centered report identity/scope changed')
        if any(sha256(output/a['path'])!=a['sha256'] for a in result['output_artifacts']):raise ValueError('Completed centered outputs changed')
        verify_forecast_files(output,read_json(output/'prediction_completion.json')['artifacts']);package_results(output,result);return result
    from multistation_dataset import MultistationMaskedDataset
    base=MultistationMaskedDataset(root,'train')
    print('All inputs verified. Opening only628 inner targets to fit interval adjustments; point/shape weights remain fixed.',flush=True)
    records,inner_access=records_after_audit(np,base,data,views,training,payload,proof,old['generation']['report_sha256'])
    with patch('hybrid_quantile_pool_development_v1.fit_group',side_effect=PermissionError('Weight refitting forbidden')):
        fit=fit_intervals(np,records,parameters);freeze_interval_parameters(output,fit,protocol_sha,p['base_weight_parameters_sha256'])
        saved,completion=generate(np,output,contexts,outer,fit,p)
        print('All15 centered forecasts hashed; opening only630 outer targets for fixed-rule comparison.',flush=True)
        rows,outer_access=score_new(np,base,payload,contexts,saved,completion)
    summary,strata=independent_summary(rows,set(p['core_outer_fold_ids']))
    baseline=next(r for r in summary['common_interpolation_support_core_macro'] if r['method']=='interpolation')['nmae']
    summary['descriptive_paired_point_contrasts'].extend({'method':m,'reference':'interpolation','paired_core_macro_nmae_difference':next(r for r in summary['common_interpolation_support_core_macro'] if r['method']==m)['nmae']-baseline,'confidence_interval_computed':False} for m in METHODS)
    summary.pop('weight_or_interval_refitting_performed');summary.update(base_weights_refitted=False,inner_interval_adjustments_refitted=True,outer_interval_refitting_performed=False,
        new_methods=list(METHODS),point_forecast_frozen_to='point_pool_raw',station_guard_is_heuristic_not_coverage_guarantee=True)
    from evaluate_hybrid_outer_v1 import table
    if len(strata)!=6480:raise ValueError('Centered6480 stratum scope changed')
    verify_forecast_files(output,completion['artifacts'])
    verify_forecast_files(runs/p['outer_run_name'],outer_gate['completed_forecast_groups'])
    atomic_json(output/'summary.json',summary);table(output/'example_channel_scores.csv',rows);table(output/'stratum_scores.csv',strata)
    atomic_json(output/'target_access_log.json',{'inner':inner_access,'outer':outer_access})
    result={'status':'completed_centered_uncertainty_screen_v2','identity_sha256':sha256(output/'identity.json'),'protocol_sha256':protocol_sha,
        'base_weight_parameters_sha256':p['base_weight_parameters_sha256'],'interval_parameters_sha256':sha256(output/'interval_parameters.json'),
        'runtime_contracts':runtime,'source_inner_groups_verified':85,'source_outer_groups_verified':20,'new_forecast_groups':15,
        'inner_target_views':628,'outer_target_views':630,'combined_case_scores':12960,'combined_stratum_scores':6480,
        'base_weights_refitted':False,'inner_interval_adjustments_fitted':True,'outer_interval_refitting_performed':False,
        'point_forecast_changed':False,'optimizer_steps':0,'new_reverse_draws':0,'final_model_selected':False,'confidence_intervals_computed':False,
        'outer630_is_reused_exploratory_development':True,'validation_used':False,'final_test_used':False,
        'output_artifacts':[{'path':name,'sha256':sha256(output/name)} for name in OUTPUTS],
        'report':str(output/'report.json'),'results_archive':str(output/'results.zip')}
    atomic_json(output/'report.json',result);package_results(output,result);return result
