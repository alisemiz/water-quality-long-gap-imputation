"""CPU-only frozen outer TRAIN evaluation; no weight or interval refitting."""
import csv,json,math,platform,zipfile
from pathlib import Path
from unittest.mock import patch
from collections import defaultdict
from station_holdout_development_v1 import read_json,sha256,atomic_json
from hybrid_outer_application_v1 import PROTOCOL_REL,FREEZE_REL,INNER_REL,METHODS,outer_contexts,verify_source_predictions,generate_forecasts,verify_forecast_files,OuterTargets
from hybrid_quantile_pool_development_v1 import COMPONENTS,METRICS,score,aggregate
from hybrid_inner_development_io_v1 import validate_target_source
from multistation_dataset import CHANNEL_CODES,parse_utc
from station_holdout_prediction_artifacts_v1 import target_layout

OUTPUTS=('identity.json','protocol.json','rules_freeze.json','pipeline_parameters.json','source_gate.json','prediction_completion.json',
    'summary.json','example_channel_scores.csv','stratum_scores.csv','target_access_log.json')

def preflight(root,payload):
    root,payload=Path(root),Path(payload);p=read_json(payload/PROTOCOL_REL)
    if p['protocol_id']!='hybrid_outer_evaluation_v1' or p['status']!='frozen_before_outer_targets' or p['hybrid_refitting_permitted'] or p['new_reverse_draws'] or p['optimizer_steps'] or p['validation_used'] or p['final_test_access_permitted']:raise ValueError('Outer evaluation scope differs')
    for name,expected in p['payload_dependency_sha256'].items():
        if sha256(payload/name)!=expected:raise ValueError('Outer evaluation payload changed: '+name)
    for name,expected in p['frozen_dependency_sha256'].items():
        if sha256(root/name)!=expected:raise ValueError('Frozen original dependency changed: '+name)
    if sha256(payload/INNER_REL/'pipeline_parameters.json')!=p['pipeline_parameters_sha256'] or sha256(payload/FREEZE_REL)!=p['rules_freeze_sha256']:raise ValueError('Frozen inner rules changed')
    contexts=outer_contexts(root,payload)
    inner=set(read_json(payload/INNER_REL/'target_access_log.json')['allowed_source_indices'])
    outer={m['source_dataset_index'] for c in contexts for m in c['metas']}
    if len(outer)!=630 or inner&outer:raise PermissionError('Outer630/inner628 scope differs')
    return p,contexts

def common_meta(context,meta,code,data):
    fold=context['spec'].fold_id;codes=[key[3] for key,index in target_layout(meta)];indices=[i for i,c in enumerate(codes) if c==code]
    availability=data[fold,'interpolation'][1][meta['example_id']][indices]
    if not all(v==availability[0] for v in availability):raise ValueError('Partial interpolation outer support')
    return {'outer_id':fold,'station_id':meta['station_id'],'example_id':meta['example_id'],'parameter_code':code,
        'window_family':meta['window_family'],'pattern_id':meta['pattern_id'],'duration':meta['masked_steps_per_channel'],
        'target_cell_count':len(indices),'interpolation_common_support':bool(availability[0])}

def frozen_reference_scores(payload,contexts,data,protocol):
    path=Path(payload)/protocol['reference_scores'];mapping={'v':'absolute_v','deterministic_tcn':'absolute_tcn',
        'anchor_v':'anchor_v','anchor_tcn':'anchor_tcn','interpolation':'interpolation'}
    expected={(c['spec'].fold_id,m['example_id'],code): (c,m) for c in contexts for m in c['metas'] for code in m['parameter_codes']}
    rows=[];seen=set()
    with path.open(encoding='utf-8',newline='') as handle:
        for old in csv.DictReader(handle):
            if old['model'] not in mapping:continue
            key=old['fold_id'],old['example_id'],old['parameter_code'];component=mapping[old['model']]
            if key not in expected or (*key,component) in seen:raise ValueError('Frozen reference score scope differs')
            seen.add((*key,component));context,meta=expected[key];base=common_meta(context,meta,key[2],data)
            available=old['available']=='True';iqr=context['entry']['metric_normalizer_iqr_by_channel'][key[2]]
            if old['station_id']!=base['station_id'] or int(old['selected_target_cell_count'])!=base['target_cell_count'] or float(old['fit_iqr_raw'])!=iqr or available!=(component!='interpolation' or base['interpolation_common_support']):raise ValueError('Reference target/support/IQR differs')
            rename={'bias_iqr':'signed_bias_iqr','bias_raw':'signed_bias_raw'}
            rows.append({**base,'method':component,'available':available,**{k:float(old[rename.get(k,k)]) if old[rename.get(k,k)]!='' else None for k in METRICS}})
    if len(rows)!=5400 or len(seen)!=5400:raise ValueError('Need5400 unchanged five-component reference score rows')
    return rows

def score_frozen_forecasts(np,root,payload,contexts,data,forecasts,completion,protocol):
    from multistation_dataset import MultistationMaskedDataset
    base=MultistationMaskedDataset(Path(root),'train');allowed={m['source_dataset_index'] for c in contexts for m in c['metas']}
    guard=OuterTargets(base.loss_targets_at,allowed,completion);rows=[]
    with patch.object(base,'loss_targets_at',side_effect=guard),patch.object(MultistationMaskedDataset,'__getitem__',side_effect=PermissionError('Outer full examples forbidden')):
        for context in contexts:
            fold=context['spec'].fold_id
            for meta in context['metas']:
                validate_target_source(base,meta);raw,mask=base.loss_targets_at(meta['source_dataset_index']);layout=target_layout(meta)
                offset=int((parse_utc(meta['mask_start_utc'])-parse_utc(meta['window_start_utc'])).total_seconds()//900)
                flat=np.asarray([offset*5+index for key,index in layout],dtype=np.int64)
                if set(flat.tolist())!={i for i,flag in enumerate(mask) if flag}:raise ValueError('Outer target mask/layout differs')
                y=np.frombuffer(raw,dtype=np.float64)[flat]
                if not np.isfinite(y).all():raise ValueError('Nonfinite outer eligible target')
                codes=[key[3] for key,index in layout]
                for code in CHANNEL_CODES:
                    indices=[i for i,c in enumerate(codes) if c==code]
                    if not indices:continue
                    common=common_meta(context,meta,code,data);iqr=context['entry']['metric_normalizer_iqr_by_channel'][code]
                    for method in METHODS:rows.append({**common,'method':method,'available':True,
                        **score(np,y[indices],forecasts[fold,method][meta['example_id']][indices],iqr,probabilistic=True)})
            print(f'Scored frozen outer hybrid: {fold}; rules remain unchanged.',flush=True)
    if len(guard.opened)!=630 or len(rows)!=4320:raise ValueError('Outer score scope differs')
    rows=frozen_reference_scores(payload,contexts,data,protocol)+rows
    return rows,{'unique_outer_target_views':630,'allowed_source_indices':sorted(allowed),'opened_source_indices':guard.opened,
        'all_forecasts_completed_before_targets':True,'inner_targets_reopened':False,'validation_used':False,'final_test_used':False}

def build_summary(rows,protocol):
    strata,base=aggregate(rows);folds=base['inner_development_station_macro'];core=set(protocol['core_outer_fold_ids'])
    normalized=[m for m in METRICS if m not in ('mae_raw','bias_raw')]
    def avg(values):
        values=[v for v in values if v is not None];return math.fsum(values)/len(values) if values else None
    def macro(selected,metrics):return {m:avg(r[m] for r in selected) for m in metrics}
    method_names=sorted({r['method'] for r in rows});core_macro=[]
    for method in method_names:core_macro.append({'method':method,**macro([r for r in folds if r['method']==method and r['outer_id'] in core],normalized)})
    by_group=[]
    for family in ('short','medium','long'):
        for code in CHANNEL_CODES:
            for method in method_names:
                selected=[r for r in strata if r['window_family']==family and r['parameter_code']==code and r['method']==method and r['outer_id'] in core]
                per_fold=[macro([r for r in selected if r['outer_id']==fold],METRICS) for fold in sorted(core)]
                by_group.append({'window_family':family,'parameter_code':code,'method':method,**macro(per_fold,METRICS)})
    common=base['common_interpolation_support_station_macro'];common_core=[{'method':m,**macro([r for r in common if r['outer_id'] in core and r['method']==m],normalized)} for m in method_names]
    interpolation=next(r for r in common_core if r['method']=='interpolation')
    contrasts=[{'method':m,'reference':'interpolation','paired_core_macro_nmae_difference':next(r for r in common_core if r['method']==m)['nmae']-interpolation['nmae'],
        'confidence_interval_computed':False} for m in METHODS]
    summary={'core_equal_four_station_macro':core_macro,'fold_metrics':[{k:v for k,v in r.items() if k not in ('mae_raw','bias_raw')} for r in folds],
        'bad_river_supplemental':[r for r in folds if r['outer_id'] not in core],
        'core_by_family_channel':by_group,'common_interpolation_support_core_macro':common_core,'descriptive_paired_point_contrasts':contrasts,
        'reference_scores_reused':True,'weight_or_interval_refitting_performed':False,'confidence_intervals_computed':False,
        'outer630_is_reused_exploratory_development':True,'new_station_population_claim':False,'final_model_selected':False}
    return summary,strata

def table(path,rows):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w',encoding='utf-8',newline='') as handle:
        w=csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    temporary.replace(path)

def package_results(output,report):
    output=Path(output)
    if [a['path'] for a in report['output_artifacts']]!=list(OUTPUTS):raise ValueError('Outer result allowlist differs')
    temporary=output/'results.zip.tmp'
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in ('report.json',*OUTPUTS):z.write(output/name,arcname=name)
    temporary.replace(output/'results.zip')

def run(root,payload,output_dir,*,preflight_only=False):
    root,payload,runs=Path(root).resolve(),Path(payload).resolve(),Path(output_dir).resolve();p,contexts=preflight(root,payload)
    if preflight_only:return {'status':'passed_hybrid_outer_evaluation_preflight_v1','outer_masks':630,'frozen_pipelines':2,'optimizer_steps':0,'outer_targets_accessed':False}
    import numpy as np
    from run_hybrid_inner_development_v1 import runtime_checks
    if np.__version__!='2.1.3' or not platform.python_version().startswith('3.13.'):raise RuntimeError('Use existing Colab Python3.13.x / NumPy2.1.3; no Torch/CUDA installation')
    runtime=runtime_checks(np);protocol_sha=sha256(payload/PROTOCOL_REL);p={**p,'protocol_sha256':protocol_sha}
    output=runs/('hybrid_outer_evaluation_v1_'+protocol_sha[:12])
    if root==output or root in output.parents or payload==output or payload in output.parents:raise ValueError('Outer output must be separate')
    identity={'contract_id':'hybrid_outer_evaluation_run_v1','protocol_sha256':protocol_sha,'payload_manifest_sha256':sha256(payload/'payload_manifest.json'),
        'rules_freeze_sha256':p['rules_freeze_sha256'],'pipeline_parameters_sha256':p['pipeline_parameters_sha256'],
        'environment':{'python':platform.python_version(),'numpy':np.__version__,'device':'cpu'}}
    if (output/'identity.json').exists() and read_json(output/'identity.json')!=identity:raise ValueError('Outer run identity differs')
    atomic_json(output/'identity.json',identity)
    for src,dst in ((PROTOCOL_REL,'protocol.json'),(FREEZE_REL,'rules_freeze.json'),(INNER_REL+'/pipeline_parameters.json','pipeline_parameters.json')):
        raw=(payload/src).read_bytes();path=output/dst
        if path.exists() and path.read_bytes()!=raw:raise ValueError('Frozen outer output definition changed')
        path.write_bytes(raw)
    parameters=read_json(output/'pipeline_parameters.json')
    print('Verifying25 original outer prediction inputs and20 FIT4 checkpoint byte hashes. Outer targets sealed.',flush=True)
    data,source_gate=verify_source_predictions(np,payload,runs,contexts,p);atomic_json(output/'source_gate.json',source_gate)
    with patch('hybrid_quantile_pool_development_v1.fit_group',side_effect=PermissionError('Refitting forbidden during outer evaluation')):
        forecasts,completion=generate_forecasts(np,output,contexts,data,parameters,p,source_gate)
        verify_forecast_files(output,completion['artifacts'])
        if (output/'report.json').exists():
            old=read_json(output/'report.json')
            if old['identity_sha256']!=sha256(output/'identity.json') or any(sha256(output/a['path'])!=a['sha256'] for a in old['output_artifacts']):raise ValueError('Completed outer outputs changed')
            package_results(output,old);return old
        print('All20 frozen hybrid forecast groups hashed. Opening only the630 outer TRAIN target views.',flush=True)
        rows,access=score_frozen_forecasts(np,root,payload,contexts,data,forecasts,completion,p)
    summary,strata=build_summary(rows,p)
    if len(rows)!=9720 or len(strata)!=4860 or any(sum(r['outer_id']==c['spec'].fold_id and r['method']==method for r in strata)!=108 for c in contexts for method in (*COMPONENTS,*METHODS)):raise ValueError('Outer108 selected-stratum score grid differs')
    for src in source_gate['prediction_inputs']:
        if sha256(src['csv_path'])!=src['csv_sha256'] or sha256(src['manifest_path'])!=src['manifest_sha256']:raise ValueError('Source predictions changed during outer scoring')
    for src in source_gate['checkpoints']:
        if sha256(src['path'])!=src['sha256']:raise ValueError('Source checkpoint changed during outer scoring')
    if sha256(output/'pipeline_parameters.json')!=p['pipeline_parameters_sha256']:raise ValueError('Outer scoring altered frozen rules')
    verify_forecast_files(output,completion['artifacts'])
    atomic_json(output/'summary.json',summary);table(output/'example_channel_scores.csv',rows);table(output/'stratum_scores.csv',strata);atomic_json(output/'target_access_log.json',access)
    result={'status':'completed_hybrid_outer_evaluation_v1','identity_sha256':sha256(output/'identity.json'),'protocol_sha256':protocol_sha,
        'pipeline_parameters_sha256':p['pipeline_parameters_sha256'],'rules_freeze_sha256':p['rules_freeze_sha256'],'runtime_contracts':runtime,
        'source_prediction_groups_verified':25,'source_checkpoint_bytes_verified':20,'new_hybrid_forecast_groups':20,'selected_outer_target_views':630,
        'reused_reference_case_scores':5400,'new_hybrid_case_scores':4320,'combined_case_scores':9720,'combined_stratum_scores':4860,
        'hybrid_weights_refitted':False,'interval_adjustments_refitted':False,'optimizer_steps':0,'new_reverse_draws':0,
        'core_station_count':4,'bad_river_reported_separately':True,'outer630_is_reused_exploratory_development':True,
        'confidence_intervals_computed':False,'final_model_selected':False,'validation_used':False,'final_test_used':False,
        'output_artifacts':[{'path':name,'sha256':sha256(output/name)} for name in OUTPUTS],
        'report':str(output/'report.json'),'results_archive':str(output/'results.zip')}
    atomic_json(output/'report.json',result);package_results(output,result);return result
