"""CPU-only nested hybrid preparation: no model fitting or synthetic target views."""
import json,platform,zipfile
from pathlib import Path
from unittest.mock import patch
from multistation_dataset import CHANNEL_CODES
from station_holdout_development_v1 import read_json,sha256,digest_json,atomic_json
from station_holdout_pilot_contract_v1 import metadata_train
from hybrid_nested_data_v1 import (
    PLAN_REL,PROTOCOL_REL,nested_pools,new_evaluation_selection,fit3_schedule,fit_robust3,Fit3Scaler)

def source_identity(root):
    root=Path(root)
    return {name:sha256(root/name) for name in (
        'data/processed/multistation_v1/manifest.json','data/processed/masks_multistation_v1/manifest.json')}

def metadata_plan(root,payload):
    root,payload=Path(root),Path(payload);base=metadata_train(root)
    plan=read_json(payload/PLAN_REL);identity=source_identity(root)
    pools,assignments=nested_pools(base,plan,identity)
    pilot=read_json(payload/'configs/modeling/interpolation_anchor_pilot_protocol_v1.json')
    diagnostic=read_json(payload/'configs/modeling/residual_anchor_train_diagnostic_selection_v2.json')
    excluded={e['source_dataset_index'] for f in pilot['folds']
              for e in read_json(payload/f['evaluation_selection'])['examples']}
    excluded.update(e['source_dataset_index'] for e in diagnostic['selected_cases'])
    selections=new_evaluation_selection(base,excluded)
    all_new={e['source_dataset_index'] for r in selections.values() for e in r['examples']}
    if len(all_new)!=628 or all_new&excluded:raise ValueError('New nested mask scope/support or old-ID exclusion differs')
    return pools,assignments,selections,excluded

def static_preflight(root,payload):
    root,payload=Path(root).resolve(),Path(payload).resolve();p=read_json(payload/PROTOCOL_REL)
    if p['protocol_id']!='hybrid_nested_preparation_v1' or p['status']!='frozen_preparation_only':
        raise ValueError('Nested preparation protocol not frozen')
    if any(p[k] for k in ('optimizer_steps','synthetic_target_views_permitted','validation_used','final_test_access_permitted','hybrid_weights_fitted')):
        raise ValueError('Preparation model/target access gate differs')
    for name,expected in p['frozen_dependency_sha256'].items():
        if sha256(root/name)!=expected:raise ValueError('Original frozen dependency changed: '+name)
    for name,expected in p['payload_dependency_sha256'].items():
        if sha256(payload/name)!=expected:raise ValueError('Preparation payload changed: '+name)
    for name,expected in p['source_identity'].items():
        if sha256(root/name)!=expected:raise ValueError('Source manifest changed')
    pools,assignments,selections,excluded=metadata_plan(root,payload)
    if sorted(pools)!=p['expected_pool_ids'] or assignments!=p['nested_assignments']:
        raise ValueError('Nested pool/outer/inner partition changed')
    if {sid:digest_json(r) for sid,r in selections.items()}!=p['station_selection_content_sha256']:
        raise ValueError('Metadata-only nested selections changed')
    return p,pools,assignments,selections

def validate_pool(folder,view,identity_sha,protocol_sha,*,seed):
    folder=Path(folder);path=folder/'pool_completion.json'
    if not path.exists():return None
    marker=read_json(path)
    expected={'contract_id':'hybrid_fit3_preparation_pool_v1','preparation_identity_sha256':identity_sha,
              'protocol_sha256':protocol_sha,'pool_id':view.pool_id,'fit_view_identity_sha256':view.identity_sha256,
              'fit_station_ids':list(view.station_ids),'excluded_station_ids':sorted(set(view.base.stations)-set(view.station_ids)),
              'model_training_performed':False,'synthetic_target_views_opened':0}
    if any(marker.get(k)!=v for k,v in expected.items()):raise ValueError('Prepared pool binding differs')
    if marker['scaler_sha256']!=sha256(folder/'scaler.json') or marker['schedule_sha256']!=sha256(folder/'schedule.json'):
        raise ValueError('Prepared pool bytes changed')
    scaler=Fit3Scaler.from_report(folder/'scaler.json',view,marker['scaler_sha256'])
    schedule=read_json(folder/'schedule.json')
    if schedule!=fit3_schedule(view,steps=2000,batch_size=2,seed=seed):
        raise ValueError('Prepared schedule differs from frozen deterministic metadata procedure')
    if schedule['fit_view_identity_sha256']!=view.identity_sha256 or schedule['role']!='hybrid_fit3' or len(schedule['batches'])!=2000:
        raise ValueError('Prepared FIT3 candidate schedule differs')
    for position,batch in enumerate(schedule['batches']):
        if batch['batch_index']!=position or len(batch['examples'])!=2:raise ValueError('Prepared candidate batch differs')
        for item in batch['examples']:
            meta=view.metadata_at(item['view_index'])
            if meta['window_family']!=batch['window_family'] or any(meta[k]!=item[k] for k in ('source_dataset_index','station_id','example_id')):
                raise ValueError('Prepared candidate schedule crossed a FIT3 boundary')
    return marker

def zip_results(output,report):
    output=Path(output);temporary=output/'results.zip.tmp'
    names=[r['path'] for r in report['output_artifacts']]
    if len(names)!=len(set(names)) or any(Path(n).is_absolute() or '..' in Path(n).parts or chr(92) in n or ':' in n for n in names):
        raise ValueError('Unsafe preparation result file')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in ('report.json',*names):z.write(output/name,arcname=name)
    temporary.replace(output/'results.zip')

def run(root,payload,output_dir,*,preflight_only=False):
    root,payload,runs=Path(root).resolve(),Path(payload).resolve(),Path(output_dir).resolve()
    print('Checking frozen TRAIN and 20 nested assignments / 10 unique FIT3 pools...',flush=True)
    p,metadata_pools,assignments,selections=static_preflight(root,payload)
    if preflight_only:
        return {'status':'passed_hybrid_nested_preparation_preflight_v1','unique_fit3_pool_count':10,
            'nested_assignment_count':20,'new_selection_mask_count':628,'optimizer_steps':0,
            'synthetic_target_views_opened':0,'validation_used':False,'final_test_used':False}
    from multistation_dataset import MultistationMaskedDataset
    protocol_sha=sha256(payload/PROTOCOL_REL);output=runs/('hybrid_nested_preparation_v1_'+protocol_sha[:12])
    if root==output or root in output.parents or payload==output or payload in output.parents:raise ValueError('Preparation output must be separate')
    identity={'contract_id':'hybrid_nested_preparation_run_v1','protocol_sha256':protocol_sha,
        'payload_manifest_sha256':sha256(payload/'payload_manifest.json'),'source_identity':p['source_identity'],
        'environment':{'python':platform.python_version(),'implementation':platform.python_implementation(),'device':'cpu'}}
    if (output/'identity.json').exists() and read_json(output/'identity.json')!=identity:raise ValueError('Preparation run identity differs')
    atomic_json(output/'identity.json',identity);identity_sha=sha256(output/'identity.json')
    (output/'protocol.json').write_bytes((payload/PROTOCOL_REL).read_bytes())
    print('Loading frozen TRAIN once. Scaler fitting uses only each pool three-station allowlist; synthetic target APIs stay sealed.',flush=True)
    base=MultistationMaskedDataset(root,'train')
    pools,real_assignments=nested_pools(base,read_json(payload/PLAN_REL),source_identity(root))
    if real_assignments!=assignments or {k:v.identity_sha256 for k,v in pools.items()}!={k:v.identity_sha256 for k,v in metadata_pools.items()}:
        raise ValueError('Real source loader and metadata partition differ')
    paths=['identity.json','protocol.json','nested_manifest.json']
    for sid,selection in selections.items():
        relative=f'selections/{sid}.json';atomic_json(output/relative,selection);paths.append(relative)
    records=[];resumed=0
    deny=PermissionError('Synthetic target views/full examples are forbidden during nested preparation')
    with patch.object(MultistationMaskedDataset,'__getitem__',side_effect=deny),patch.object(base,'loss_targets_at',side_effect=deny):
        for number,(pool_id,view) in enumerate(sorted(pools.items())):
            folder=output/'pools'/pool_id
            marker=validate_pool(folder,view,identity_sha,protocol_sha,seed=20261210+number)
            if marker is None:
                if (output/'report.json').exists():raise ValueError('A completed preparation is missing a pool; restore its files')
                report=fit_robust3(view,progress=lambda code,n:print(f'{pool_id}: {code}, {n} unique eligible FIT cells.',flush=True))
                schedule=fit3_schedule(view,steps=2000,batch_size=2,seed=20261210+number)
                atomic_json(folder/'scaler.json',report);atomic_json(folder/'schedule.json',schedule)
                marker={'contract_id':'hybrid_fit3_preparation_pool_v1','preparation_identity_sha256':identity_sha,
                    'protocol_sha256':protocol_sha,'pool_id':pool_id,'fit_view_identity_sha256':view.identity_sha256,
                    'fit_station_ids':list(view.station_ids),'excluded_station_ids':sorted(set(base.stations)-set(view.station_ids)),
                    'scaler_sha256':sha256(folder/'scaler.json'),'schedule_sha256':sha256(folder/'schedule.json'),
                    'model_training_performed':False,'synthetic_target_views_opened':0}
                atomic_json(folder/'pool_completion.json',marker)
                validate_pool(folder,view,identity_sha,protocol_sha,seed=20261210+number)
            else:resumed+=1
            records.append(marker)
            paths.extend(f'pools/{pool_id}/{name}' for name in ('scaler.json','schedule.json','pool_completion.json'))
            print(f'Nested FIT3 pools prepared: {len(records)}/10 (resumed {resumed}); no model training.',flush=True)
    nested={'contract_id':'hybrid_nested_development_preparation_v1','source_role':'train',
        'preparation_identity_sha256':identity_sha,'source_identity':p['source_identity'],
        'pool_records':records,'nested_assignments':assignments,
        'station_selections':{sid:{'path':f'selections/{sid}.json','sha256':sha256(output/f'selections/{sid}.json'),
            'example_count':r['example_count'],'supported_stratum_count':r['supported_stratum_count']} for sid,r in selections.items()},
        'selection_role':'inner_oof_development_only','original_outer_evaluation_mask_count':630,
        'outer_evaluation_references':p['outer_evaluation_references'],
        'unavailable_inner_strata':[
            {'station_id':sid,**g} for sid,r in selections.items() for g in r['strata'] if g['selected_count']==0],
        'unique_fit3_pool_count':10,'nested_assignment_count':20,'prior_scored_or_diagnostic_mask_id_intersection':0,
        'fresh_model_training_required':True,'existing_outer_fit4_checkpoints_permitted_for_inner_oof':False,
        'new_selection_is_exploratory_not_untouched_test':True,'hybrid_weights_fitted':False,
        'optimizer_steps':0,'synthetic_target_views_opened':0,'validation_used':False,'final_test_used':False}
    atomic_json(output/'nested_manifest.json',nested)
    for name,expected in p['frozen_dependency_sha256'].items():
        if sha256(root/name)!=expected:raise ValueError('Original dependency changed during preparation')
    split=read_json(root/'data/processed/multistation_v1/manifest.json')
    for entry in split['stations']:
        if entry['role']=='train':
            # The original loader checked each file on load; verify bytes again.
            path=root/entry['output_csv'].replace(chr(92),'/')
            if sha256(path)!=entry['output_sha256']:raise ValueError('TRAIN CSV changed during preparation')
    completed=output/'report.json'
    result={'status':'completed_hybrid_nested_preparation_v1','identity_sha256':identity_sha,'protocol_sha256':protocol_sha,
        'unique_fit3_pool_count':10,'nested_assignment_count':20,'new_selection_mask_count':628,
        'unavailable_inner_stratum_count':1,'original_outer_evaluation_mask_count':630,
        'resumed_pool_count':resumed,'pool_records':records,'source_role':'train','scaler_candidate':'robust_iqr_global_pooled',
        'source_data_and_masks_modified':False,'optimizer_steps':0,'new_model_training_started':False,
        'synthetic_target_views_opened':0,'hybrid_weights_fitted':False,'validation_used':False,'final_test_used':False,
        'output_artifacts':[{'path':name,'sha256':sha256(output/name)} for name in paths],
        'report':str(completed),'results_archive':str(output/'results.zip')}
    if completed.exists():
        old=read_json(completed)
        if old['identity_sha256']!=identity_sha or old['output_artifacts']!=result['output_artifacts']:
            raise ValueError('Completed nested preparation artifacts changed')
        result=old
    else:atomic_json(completed,result)
    zip_results(output,result)
    return result
