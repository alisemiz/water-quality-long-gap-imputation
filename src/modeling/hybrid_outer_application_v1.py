"""Apply exact inner-learned rules to existing FIT4 predictions without targets."""
import copy,csv
from pathlib import Path
from station_holdout_development_v1 import PLAN_REL as OLD_PLAN,FoldSpec,DevelopmentView,read_json,sha256,atomic_json
from station_holdout_pilot_contract_v1 import metadata_train,verified_checkpoint_marker,checkpoint_binding as absolute_binding
from interpolation_anchor_pilot_contract_v1 import checkpoint_binding as anchor_binding
from hybrid_inner_development_io_v1 import read_predictions
from hybrid_quantile_pool_development_v1 import COMPONENTS,pool_quantiles,adjust_intervals
from station_holdout_prediction_artifacts_v1 import header,verify_csv,target_layout

PROTOCOL_REL='configs/modeling/hybrid_outer_evaluation_protocol_v1.json'
FREEZE_REL='configs/modeling/hybrid_outer_rules_freeze_v1.json'
INNER_REL='data/interim/modeling/reports/hybrid_inner_development_v1'
METHODS=('point_pool_raw','point_pool_adjusted','generative_pool_raw','generative_pool_adjusted')

def outer_contexts(root,payload):
    root,payload=Path(root),Path(payload);base=metadata_train(root)
    pilot=read_json(payload/'configs/modeling/interpolation_anchor_pilot_protocol_v1.json');out=[]
    for entry in pilot['folds']:
        spec=FoldSpec.from_plan(root,base,entry['fold_id'],plan_path=payload/OLD_PLAN);held=DevelopmentView(base,spec,'heldout');metas=[]
        for chosen in read_json(payload/entry['evaluation_selection'])['examples']:
            m=held.metadata_at(chosen['view_index'])
            if any(m[k]!=v for k,v in chosen.items() if k!='view_index'):raise ValueError('Outer selection metadata differs')
            sid,record=base.examples[m['source_dataset_index']]
            metas.append({**copy.deepcopy(record),'station_id':sid,'source_dataset_index':m['source_dataset_index'],'hybrid_role':'outer_visible_application'})
        out.append({'entry':entry,'spec':spec,'held':held,'metas':metas})
    if sum(len(c['metas']) for c in out)!=630 or sum(sum(m['masked_steps_per_channel']*len(m['parameter_codes']) for m in c['metas']) for c in out)!=510360:raise ValueError('Original630 outer support changed')
    return out

def verify_source_predictions(np,payload,runs,contexts,protocol):
    payload,runs=Path(payload),Path(runs);data={};proof=[];checkpoint_proof=[]
    for source in protocol['source_sets']:
        config=read_json(payload/source['scoring_protocol']);generation=read_json(payload/source['generation_protocol'])
        report=read_json(payload/config['prediction_report']);run=runs/config['prediction_run_name']
        for name,key in (('report.json','prediction_report_sha256'),('identity.json','prediction_identity_sha256'),('completion.json','completion_manifest_sha256')):
            if sha256(run/name)!=config[key]:raise ValueError('Original prediction run identity/completion changed')
        if read_json(run/'completion.json')!=read_json(payload/config['expected_completion']):raise ValueError('Original completed prediction manifest changed')
        expected=read_json(payload/config['expected_manifests']);training=read_json(payload/generation['training_report']);train_run=runs/generation['training_run_name']
        if sha256(train_run/'report.json')!=generation['training_report_sha256'] or sha256(train_run/'identity.json')!=generation['training_identity_sha256']:raise ValueError('Original FIT4 training run changed')
        for context in contexts:
            fold=context['entry'];spec=context['spec'];metas=context['metas']
            for component,old_kind in source['components'].items():
                item=next(a for a in report['artifacts'] if (a['fold_id'],a['model'])==(spec.fold_id,old_kind))
                relative=f'{spec.fold_id}/{old_kind}/prediction_manifest.json'
                if item['prediction_manifest']!=relative:raise ValueError('Unexpected original prediction path')
                path=run/relative;manifest=read_json(path);known=expected[relative]
                if sha256(path)!=item['prediction_manifest_sha256']:raise ValueError('Original prediction manifest bytes changed')
                if known['full_manifest'] is not None:
                    if manifest!=known['full_manifest']:raise ValueError('Original manifest lineage differs')
                elif any(manifest.get(k)!=v for k,v in known['known_fields'].items()):raise ValueError('Original manifest known lineage differs')
                if manifest['prediction_csv']!='predictions.csv' or sha256(path.parent/'predictions.csv')!=item['prediction_csv_sha256'] or manifest['prediction_csv_sha256']!=item['prediction_csv_sha256']:raise ValueError('Original prediction CSV bytes changed')
                checked=verify_csv(path.parent/'predictions.csv',metas,old_kind if source['family']=='absolute' else 'v' if old_kind=='anchor_v' else 'deterministic_tcn')
                if checked!=manifest['csv_checks'] or checked['row_count']!=item['prediction_row_count'] or checked['available_row_count']!=item['available_row_count']:raise ValueError('Original prediction support differs')
                values,availability=read_predictions(np,path.parent/'predictions.csv',metas,component);data[spec.fold_id,component]=(values,availability)
                proof.append({'fold_id':spec.fold_id,'component':component,'manifest_path':str(path),'manifest_sha256':sha256(path),
                    'csv_path':str(path.parent/'predictions.csv'),'csv_sha256':item['prediction_csv_sha256']})
                if component!='interpolation':
                    record=next(r for r in training['records'] if (r['fold_id'],r['model'])==(spec.fold_id,old_kind))
                    binding=(absolute_binding if source['family']=='absolute' else anchor_binding)(generation['pilot_protocol_sha256'],generation['training_identity_sha256'],spec,old_kind,fold['fit_schedule_sha256'],fold['scaler_report_sha256'],2000)
                    marker=verified_checkpoint_marker(train_run/spec.fold_id/old_kind,binding)
                    if marker is None or marker['step']!=2000 or marker['checkpoint_file']!='checkpoint_0002000.pt' or marker['checkpoint_sha256']!=record['checkpoint_sha256']:raise ValueError('Original FIT4 checkpoint bytes/marker changed')
                    checkpoint_proof.append({'path':str(train_run/spec.fold_id/old_kind/marker['checkpoint_file']),'sha256':marker['checkpoint_sha256']})
                print(f'Original outer inputs verified: {len(proof)}/25; all outer targets sealed.',flush=True)
    if len(proof)!=25 or len(checkpoint_proof)!=20:raise ValueError('Need25 source predictions and20 FIT4 checkpoints')
    return data,{'prediction_inputs':proof,'checkpoints':checkpoint_proof,'outer_targets_opened':0}

def apply_case(np,context,meta,data,parameters):
    fold=context['spec'].fold_id;eid=meta['example_id'];layout=target_layout(meta)
    q=np.stack([data[fold,c][0][eid] for c in COMPONENTS],axis=1);support=data[fold,'interpolation'][1][eid]
    result={m:np.empty((len(layout),5),dtype=np.float64) for m in METHODS}
    codes=[key[3] for key,index in layout]
    for code in ('00010','00095','00300','00400','63680'):
        indices=[i for i,c in enumerate(codes) if c==code]
        if not indices:continue
        available=support[indices]
        if not np.all(available==available[0]):raise ValueError('Partial outer interpolation support')
        record={'q':q[indices],'interpolation_available':bool(available[0])};iqr=context['entry']['metric_normalizer_iqr_by_channel'][code]
        for pipeline in ('point_pool','generative_pool'):
            spec=next(s for s in parameters['pipelines'][pipeline] if (s['outer_id'],s['parameter_code'],s['window_family'])==(fold,code,meta['window_family']))
            if spec['fit_station_ids']!=sorted(context['spec'].fit_station_ids) or meta['station_id'] in spec['fit_station_ids']:raise PermissionError('Outer station entered rule fitting scope')
            raw=pool_quantiles(np,record,[spec['weights'][c] for c in COMPONENTS]);adjusted=adjust_intervals(np,raw,iqr,spec['delta50_iqr'],spec['delta90_iqr'])
            if not np.array_equal(raw[:,2],adjusted[:,2]):raise AssertionError('Outer interval adjustment changed q50')
            result[pipeline+'_raw'][indices]=raw;result[pipeline+'_adjusted'][indices]=adjusted
    return result

def commit_forecast_group(np,folder,metas,values,binding,*,run_completed=False):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);path=folder/'predictions.csv';manifest_path=folder/'prediction_manifest.json'
    if manifest_path.exists():
        manifest=read_json(manifest_path)
        if manifest['binding']!=binding or sha256(path)!=manifest['prediction_csv_sha256'] or verify_csv(path,metas,'v')!=manifest['csv_checks'] or manifest['outer_targets_accessed']:raise ValueError('Committed outer forecast changed')
    else:
        if run_completed:raise ValueError('Completed outer forecasts missing a group; restore artifacts')
        temporary=folder/'predictions.csv.tmp'
        with temporary.open('w',encoding='utf-8',newline='') as handle:
            writer=csv.writer(handle,lineterminator='\n');writer.writerow(header('v'))
            for meta in metas:
                for (key,index),row in zip(target_layout(meta),values[meta['example_id']]):writer.writerow([*key,*[float(v) for v in row]])
        checked=verify_csv(temporary,metas,'v');temporary.replace(path)
        manifest={'contract_id':'target_free_outer_hybrid_forecasts_v1','binding':binding,'prediction_csv_sha256':sha256(path),'csv_checks':checked,'outer_targets_accessed':False}
        atomic_json(manifest_path,manifest)
    return manifest,read_predictions(np,path,metas,'anchor_v')[0]

def generate_forecasts(np,output,contexts,data,parameters,protocol,source_gate):
    output=Path(output);artifacts=[];forecasts={}
    for context in contexts:
        fold=context['spec'].fold_id;metas=context['metas'];results={m['example_id']:apply_case(np,context,m,data,parameters) for m in metas}
        for method in METHODS:
            folder=output/'forecasts'/fold/method
            binding={'protocol_sha256':protocol['protocol_sha256'],'rules_freeze_sha256':protocol['rules_freeze_sha256'],
                'pipeline_parameters_sha256':protocol['pipeline_parameters_sha256'],'fold_identity':context['spec'].identity(),'method':method,
                'source_gate_sha256':sha256(output/'source_gate.json')}
            manifest_path=folder/'prediction_manifest.json'
            manifest,loaded=commit_forecast_group(np,folder,metas,{m['example_id']:results[m['example_id']][method] for m in metas},binding,
                run_completed=(output/'prediction_completion.json').exists())
            artifacts.append({'fold_id':fold,'method':method,'manifest':str(manifest_path.relative_to(output)).replace(chr(92),'/'),
                'manifest_sha256':sha256(manifest_path),'prediction_csv_sha256':manifest['prediction_csv_sha256'],'row_count':manifest['csv_checks']['row_count']})
            # Scoring always consumes committed CSV values, including resumed groups.
            forecasts[fold,method]=loaded
            print(f'Frozen outer forecast groups saved: {len(artifacts)}/20; outer targets sealed.',flush=True)
    if len(artifacts)!=20 or sum(a['row_count'] for a in artifacts)!=2041440:raise ValueError('Incomplete outer forecast grid')
    completion={'contract_id':'all_target_free_outer_hybrid_forecasts_v1','protocol_sha256':protocol['protocol_sha256'],
        'rules_freeze_sha256':protocol['rules_freeze_sha256'],'pipeline_parameters_sha256':protocol['pipeline_parameters_sha256'],
        'source_prediction_count':25,'source_checkpoint_count':20,'new_forecast_group_count':20,'artifacts':artifacts,
        'selected_outer_mask_count':630,'outer_targets_accessed':False}
    path=output/'prediction_completion.json'
    if path.exists() and read_json(path)!=completion:raise ValueError('Completed outer forecast manifest changed')
    if not path.exists():atomic_json(path,completion)
    return forecasts,completion

class OuterTargets:
    def __init__(self,reader,allowed,completion):
        if completion.get('contract_id')!='all_target_free_outer_hybrid_forecasts_v1' or completion.get('new_forecast_group_count')!=20 or completion.get('source_prediction_count')!=25 or completion.get('source_checkpoint_count')!=20 or completion.get('selected_outer_mask_count')!=630 or completion.get('outer_targets_accessed') is not False:raise PermissionError('All outer forecasts must finish before targets')
        self.reader,self.allowed,self.cache,self.opened=reader,frozenset(allowed),{},[]
        if len(self.allowed)!=630:raise PermissionError('Exactly630 outer masks required')
    def __call__(self,index):
        if type(index) is not int or index not in self.allowed:raise PermissionError('Target outside frozen630 outer masks')
        if index not in self.cache:self.cache[index]=self.reader(index);self.opened.append(index)
        return self.cache[index]

def verify_forecast_files(output,artifacts):
    output=Path(output)
    for a in artifacts:
        path=output/a['manifest']
        if sha256(path)!=a['manifest_sha256']:raise ValueError('New hybrid forecast manifest changed')
        manifest=read_json(path)
        if manifest['outer_targets_accessed'] or manifest['prediction_csv_sha256']!=a['prediction_csv_sha256'] or sha256(path.parent/'predictions.csv')!=a['prediction_csv_sha256']:raise ValueError('New hybrid forecast CSV changed')
