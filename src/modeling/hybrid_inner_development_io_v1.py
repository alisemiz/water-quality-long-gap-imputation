"""Verify every persisted prediction/draw before any selected TRAIN target opens."""
import csv,hashlib,math
from pathlib import Path
from station_holdout_development_v1 import read_json,sha256,atomic_json
from hybrid_inner_prediction_artifacts_v1 import (
    contexts,station_metas,target_layout,case_binding,baseline_binding,verify_draw_file,alias,TRAIN_REPORT_REL)
from station_holdout_prediction_artifacts_v1 import header
from hybrid_inner_components_contract_v1 import PREP_REL
from hybrid_quantile_pool_development_v1 import COMPONENTS
from multistation_dataset import CHANNEL_CODES,parse_utc

def read_predictions(np,path,metas,kind):
    result={};available={}
    with Path(path).open(encoding='utf-8',newline='') as handle:
        rows=csv.reader(handle)
        if next(rows,None)!=header(alias(kind)):raise ValueError('Inner CSV header differs')
        for meta in metas:
            values=[];flags=[]
            for key,index in target_layout(meta):
                row=next(rows,None)
                if row is None or tuple(row[:4])!=key:raise ValueError('Inner CSV canonical target layout differs')
                if kind=='interpolation':
                    if len(row)!=6 or row[5] not in ('0','1') or (row[5]=='0' and row[4]!=''):raise ValueError('Invalid interpolation support')
                    flag=row[5]=='1';v=float(row[4]) if flag else 0.;q=[v]*5
                elif kind.endswith('_v'):
                    if len(row)!=9:raise ValueError('Invalid diffusion CSV width')
                    q=[float(v) for v in row[4:]];flag=True
                else:
                    if len(row)!=5:raise ValueError('Invalid point CSV width')
                    q=[float(row[4])]*5;flag=True
                if not all(math.isfinite(v) for v in q) or q!=sorted(q):raise ValueError('Nonfinite/nonmonotone physical predictions')
                values.append(q);flags.append(flag)
            result[meta['example_id']]=np.asarray(values,dtype=np.float64);available[meta['example_id']]=np.asarray(flags,dtype=bool)
        if next(rows,None) is not None:raise ValueError('Extra prediction rows')
    return result,available

def audit_generation(np,payload,runs,output,protocol,training,pools):
    payload,runs,output=Path(payload),Path(runs),Path(output);ref=protocol['generation'];folder=runs/ref['run_name']
    report=read_json(payload/ref['report']);completion=read_json(folder/'completion.json')
    if sha256(folder/'report.json')!=ref['report_sha256'] or sha256(folder/'identity.json')!=ref['identity_sha256'] or sha256(folder/'completion.json')!=ref['completion_sha256'] or completion['artifacts']!=report['artifacts']:raise ValueError('Drive generation report/identity/completion changed')
    train=read_json(payload/TRAIN_REPORT_REL/'report.json');views=contexts(next(iter(pools.values())).base,pools,training,payload)
    train_run=runs/protocol['training_run_name']
    if sha256(train_run/'report.json')!=protocol['training_report_sha256']:raise ValueError('Drive training report changed')
    for cp in train['records']:
        if sha256(train_run/cp['pool_id']/cp['model']/'checkpoint_0002000.pt')!=cp['checkpoint_sha256']:raise ValueError('Terminal checkpoint bytes changed')
    data={};receipts=[];draw_count=0
    for number,a in enumerate(report['artifacts']):
        manifest_path=folder/a['path'];group=manifest_path.parent
        if sha256(manifest_path)!=a['sha256']:raise ValueError('Inner group manifest changed')
        manifest=read_json(manifest_path);kind=a['model']
        if manifest['binding']!=a['binding'] or manifest['model']!=kind or manifest['example_count']!=a['example_count'] or manifest['heldout_targets_accessed'] or manifest['prediction_csv_sha256']!=a['prediction_csv_sha256'] or sha256(group/'predictions.csv')!=a['prediction_csv_sha256']:raise ValueError('Inner group binding/CSV differs')
        if kind=='interpolation':
            sid=a['binding']['station_id'];view=next(v for v in views if v.assignment['inner_heldout_station_id']==sid);metas=view.metas
            bindings={m['example_id']:baseline_binding(ref['identity_sha256'],m,view.selection_sha) for m in metas}
        else:
            view=next(v for v in views if v.identity()==a['binding']['inner_view']);metas=view.metas;sid=view.assignment['inner_heldout_station_id']
            entry=next(e for e in training['pools'] if e['pool_id']==view.fit.pool_id)
            cp=next(r for r in train['records'] if (r['pool_id'],r['model'])==(view.fit.pool_id,kind))
            bindings={m['example_id']:case_binding(ref['identity_sha256'],view,kind,m,cp,entry['scaler_sha256']) for m in metas}
        if len(manifest['case_records'])!=len(metas):raise ValueError('Group case receipt count differs')
        values,availability=read_predictions(np,group/'predictions.csv',metas,kind)
        row_count=sum(len(v) for v in values.values());available_rows=sum(int(v.sum()) for v in availability.values())
        if row_count!=a['prediction_row_count'] or available_rows!=a['available_row_count'] or manifest['csv_checks']['row_count']!=row_count or manifest['csv_checks']['available_row_count']!=available_rows:raise ValueError('Group row/support counts differ')
        expected_receipt={'status':'passed_target_free_inner_group_audit_v1','protocol_sha256':protocol['protocol_sha256'],
            'generation_report_sha256':ref['report_sha256'],'manifest_sha256':a['sha256'],'case_count':len(metas),
            'draw_quantile_case_checks':len(metas) if kind.endswith('_v') else 0,'target_views_opened':0}
        cache=output/'audit_groups'/f'{number:03d}.json';cached=read_json(cache) if cache.exists() else None
        if cached is not None and cached!=expected_receipt:raise ValueError('Audit cache binding differs')
        concatenation=hashlib.sha256()
        for i,(meta,receipt) in enumerate(zip(metas,manifest['case_records'])):
            eid=meta['example_id'];case=group/'cases'/eid;marker_path=case/'complete.json'
            if receipt['example_id']!=eid or sha256(marker_path)!=receipt['marker_sha256']:raise ValueError('Case marker changed')
            marker=read_json(marker_path)
            if marker['binding']!=bindings[eid] or marker['status']!='completed_hybrid_inner_target_free_case_v1' or marker['heldout_targets_accessed'] or marker['prediction_csv_sha256']!=receipt['prediction_csv_sha256'] or marker['draws']!=receipt['draws']:raise ValueError('Case target/checkpoint binding differs')
            raw=(case/'predictions.csv').read_bytes()
            if hashlib.sha256(raw).hexdigest()!=receipt['prediction_csv_sha256']:raise ValueError('Case CSV bytes changed')
            split=raw.find(b'\n')+1
            if not split:raise ValueError('Case header missing')
            concatenation.update(raw if i==0 else raw[split:])
            if kind.endswith('_v'):
                if verify_draw_file(case/'draws.npy',len(target_layout(meta)))!=receipt['draws']:raise ValueError('Retained draw bytes/header changed')
                draw_count+=1
                if cached is None:
                    draws=np.load(case/'draws.npy',allow_pickle=False)
                    if not np.isfinite(draws).all():raise ValueError('Nonfinite retained draws')
                    params=read_json(payload/entry['scaler_report'])['parameters'];codes=[key[3] for key,index in target_layout(meta)]
                    centers=np.asarray([params[c]['center'] for c in codes]);scales=np.asarray([params[c]['scale'] for c in codes])
                    physical=draws.astype(np.float64)*scales[None,:]+centers[None,:]
                    q=np.quantile(physical,[.05,.25,.5,.75,.95],axis=0,method='linear').T
                    if not np.array_equal(q,values[eid]):raise ValueError('Every-cell physical quantiles do not reconstruct from stored draws')
            elif receipt['draws'] is not None:raise ValueError('Point/baseline fabricated draw files')
        if concatenation.hexdigest()!=a['prediction_csv_sha256']:raise ValueError('Case CSV concatenation differs from group predictions')
        if cached is None:atomic_json(cache,expected_receipt)
        receipts.append({'path':str(cache.relative_to(output)).replace(chr(92),'/'),'sha256':sha256(cache)})
        data[a['path']]=(values,availability)
        print(f'Target-free artifact groups verified: {number+1}/85; selected targets still sealed.',flush=True)
    if draw_count!=5024:raise ValueError('All5024 retained draw files must pass')
    proof={'status':'passed_all_inner_artifacts_before_targets_v1','protocol_sha256':protocol['protocol_sha256'],
        'generation_report_sha256':ref['report_sha256'],'group_count':85,'draw_file_count':5024,
        'checkpoint_byte_hash_count':40,'group_receipts':receipts,'target_views_opened':0,'validation_used':False,'final_test_used':False}
    atomic_json(output/'artifact_audit_completion.json',proof);return data,views,proof

class SelectedInnerTargets:
    def __init__(self,reader,allowed,proof,generation_sha):
        if proof.get('status')!='passed_all_inner_artifacts_before_targets_v1' or proof.get('group_count')!=85 or proof.get('draw_file_count')!=5024 or proof.get('checkpoint_byte_hash_count')!=40 or proof.get('target_views_opened')!=0 or proof.get('generation_report_sha256')!=generation_sha or proof.get('validation_used') is not False or proof.get('final_test_used') is not False:raise PermissionError('No complete target-free audit permit')
        self.reader,self.allowed,self.cache,self.calls=reader,frozenset(allowed),{},[]
        if len(self.allowed)!=628:raise PermissionError('Exactly628 selected inner targets permitted')
    def __call__(self,index):
        if type(index) is not int or index not in self.allowed:raise PermissionError('Target outside628 inner development masks')
        if index not in self.cache:self.cache[index]=self.reader(index);self.calls.append(index)
        return self.cache[index]

def validate_target_source(base,meta):
    sid,record=base.examples[meta['source_dataset_index']]
    if sid!=meta['station_id'] or any(record[k]!=v for k,v in meta.items() if k not in ('station_id','source_dataset_index','hybrid_role')):
        raise ValueError('Real target loader/source metadata differs from audited prediction mask')

def records_after_audit(np,base,data,views,training,payload,proof,generation_sha):
    from unittest.mock import patch
    from multistation_dataset import MultistationMaskedDataset
    original=read_json(Path(payload)/'configs/modeling/interpolation_anchor_pilot_protocol_v1.json')
    iqrs={f['fold_id']:f['metric_normalizer_iqr_by_channel'] for f in original['folds']}
    allowed={m['source_dataset_index'] for v in views for m in v.metas};old_ids={e['source_dataset_index'] for f in original['folds'] for e in read_json(Path(payload)/f['evaluation_selection'])['examples']}
    if allowed&old_ids:raise PermissionError('Old outer630 target ID entered inner fitting')
    guard=SelectedInnerTargets(base.loss_targets_at,allowed,proof,generation_sha);records=[]
    with patch.object(base,'loss_targets_at',side_effect=guard),patch.object(MultistationMaskedDataset,'__getitem__',side_effect=PermissionError('Use only permitted inner targets')):
        for view in views:
            sid=view.assignment['inner_heldout_station_id'];outer=view.assignment['outer_id'];pool=view.fit.pool_id
            for meta in view.metas:
                validate_target_source(base,meta)
                raw,mask=base.loss_targets_at(meta['source_dataset_index']);layout=target_layout(meta)
                offset=int((parse_utc(meta['mask_start_utc'])-parse_utc(meta['window_start_utc'])).total_seconds()//900)
                flat=np.asarray([offset*5+index for key,index in layout],dtype=np.int64)
                if set(flat.tolist())!={i for i,v in enumerate(mask) if v}:raise ValueError('Selected target mask differs from canonical prediction layout')
                target=np.frombuffer(raw,dtype=np.float64)[flat]
                if not np.isfinite(target).all():raise ValueError('Nonfinite selected eligible target')
                prediction=[];interp_available=None
                for component in COMPONENTS:
                    path=f'baselines/{sid}/prediction_manifest.json' if component=='interpolation' else f'models/{pool}/{sid}/{component}/prediction_manifest.json'
                    values,availability=data[path];prediction.append(values[meta['example_id']])
                    if component=='interpolation':interp_available=availability[meta['example_id']]
                quantiles=np.stack(prediction,axis=1)
                codes=[key[3] for key,index in layout]
                for code in CHANNEL_CODES:
                    indices=[i for i,c in enumerate(codes) if c==code]
                    if not indices:continue
                    support=interp_available[indices]
                    if not np.all(support==support[0]):raise ValueError('Partial interpolation channel support')
                    records.append({'outer_id':outer,'outer_heldout_station_id':view.assignment['outer_heldout_station_id'],
                        'inner_id':view.assignment['inner_id'],'station_id':sid,'example_id':meta['example_id'],
                        'parameter_code':code,'window_family':meta['window_family'],'pattern_id':meta['pattern_id'],
                        'duration':meta['masked_steps_per_channel'],'iqr':iqrs[outer][code],
                        'target':target[indices],'q':quantiles[indices],'interpolation_available':bool(support[0])})
    if len(guard.calls)!=628 or len(records)!=4280:raise ValueError('Incomplete628 target /4280 example-channel scope')
    return records,{'unique_selected_inner_target_views':628,'allowed_source_indices':sorted(allowed),
        'opened_source_indices':guard.calls,'outer630_target_id_intersection':0,'targets_opened_only_after_all_artifacts':True,
        'validation_used':False,'final_test_used':False}
