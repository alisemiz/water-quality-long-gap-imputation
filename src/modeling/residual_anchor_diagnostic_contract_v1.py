"""Fixed FIT-only selection, resumable target-free files and diagnostic math."""
import hashlib,math,struct
from pathlib import Path
from station_holdout_development_v1 import (
    PLAN_REL,DevelopmentView,FoldSpec,read_json,sha256,digest_json,atomic_json)
from station_holdout_pilot_contract_v1 import metadata_train,validate_schedule
from station_holdout_prediction_artifacts_v1 import safe_example_id
from station_holdout_scoring_metrics_v1 import cell_metrics,average

PROTOCOL_REL='configs/modeling/residual_anchor_train_diagnostic_protocol_v1.json'
DRAFT_REL='configs/modeling/residual_anchor_train_diagnostic_draft_v1.json'
SELECTION_REL='configs/modeling/residual_anchor_train_diagnostic_selection_v2.json'
MODELS=('anchor_v','anchor_tcn','absolute_v','absolute_tcn')
QUANTILES=('q05','q25','q50','q75','q95')
BASELINE='anchor_baseline'
_TOKEN=object()

def seed(fold_id,example_id):
    raw=f'residual_fit_diagnostic_v1|20261210|{fold_id}|{example_id}'.encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8],'big')%2**63

def training_residual_float32(truth_raw,center,scale,anchor_scaled):
    """Replicate target scaling cast then residual subtraction used by FIT loss."""
    if scale<=0 or not all(math.isfinite(v) for v in (truth_raw,center,scale,anchor_scaled)):
        raise ValueError('Invalid training residual coordinates')
    def f32(value):return struct.unpack('f',struct.pack('f',float(value)))[0]
    value=f32(f32((truth_raw-center)/scale)-f32(anchor_scaled))
    if not math.isfinite(value):raise ValueError('Nonfinite float32 training residual')
    return value

def fixed_contexts(root,payload,pilot,draft,base=None):
    base=metadata_train(root) if base is None else base
    contexts=[];views={}
    excluded={e['source_dataset_index'] for f in pilot['folds']
              for e in read_json(Path(payload)/f['evaluation_selection'])['examples']}
    if draft['selected_case_count']!=30 or draft['selected_target_cell_count']!=44640 or draft['selection_uses_numeric_targets']:
        raise ValueError('Diagnostic draft selection scope differs')
    for fold in pilot['folds']:
        spec=FoldSpec.from_plan(root,base,fold['fold_id'],plan_path=Path(payload)/PLAN_REL)
        fit=DevelopmentView(base,spec,'fit');views[spec.fold_id]=fit
        batches=validate_schedule(fit,read_json(Path(payload)/fold['fit_schedule']),steps=2000,batch_size=2,seed=fold['schedule_seed'])
        scheduled={e['source_dataset_index'] for b in batches for e in b['examples']}
        entries=[e for e in draft['selected_cases'] if e['fold_id']==spec.fold_id]
        if len(entries)!=6:raise ValueError('Need six diagnostic FIT cases per fold')
        pairs=set()
        for e in entries:
            meta=fit.metadata_at(e['view_index'])
            if any(meta.get(k)!=v for k,v in e.items() if k not in (
                'fold_id','fit_view_identity_sha256','fit_schedule_sha256','scaler_report_sha256','view_index')):
                raise ValueError('Diagnostic selection differs from frozen mask metadata')
            if e['fit_view_identity_sha256']!=fit.identity_sha256 or e['fit_schedule_sha256']!=fold['fit_schedule_sha256'] or e['scaler_report_sha256']!=fold['scaler_report_sha256']:
                raise ValueError('Diagnostic FIT/scaler/schedule binding differs')
            if meta['station_id'] not in spec.fit_station_ids or meta['station_id']==spec.heldout_station_id or meta['source_dataset_index'] not in scheduled:
                raise ValueError('Diagnostic case is not a previously scheduled FIT example')
            if draft.get('exclude_prior_development_mask_ids') and meta['source_dataset_index'] in excluded:
                raise ValueError('Diagnostic execution may not reopen a prior 630 evaluation mask')
            if meta['window_family']!='long' or len(meta['parameter_codes'])!=1:
                raise ValueError('Diagnostic must use single-channel long masks')
            pair=(meta['parameter_codes'][0],meta['masked_steps_per_channel']);pairs.add(pair)
            contexts.append({'selection':e,'meta':meta,'fit':fit,'fold':fold})
        if pairs!={(c,d) for c in ('00010','00300','63680') for d in (1344,1632)}:
            raise ValueError('Diagnostic code/duration grid differs')
    if len(contexts)!=30 or len({(c['meta']['development_fold_id'],c['meta']['example_id']) for c in contexts})!=30:
        raise ValueError('Diagnostic case grid differs')
    return contexts,views

def static_preflight(root,payload):
    from train_interpolation_anchor_pilot_v1 import preflight
    payload=Path(payload);p=read_json(payload/PROTOCOL_REL)
    if p['protocol_id']!='residual_anchor_train_diagnostic_v1' or p['status']!='frozen_for_fit_diagnostic_only':
        raise ValueError('Diagnostic execution protocol is not frozen')
    if any(p[k] for k in ('optimizer_steps','validation_used','final_test_access_permitted','development_heldout_targets_permitted','hybrid_weights_fitted')):
        raise ValueError('Diagnostic access/training gate differs')
    if p['models']!=list(MODELS) or p['diffusion_sampling']!={'draws':100,'steps':50,'chunk':8,'inference_batch_size':1}:
        raise ValueError('Fixed diagnostic candidate/sample budget differs')
    for name,expected in p['payload_dependency_sha256'].items():
        if sha256(payload/name)!=expected:raise ValueError('Diagnostic payload changed: '+name)
    for family,ref in p['training_references'].items():
        report=read_json(payload/ref['report'])
        expected_status='completed_interpolation_anchor_pilot_training_v1' if family=='anchor' else 'completed_station_holdout_pilot_training_v1'
        if sha256(payload/ref['report'])!=ref['report_sha256'] or report['identity_sha256']!=ref['identity_sha256'] or report['protocol_sha256']!=ref['protocol_sha256'] or report['status']!=expected_status:
            raise ValueError('Diagnostic source training lineage differs')
        if report['heldout_targets_accessed'] or report['validation_used'] or report['final_test_used']:
            raise ValueError('Source training used prohibited targets')
    pilot=preflight(root,payload);draft=read_json(payload/SELECTION_REL)
    if sha256(payload/DRAFT_REL)!=p['selection_draft_sha256']:raise ValueError('Fixed selection changed')
    if sha256(payload/SELECTION_REL)!=p['execution_selection_sha256'] or not draft.get('exclude_prior_development_mask_ids'):
        raise ValueError('V2 no-evaluation-overlap execution selection changed')
    contexts,_=fixed_contexts(root,payload,pilot,draft)
    indices={c['meta']['source_dataset_index'] for c in contexts}
    if len(indices)!=p['unique_train_target_view_count']:raise ValueError('Unique FIT mask scope differs')
    return p,pilot,draft

def folder_for(output,meta,kind):
    if kind not in (*MODELS,BASELINE):raise ValueError('Unknown diagnostic artifact kind')
    fold=meta['development_fold_id']
    if not fold.startswith('holdout_USGS-') or '/' in fold or chr(92) in fold or ':' in fold:raise ValueError('Unsafe fold ID')
    return Path(output)/fold/kind/safe_example_id(meta['example_id'])

def binding_for(identity_sha,protocol_sha,meta,kind,checkpoint=None):
    checkpoint=checkpoint or {}
    return {'contract_id':'residual_fit_target_free_case_v1','identity_sha256':identity_sha,
        'protocol_sha256':protocol_sha,'fold_id':meta['development_fold_id'],'model':kind,
        'source_dataset_index':meta['source_dataset_index'],'metadata_sha256':digest_json(meta),
        'checkpoint_sha256':checkpoint.get('checkpoint_sha256'),
        'model_state_sha256':checkpoint.get('model_state_sha256'),
        'sampling_seed':seed(meta['development_fold_id'],meta['example_id']) if kind in ('anchor_v','absolute_v') else None,
        'development_role':'development_fit'}

def validate_body(body,binding,meta,kind):
    if kind not in (*MODELS,BASELINE):raise ValueError('Unknown diagnostic prediction kind')
    if body.get('binding')!=binding or body.get('kind')!=kind or body.get('target_views_opened')!=0:
        raise ValueError('Diagnostic prediction binding/target gate differs')
    cols=body.get('columns',{});n=meta['masked_steps_per_channel']
    expected=({'anchor_scaled','anchor_raw','interpolation_raw'} if kind==BASELINE else
        set(QUANTILES)|{'native_residual_'+q for q in QUANTILES} if kind=='anchor_v' else
        set(QUANTILES) if kind=='absolute_v' else {'point'})
    if set(cols)!=expected:raise ValueError('Diagnostic coordinate/schema differs')
    for name,values in cols.items():
        if len(values)!=n or any(v is None and name!='interpolation_raw' or
                v is not None and (isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v)) for v in values):
            raise ValueError('Nonfinite/misaligned diagnostic prediction')
    if kind==BASELINE:
        values=cols['interpolation_raw']
        if any(v is None for v in values) and any(v is not None for v in values):
            raise ValueError('Partial single-channel interpolation support')
    if kind in ('anchor_v','absolute_v'):
        for i in range(n):
            values=[cols[q][i] for q in QUANTILES]
            if values!=sorted(values):raise ValueError('Diagnostic quantiles are nonmonotone')
            if kind=='anchor_v':
                native=[cols['native_residual_'+q][i] for q in QUANTILES]
                if native!=sorted(native):raise ValueError('Native residual quantiles are nonmonotone')
    if body.get('output_coordinates')!=('visible_anchor_scaled_and_physical' if kind==BASELINE else 'physical_absolute'):
        raise ValueError('Diagnostic physical output coordinates differ')

def verify_artifact(folder,binding,meta,kind):
    folder=Path(folder);marker=folder/'complete.json'
    if not marker.exists():return None
    commit=read_json(marker)
    if commit.get('binding')!=binding or commit.get('status')!='completed_target_free_fit_case_v1':
        raise ValueError('Diagnostic marker belongs to another case/run')
    if sha256(folder/'prediction.json')!=commit['prediction_sha256']:raise ValueError('Diagnostic prediction bytes changed')
    body=read_json(folder/'prediction.json');validate_body(body,binding,meta,kind)
    return body

def commit_artifact(folder,body,meta,kind):
    folder=Path(folder);validate_body(body,body['binding'],meta,kind)
    if (folder/'complete.json').exists():raise ValueError('Committed diagnostic case may not be overwritten')
    atomic_json(folder/'prediction.json',body)
    atomic_json(folder/'complete.json',{'status':'completed_target_free_fit_case_v1','binding':body['binding'],
        'prediction_sha256':sha256(folder/'prediction.json')})

class PredictionPermit:
    def __init__(self,allowed,proof,*,_token=None):
        if _token is not _TOKEN:raise PermissionError('FIT target permit requires verified persisted predictions')
        self.allowed=set(allowed);self.proof=proof;self._token=_token

def seal_predictions(output,contexts,bindings,*,expected_artifact_count=150):
    output=Path(output);proof=[];allowed=set()
    for context in contexts:
        meta=context['meta'];allowed.add(meta['source_dataset_index'])
        for kind in (BASELINE,*MODELS):
            key=(meta['development_fold_id'],meta['example_id'],kind)
            folder=folder_for(output,meta,kind)
            if verify_artifact(folder,bindings[key],meta,kind) is None:raise ValueError('Missing diagnostic prediction before target gate')
            proof.append({'fold_id':key[0],'example_id':key[1],'model':kind,
                'prediction':str((folder/'prediction.json').relative_to(output)).replace(chr(92),'/'),
                'sha256':sha256(folder/'prediction.json'),'marker_sha256':sha256(folder/'complete.json')})
    if len(proof)!=expected_artifact_count:raise ValueError('Diagnostic prediction grid incomplete')
    return PredictionPermit(allowed,proof,_token=_TOKEN)

class FitTargetGuard:
    def __init__(self,reader,allowed):
        self.reader=reader;self.allowed=set(allowed);self.cache={};self.ready=False
    def unlock(self,permit):
        if not isinstance(permit,PredictionPermit) or permit._token is not _TOKEN or permit.allowed!=self.allowed:
            raise PermissionError('All fixed FIT predictions must pass before target access')
        self.ready=True
    def __call__(self,index):
        if not self.ready or index not in self.allowed:raise PermissionError('Premature/out-of-scope FIT target access')
        if index not in self.cache:self.cache[index]=self.reader(index)
        return self.cache[index]

def score_series(truth,point,metric_iqr,anchor_raw,scale,quantiles=None,native_median=None):
    if not (len(truth)==len(point)==len(anchor_raw)) or scale<=0:raise ValueError('Diagnostic scoring layout/scale differs')
    rows=[cell_metrics(y,p,metric_iqr,[quantiles[q][i] for q in QUANTILES] if quantiles else None)
          for i,(y,p) in enumerate(zip(truth,point))]
    required=[(y-a)/scale for y,a in zip(truth,anchor_raw)]
    correction=[(p-a)/scale for p,a in zip(point,anchor_raw)]
    error=[abs(p-y) for y,p in zip(truth,point)];base=[abs(a-y) for y,a in zip(truth,anchor_raw)]
    active=[i for i,r in enumerate(required) if abs(r)>1e-6]
    result={m:average(r[m] for r in rows) for m in rows[0]}
    result.update(required_residual_scaled_mean=average(required),
        required_residual_scaled_mean_abs=average(abs(r) for r in required),
        correction_scaled_mean=average(correction),correction_scaled_mean_abs=average(abs(r) for r in correction),
        mae_gain_vs_zero_residual_iqr=(average(base)-average(error))/metric_iqr,
        correction_sign_agreement=average(float(correction[i]*required[i]>0) for i in active),
        cells_better_than_anchor_fraction=average(float(e<b) for e,b in zip(error,base)),
        cells_worse_than_anchor_fraction=average(float(e>b) for e,b in zip(error,base)),
        native_vs_decoded_q50_max_scaled_difference=max(abs(a-b) for a,b in zip(native_median,correction)) if native_median is not None else None)
    return result
