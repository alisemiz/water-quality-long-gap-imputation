"""Audit the seven-file FIT diagnostic ZIP, independently replaying every cell."""
import argparse,csv,hashlib,io,json,math,re,struct,zipfile
from pathlib import Path
from collections import defaultdict
from station_holdout_development_v1 import read_json,sha256,atomic_json
from residual_anchor_diagnostic_contract_v1 import (
    PROTOCOL_REL,SELECTION_REL,BASELINE,MODELS,QUANTILES,static_preflight,fixed_contexts,binding_for)
from station_holdout_prediction_artifacts_v1 import target_layout

REPORT_REL='data/interim/modeling/reports/residual_anchor_train_diagnostic_v1'
FILES=('report.json','identity.json','protocol.json','prediction_completion.json',
       'summary.json','example_method_scores.csv','cell_trace.csv')
METHODS=('zero_residual_anchor','interpolation',*MODELS)
META=('fold_id','station_id','example_id','parameter_code','masked_steps_per_channel',
      'model','available','metric_iqr_raw','model_scaler_scale_raw')

def digest(raw):return hashlib.sha256(raw).hexdigest()
def encoded(x):return (json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
def mean(values):
    values=[v for v in values if v is not None]
    return math.fsum(values)/len(values) if values else None
def close(a,b):
    return a is b if a is None or b is None else math.isclose(a,b,rel_tol=2e-9,abs_tol=2e-10)
def f32(x):return struct.unpack('f',struct.pack('f',float(x)))[0]
def rank_quantile(values,p):
    values=sorted(values);rank=(len(values)-1)*p;low=int(rank);high=math.ceil(rank)
    return values[low]+(values[high]-values[low])*(rank-low)
def independently_score(truth,point,anchor,scale,iqr,q=None,native=None):
    n=len(truth);errors=[p-y for p,y in zip(point,truth)]
    required=[(y-a)/scale for y,a in zip(truth,anchor)]
    correction=[(p-a)/scale for p,a in zip(point,anchor)]
    base=[abs(a-y) for a,y in zip(anchor,truth)];absolute=[abs(e) for e in errors]
    active=[i for i,r in enumerate(required) if abs(r)>1e-6]
    r={'nmae':mean(absolute)/iqr,'signed_bias_iqr':mean(errors)/iqr,
       'mae_raw':mean(absolute),'signed_bias_raw':mean(errors),
       'wis':None,'wis_raw':None,'coverage50':None,'coverage90':None,'width50_iqr':None,'width90_iqr':None,
       'required_residual_scaled_mean':mean(required),'required_residual_scaled_mean_abs':mean(abs(x) for x in required),
       'correction_scaled_mean':mean(correction),'correction_scaled_mean_abs':mean(abs(x) for x in correction),
       'mae_gain_vs_zero_residual_iqr':(mean(base)-mean(absolute))/iqr,
       'correction_sign_agreement':mean(float(required[i]*correction[i]>0) for i in active),
       'cells_better_than_anchor_fraction':mean(float(e<b) for e,b in zip(absolute,base)),
       'cells_worse_than_anchor_fraction':mean(float(e>b) for e,b in zip(absolute,base)),
       'native_vs_decoded_q50_max_scaled_difference':max(abs(a-b) for a,b in zip(native,correction)) if native is not None else None}
    if q:
        wis=[];hit50=[];hit90=[];width50=[];width90=[]
        for i,y in enumerate(truth):
            lo90,lo50,median,hi50,hi90=[q[k][i] for k in QUANTILES]
            if [lo90,lo50,median,hi50,hi90]!=sorted((lo90,lo50,median,hi50,hi90)) or median!=point[i]:
                raise ValueError('Invalid physical trace quantiles')
            is50=hi50-lo50+(4*(lo50-y) if y<lo50 else 4*(y-hi50) if y>hi50 else 0)
            is90=hi90-lo90+(20*(lo90-y) if y<lo90 else 20*(y-hi90) if y>hi90 else 0)
            wis.append((.5*abs(median-y)+.25*is50+.05*is90)/2.5)
            hit50.append(float(lo50<=y<=hi50));hit90.append(float(lo90<=y<=hi90))
            width50.append((hi50-lo50)/iqr);width90.append((hi90-lo90)/iqr)
        r.update(wis=mean(wis)/iqr,wis_raw=mean(wis),coverage50=mean(hit50),coverage90=mean(hit90),
            width50_iqr=mean(width50),width90_iqr=mean(width90))
    return r

def validate(root,source):
    root,source=Path(root).resolve(),Path(source)
    release=read_json(root/'dist/residual_anchor_train_diagnostic_v1_release.json')
    if sha256(root/release['package'])!=release['package_sha256'] or sha256(root/PROTOCOL_REL)!=release['protocol_sha256']:
        raise ValueError('Frozen diagnostic release differs')
    with zipfile.ZipFile(root/release['package']) as z:payload_hash=digest(z.read('payload_manifest.json'))
    p,pilot,selection=static_preflight(root,root)
    contexts,_=fixed_contexts(root,root,pilot,selection)
    with zipfile.ZipFile(source) as z:
        entries=z.infolist()
        if len(entries)!=7 or {e.filename for e in entries}!=set(FILES) or any(e.file_size>(60_000_000 if e.filename=='cell_trace.csv' else 2_000_000) for e in entries):
            raise ValueError('Unexpected diagnostic ZIP names/sizes')
        if z.testzip() is not None:raise ValueError('Diagnostic ZIP CRC failed')
        assets={name:z.read(name) for name in FILES}
    report=json.loads(assets['report.json']);identity=json.loads(assets['identity.json'])
    summary=json.loads(assets['summary.json']);completion=json.loads(assets['prediction_completion.json'])
    if assets['protocol.json']!=(root/PROTOCOL_REL).read_bytes():raise ValueError('Archived diagnostic protocol differs')
    expected_identity={'contract_id':'residual_anchor_train_diagnostic_run_v1','protocol_sha256':sha256(root/PROTOCOL_REL),
        'payload_manifest_sha256':payload_hash,'selection_sha256':sha256(root/SELECTION_REL),'environment':report['environment']}
    if identity!=expected_identity or digest(assets['identity.json'])!=digest(encoded(expected_identity)) or report['identity_sha256']!=digest(assets['identity.json']):
        raise ValueError('Diagnostic identity does not reconstruct')
    expected={'status':'completed_residual_anchor_train_diagnostic_v1','protocol_sha256':sha256(root/PROTOCOL_REL),
        'prediction_completion_sha256':digest(assets['prediction_completion.json']),'selected_case_count':30,
        'selected_target_cell_count':44640,'cell_trace_row_count':44640,'unique_train_target_view_count':29,
        'method_case_prediction_count':120,'actual_terminal_checkpoint_bytes_verified':20,'optimizer_steps':0,
        'retained_diffusion_draw_count':6000,'train_targets_accessed':True,
        'train_targets_opened_only_after_all_predictions':True,'development_heldout_used':False,
        'validation_used':False,'final_test_used':False,'hybrid_weights_fitted':False,'final_model_selected':False,'diagnostic_is_in_sample':True}
    for k,v in expected.items():
        if report.get(k)!=v:raise ValueError('Diagnostic report gate differs: '+k)
    if report['fresh_prediction_count']+report['resumed_prediction_count']!=120 or not 0<=report['fresh_real_diffusion_draws']<=6000:
        raise ValueError('Diagnostic fresh/resume counts differ')
    runtime={'status':'passed_residual_fit_diagnostic_runtime_v1','all_four_prediction_branches_checked':True,
        'true_native_residual_and_public_sampler_exact_physical_quantile_parity':True,
        'zero_weight_point_and_visible_anchor_physical_decode_checked':True,'synthetic_diffusion_draws':300,
        'real_data_optimizer_steps':0,'synthetic_optimizer_steps':0,'synthetic_targets_only':True}
    if report['runtime_contracts']!=runtime:raise ValueError('Mandatory numerical runtime contracts not passed')
    env=report['environment']
    if not env['python'].startswith('3.13.') or env['numpy']!='2.1.3' or env['torch'].split('+')[0]!='2.11.0' or env['gpu_name']!='Tesla T4':
        raise ValueError('Unexpected diagnostic environment')
    run_name='residual_anchor_train_diagnostic_v1_'+sha256(root/PROTOCOL_REL)[:12]
    run_path='/content/drive/MyDrive/CEVRE_PRO_COLAB_RUNS/'+run_name
    if report['report']!=run_path+'/report.json' or report['results_archive']!=run_path+'/results.zip':raise ValueError('Diagnostic output run path differs')
    if [a['path'] for a in report['output_artifacts']]!=list(FILES[1:]):raise ValueError('Diagnostic output allowlist differs')
    for a in report['output_artifacts']:
        if digest(assets[a['path']])!=a['sha256']:raise ValueError('Diagnostic output artifact bytes differ: '+a['path'])
    if report['summary']!=summary:raise ValueError('Diagnostic report/summary differ')
    expected_completion={'contract_id':'residual_fit_all_predictions_v1','identity_sha256':report['identity_sha256'],
        'protocol_sha256':report['protocol_sha256'],'prediction_artifact_count':150,'method_case_count':120,
        'allowed_unique_train_target_indices':sorted({c['meta']['source_dataset_index'] for c in contexts}),
        'train_targets_accessed':False,'development_heldout_used':False,'validation_used':False,'final_test_used':False}
    if any(completion.get(k)!=v for k,v in expected_completion.items()):raise ValueError('Target-free global completion scope differs')
    wanted=[(c,kind) for c in contexts for kind in (BASELINE,*MODELS)]
    proofs=completion['artifacts']
    if len(proofs)!=150 or len({a['prediction'] for a in proofs})!=150:raise ValueError('Missing/duplicate target-free diagnostic artifact')
    training={family:read_json(root/ref['report']) for family,ref in p['training_references'].items()}
    for (c,kind),proof in zip(wanted,proofs):
        meta=c['meta'];fold=meta['development_fold_id'];eid=meta['example_id']
        path=f'{fold}/{kind}/{eid}/prediction.json'
        if any(proof.get(k)!=v for k,v in {'fold_id':fold,'example_id':eid,'model':kind,'prediction':path}.items()):
            raise ValueError('Target-free prediction scope/order differs')
        if not re.fullmatch('[0-9a-f]{64}',proof['sha256']):raise ValueError('Invalid prediction hash')
        info={}
        if kind!=BASELINE:
            family='anchor' if kind.startswith('anchor') else 'absolute'
            source_kind=kind if family=='anchor' else 'v' if kind=='absolute_v' else 'deterministic_tcn'
            info=next(r for r in training[family]['records'] if (r['fold_id'],r['model'])==(fold,source_kind))
        binding=binding_for(report['identity_sha256'],report['protocol_sha256'],meta,kind,info)
        marker={'status':'completed_target_free_fit_case_v1','binding':binding,'prediction_sha256':proof['sha256']}
        if digest(encoded(marker))!=proof['marker_sha256']:raise ValueError('Prediction marker/checkpoint/FIT binding does not reconstruct')
    # Parse traces in the exact frozen metadata key order, without a target API.
    trace=csv.DictReader(io.StringIO(assets['cell_trace.csv'].decode('utf-8')))
    expected_header=['fold_id','station_id','example_id','timestamp_utc','parameter_code','target_raw',
        'anchor_scaled','anchor_raw','interpolation_raw','required_residual_scaled','required_training_residual_float32']
    expected_header+=['anchor_v_'+q for q in QUANTILES]+['anchor_v_native_residual_'+q for q in QUANTILES]+['anchor_tcn_point']
    expected_header+=['absolute_v_'+q for q in QUANTILES]+['absolute_tcn_point']
    if trace.fieldnames!=expected_header:raise ValueError('Diagnostic cell trace schema differs')
    score_reader=csv.DictReader(io.StringIO(assets['example_method_scores.csv'].decode()))
    score_fields=score_reader.fieldnames;scores=list(score_reader);score_map={}
    for r in scores:
        key=(r['fold_id'],r['example_id'],r['model'])
        if key in score_map:raise ValueError('Duplicate diagnostic method score')
        score_map[key]=r
    if len(score_map)!=180:raise ValueError('Diagnostic method score grid incomplete')
    recomputed=[];case_evidence=[];source_truth={};count=0;maximum=0.;coordinate_max=0.
    for context in contexts:
        meta=context['meta'];fold=context['fold'];fid=meta['development_fold_id'];eid=meta['example_id'];code=meta['parameter_codes'][0]
        scaler=read_json(root/fold['scaler_report'])['candidates']['robust_iqr_global_pooled']['parameters'][code]
        center,scale=scaler['center'],scaler['scale'];iqr=fold['metric_normalizer_iqr_by_channel'][code]
        cols={name:[] for name in expected_header[5:]}
        for row_key,unused in target_layout(meta):
            r=next(trace,None)
            if r is None or None in r or (r['fold_id'],r['station_id'],r['example_id'],r['timestamp_utc'],r['parameter_code'])!=(fid,*row_key):
                raise ValueError('Missing/duplicate/reordered diagnostic trace key')
            for name in cols:
                value=None if r[name]=='' else float(r[name])
                if value is None and name!='interpolation_raw' or value is not None and not math.isfinite(value):
                    raise ValueError('Nonfinite/missing diagnostic trace value')
                cols[name].append(value)
            count+=1
        y=cols['target_raw'];anchor=cols['anchor_raw'];a=cols['anchor_scaled']
        for raw,scaled,target,required,training_r0 in zip(anchor,a,y,cols['required_residual_scaled'],cols['required_training_residual_float32']):
            if f32(scaled)!=scaled or not close(raw,center+scale*scaled) or not close(required,(target-raw)/scale):
                raise ValueError('Anchor/physical/required residual coordinate mismatch')
            expected_r0=f32(f32((target-center)/scale)-f32(scaled))
            if training_r0!=expected_r0:raise ValueError('Training float32 residual differs from source arithmetic')
        sid=meta['source_dataset_index']
        if sid in source_truth and source_truth[sid]!=y:raise ValueError('Repeated source mask has inconsistent raw truth')
        source_truth[sid]=y
        tr_mean=sum(cols['required_training_residual_float32'])/len(y)
        tr_diff=max(abs(r-t) for r,t in zip(cols['required_residual_scaled'],cols['required_training_residual_float32']))
        for kind in METHODS:
            point=anchor if kind=='zero_residual_anchor' else cols['interpolation_raw'] if kind=='interpolation' else cols[kind+'_q50' if kind.endswith('_v') else kind+'_point']
            available=all(v is not None for v in point)
            q={q:cols[kind+'_'+q] for q in QUANTILES} if kind.endswith('_v') else None
            native=cols['anchor_v_native_residual_q50'] if kind=='anchor_v' else None
            metrics=independently_score(y,point,anchor,scale,iqr,q,native) if available else {}
            key=(fid,eid,kind);stored=score_map.get(key)
            if stored is None:raise ValueError('Missing case/method score')
            fixed={'fold_id':fid,'station_id':meta['station_id'],'example_id':eid,'parameter_code':code,
                'masked_steps_per_channel':meta['masked_steps_per_channel'],'model':kind,'available':available,
                'metric_iqr_raw':iqr,'model_scaler_scale_raw':scale,'training_residual_float32_mean':tr_mean,
                'physical_vs_training_residual_max_scaled_difference':tr_diff,**metrics}
            for name,value in fixed.items():
                if name in ('fold_id','station_id','example_id','parameter_code','model'):
                    if stored[name]!=value:raise ValueError('Diagnostic score metadata differs')
                elif name=='available':
                    if stored[name]!=str(value):raise ValueError('Diagnostic availability differs')
                else:
                    actual=float(stored[name]) if stored[name]!='' else None
                    if not close(actual,value):raise ValueError('Independent per-cell diagnostic metric differs: '+name)
                    if value is not None:maximum=max(maximum,abs(actual-value))
            recomputed.append(fixed)
        for i in range(len(y)):
            for q in QUANTILES:
                residual=cols['anchor_v_native_residual_'+q][i]
                decoded=(cols['anchor_v_'+q][i]-center)/scale-a[i]
                coordinate_max=max(coordinate_max,abs(decoded-residual))
        errors=sorted(abs(t-b) for t,b in zip(y,anchor));denom=math.fsum(errors)
        case_evidence.append({'fold_id':fid,'source_dataset_index':sid,'station_id':meta['station_id'],'example_id':eid,
            'parameter_code':code,'masked_steps_per_channel':len(y),'target_raw_min':min(y),'target_raw_max':max(y),
            'target_raw_median':rank_quantile(y,.5),'target_raw_q95':rank_quantile(y,.95),
            'anchor_top_5pct_cells_error_share':math.fsum(errors[-math.ceil(.05*len(errors)):])/denom if denom else 0.,
            'float32_anchor_vs_raw_interpolation_max_scaled_difference':max(abs(b-t)/scale for b,t in zip(anchor,cols['interpolation_raw']) if t is not None),
            'physical_vs_training_residual_max_scaled_difference':tr_diff,
            'method_nmae':{r['model']:r['nmae'] for r in recomputed[-6:]}})
    if next(trace,None) is not None or count!=44640 or len(source_truth)!=29:raise ValueError('Diagnostic trace/source cardinality differs')
    metric_names=[k for k in recomputed[0] if k not in META]
    expected_summary=[]
    for code in ('00010','00300','63680'):
        for kind in METHODS:
            rows=[r for r in recomputed if r['parameter_code']==code and r['model']==kind and r['available']]
            expected_summary.append({'parameter_code':code,'model':kind,'case_count':len(rows),
                **{name:mean(r.get(name) for r in rows) for name in metric_names}})
    if len(summary['by_channel_equal_selected_case'])!=18:raise ValueError('Diagnostic summary grid differs')
    for stored,wanted in zip(summary['by_channel_equal_selected_case'],expected_summary):
        for name,value in wanted.items():
            if name in ('parameter_code','model','case_count'):
                if stored[name]!=value:raise ValueError('Diagnostic summary scope differs')
            elif not close(stored[name],value):raise ValueError('Independent diagnostic summary differs: '+name)
    if summary['hybrid_weights_fitted'] or summary['final_model_selected'] or not summary['diagnostic_is_in_sample']:
        raise ValueError('Diagnostic selection/interpretation gate differs')
    validation={'status':'passed_fit_diagnostic_zip_and_independent_cell_audit_v1','source_zip_sha256':sha256(source),
        'report_sha256':digest(assets['report.json']),'identity_sha256':report['identity_sha256'],
        'output_file_hashes_verified':6,'target_free_marker_bindings_reconstructed':150,
        'unique_fit_target_scope_verified':29,'cell_trace_rows_recomputed':44640,'method_case_scores_recomputed':180,
        'summary_rows_recomputed':18,'maximum_metric_absolute_reconstruction_error':maximum,
        'maximum_native_quantile_vs_physical_decode_scaled_difference':coordinate_max,
        'actual_target_free_prediction_json_bytes_verified_locally':False,'actual_checkpoint_bytes_verified_locally':False,
        'cellwise_metrics_independently_recomputed_from_provided_trace':True,
        'new_optimizer_steps':0,'new_reverse_draws':0,'new_raw_target_views_opened':0,
        'development_heldout_used':False,'validation_used':False,'final_test_used':False}
    return assets,recomputed,case_evidence,validation

def ingest(root,source):
    assets,scores,cases,validation=validate(root,source);folder=Path(root)/REPORT_REL;folder.mkdir(parents=True,exist_ok=True)
    for name,raw in {**assets,'results.zip':Path(source).read_bytes()}.items():
        path=folder/name
        if path.exists() and sha256(path)!=digest(raw):raise ValueError('Another FIT diagnostic archive already exists')
        path.write_bytes(raw)
    atomic_json(folder/'archive_validation.json',validation);atomic_json(folder/'case_evidence.json',{'cases':cases})
    return validation

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('archive',type=Path)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);args=parser.parse_args()
    print(json.dumps(ingest(args.root,args.archive),indent=2))
