"""Independent replay of completed final-test cells; no model or final loader is run."""
import argparse
import csv
import io
import json
import math
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from station_holdout_development_v1 import read_json,sha256,digest_json
from audit_hybrid_inner_development_archive_v1 import encoded,digest
from audit_four_arch_development_v1 import equal
from four_arch_final_contract_v1 import PROTOCOL_REL,TRAIN_REL,MODELS,METHODS,REASON,preflight,SPLIT_REL,MASK_REL
from four_arch_final_artifacts_v1 import case_binding
from evaluate_four_arch_final_v1 import OUTPUTS

REPORT_REL='data/interim/modeling/reports/four_arch_final_evaluation_v1'
METRICS=('nmae','mae_raw','bias_iqr','bias_raw','wis','coverage50','coverage90','width50_iqr','width90_iqr')
CODES=('00010','00095','00300','00400','63680')


def npy_sha(np,value):
    b=io.BytesIO();np.save(b,value,allow_pickle=False);return digest(b.getvalue())


def cell_metrics(np,y,q,iqr,probability):
    # Independent scientific formulas; do not call the frozen scorer.
    error=q[:,2]-y;absolute=np.abs(error);out=dict.fromkeys(METRICS)
    out.update(nmae=float(absolute.mean())/iqr,mae_raw=float(absolute.mean()),bias_iqr=float(error.mean())/iqr,bias_raw=float(error.mean()))
    if probability:
        weighted=.5*absolute
        for alpha,lo,hi in ((.5,1,3),(.1,0,4)):
            lower,upper=q[:,lo],q[:,hi]
            interval=(upper-lower)+(2/alpha)*np.maximum(lower-y,0)+(2/alpha)*np.maximum(y-upper,0)
            weighted=weighted+(alpha/2)*interval
            coverage=float(np.count_nonzero((y>=lower)&(y<=upper)))/len(y)
            out['coverage'+str(round((1-alpha)*100))]=coverage
            out['width'+str(round((1-alpha)*100))+'_iqr']=float(np.mean(upper-lower))/iqr
        out['wis']=float(np.mean(weighted/2.5))/iqr
    return out


def average(values):
    values=[v for v in values if v is not None]
    return math.fsum(values)/len(values) if values else None


def independent_cells(np,frame,q,y,available,iqrs):
    rows=[];offset=0
    for meta in frame['examples']:
        codes=sorted(meta['parameter_codes']);duration=meta['masked_steps_per_channel'];n=duration*len(codes)
        qs=q[offset:offset+n].reshape(duration,len(codes),6,5)
        ys=y[offset:offset+n].reshape(duration,len(codes));support=available[offset:offset+n].reshape(duration,len(codes))
        for channel,code in enumerate(codes):
            common=bool(np.all(support[:,channel]))
            if np.any(support[:,channel]) and not common:raise ValueError('Partial interpolation support')
            for method_index,method in enumerate(METHODS):
                usable=method!='interpolation' or common
                rows.append({'station_id':meta['station_id'],'example_id':meta['example_id'],'method':method,
                    'window_family':meta['window_family'],'pattern_id':meta['pattern_id'],'duration':duration,'parameter_code':code,
                    'overlap_cluster_id':meta['overlap_cluster_id'],'target_cell_count':duration,'available':usable,
                    'interpolation_common_support':common,**(cell_metrics(np,ys[:,channel],qs[:,channel,method_index],iqrs[code],method in ('anchor_v','four_weighted_adjusted')) if usable else dict.fromkeys(METRICS))})
        offset+=n
    if offset!=len(y):raise ValueError('Final frame cell count differs')
    return rows


def independent_aggregate(rows):
    fields=('station_id','method','window_family','pattern_id','duration','parameter_code');groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in fields)].append(r)
    strata=[{**dict(zip(fields,key)),'selected_example_count':len(items),'available_example_count':sum(r['available'] for r in items),
        'target_cell_count':sum(r['target_cell_count'] for r in items),**{m:average(r[m] for r in items) for m in METRICS}} for key,items in sorted(groups.items())]
    metrics=[m for m in METRICS if m not in ('mae_raw','bias_raw')]
    macro=[{'method':method,'supported_channel_strata':sum(r['method']==method and r['nmae'] is not None for r in strata),
        **{m:average(r[m] for r in strata if r['method']==method) for m in metrics}} for method in METHODS]
    return strata,macro


def csv_rows(raw):
    result=[];integers={'duration','target_cell_count','selected_example_count','available_example_count'};booleans={'available','interpolation_common_support'}
    for r in csv.DictReader(io.StringIO(raw.decode('utf-8'))):
        out={}
        for k,v in r.items():
            if k in METRICS:out[k]=float(v) if v else None
            elif k in integers:out[k]=int(v)
            elif k in booleans:
                if v not in ('True','False'):raise ValueError('CSV boolean differs')
                out[k]=v=='True'
            else:out[k]=v
        result.append(out)
    return result


def validate(root,source):
    import numpy as np
    root,source=Path(root),Path(source);p,train_p,trained,_,frame=preflight(root,root)
    release=read_json(root/'dist/four_arch_final_evaluation_v1_release.json')
    if sha256(root/release['package'])!=release['package_sha256']:raise ValueError('Published final package changed')
    with zipfile.ZipFile(root/release['package']) as z:payload_sha=digest(z.read('payload_manifest.json'))
    with zipfile.ZipFile(source) as z:
        if (len(z.namelist())!=17 or set(z.namelist())!={'report.json',*OUTPUTS} or z.testzip()
            or any(i.file_size>40_000_000 for i in z.infolist())):raise ValueError('Final ZIP schema/CRC/size differs')
        assets={n:z.read(n) for n in z.namelist()}
    data={n:json.loads(raw) for n,raw in assets.items() if n.endswith('.json')};r=data['report.json'];identity=data['identity.json'];env=identity['environment']
    if not env['python'].startswith('3.13.') or any(env[k]!=trained['environment'][k] for k in ('numpy','torch','cuda','gpu_name')):raise ValueError('Final runtime differs')
    equal(identity,{'contract_id':'four_arch_final_evaluation_run_v1','protocol_sha256':sha256(root/PROTOCOL_REL),
        'payload_manifest_sha256':payload_sha,'training_report_sha256':p['training_report_sha256'],'environment':env})
    if assets['protocol.json']!=(root/PROTOCOL_REL).read_bytes() or assets['metadata_frame.json']!=(root/p['frame']).read_bytes() or assets['fusion_transfer.json']!=(root/p['fusion_transfer']).read_bytes():raise ValueError('Frozen protocol/frame/fusion bytes differ')
    flags=dict(status='completed_four_arch_bounded_final_evaluation_v1',identity_sha256=digest(assets['identity.json']),
        protocol_sha256=sha256(root/PROTOCOL_REL),training_report_sha256=p['training_report_sha256'],final_freeze_sha256=digest(assets['final_freeze.json']),
        selected_final_masks=126,universe_final_masks=46608,target_cells=102072,channel_strata=108,methods=list(METHODS),primary=METHODS[-1],
        case_score_rows=1296,stratum_score_rows=648,target_free_forecast_cases=126,retained_diffusion_draws_per_case=100,optimizer_steps=0,
        validation_used=False,final_test_used=True,final_full_training_completed=True,all_decisions_frozen_before_final_access=True,
        all_forecasts_committed_before_target_views=True,post_test_refitting=False,full_46608_benchmark_completed=False,confidence_intervals_computed=False)
    equal(flags,{k:r.get(k) for k in flags})
    if [a['path'] for a in r['output_artifacts']]!=list(OUTPUTS):raise ValueError('Final output allowlist differs')
    for a in r['output_artifacts']:
        if digest(assets[a['path']])!=a['sha256']:raise ValueError('Final output hash differs: '+a['path'])
    run='/content/drive/MyDrive/CEVRE_PRO_COLAB_RUNS/four_arch_final_evaluation_v1_'+r['protocol_sha256'][:12]
    if r['report']!=run+'/report.json' or r['results_archive']!=run+'/results.zip':raise ValueError('Final run path differs')
    runtime={'status':'passed_four_arch_prediction_inverse_v1','all_five_channel_order_mask_offset_and_center_once':True,
        'anchor_added_by_generator':False,'real_target_views':0,'optimizer_steps':0}
    equal(data['runtime_contracts.json'],runtime)
    cp_records=[{**{k:t[k] for k in ('model','checkpoint','checkpoint_sha256','model_state_sha256','initial_state_sha256','step','fit_station_ids')},
        'validation_used':False,'final_test_used_for_training':False} for t in trained['records']]
    gate={'status':'passed_four_arch_final_model_gate_v1','training_report_sha256':p['training_report_sha256'],'checkpoints':cp_records,
        'checkpoint_bytes_and_states_verified':4,'optimizer_steps':0,'final_test_loader_constructed':False,'runtime_contracts_sha256':digest(assets['runtime_contracts.json'])}
    equal(data['source_gate.json'],gate)
    f=data['final_freeze.json'];project_rel='data/interim/modeling/four_arch_final_evaluation_v1/freeze_'+r['protocol_sha256'][:12]
    source_scaler=read_json(root/p['scaler_report'])
    frozen_bytes={'model_config.json':encoded({'component_order':list(MODELS),'backbone':p['backbone'],'diffusion':p['diffusion'],
        'new_architecture_settings':p['new_architecture_settings'],'public_coordinates':'absolute_scaled'}),
        'scaler_decision.json':encoded({'selected_candidate':p['scaler_candidate'],'train_report_sha256':sha256(root/p['scaler_report']),
            'parameters':source_scaler['candidates'][p['scaler_candidate']]['parameters'],'parameters_fit_role':'train','parameters_fit_validation_used':False,
            'parameters_fit_final_test_used':False,'selection_provenance':'Robust IQR selected during earlier Florida scaler development; no new final-station tuning.',
            'inverse':'physical = absolute_scaled * train_scale + train_center, once; no value clipping'}),
        'scaler_report.json':(root/p['scaler_report']).read_bytes(),'scoring_protocol.json':assets['protocol.json'],
        'training_report.json':(root/TRAIN_REL/'report.json').read_bytes(),'fusion_transfer.json':assets['fusion_transfer.json'],
        'metadata_frame.json':assets['metadata_frame.json'],'source_gate.json':assets['source_gate.json'],
        'development_report.json':(root/'data/interim/modeling/reports/four_arch_development_v1/report.json').read_bytes()}
    hashes={n:digest(raw) for n,raw in frozen_bytes.items()};hashes.update({t['model']+'.pt':t['checkpoint_sha256'] for t in trained['records']})
    names={'model_checkpoint':'anchor_v.pt','model_config':'model_config.json','scaler_decision':'scaler_decision.json','scaler_report':'scaler_report.json',
        'scoring_protocol':'scoring_protocol.json','validation_reports':'development_report.json','training_report':'training_report.json',
        'fusion_rule':'fusion_transfer.json','metadata_frame':'metadata_frame.json','source_gate':'source_gate.json',**{'checkpoint_'+c:c+'.pt' for c in MODELS}}
    expected_artifacts={k:{'path':project_rel+'/'+n,'sha256':hashes[n]} for k,n in names.items()}
    timestamp=datetime.fromisoformat(f['frozen_at_utc'])
    if timestamp.utcoffset() is None:raise ValueError('Freeze timestamp lacks timezone')
    split,masks=read_json(root/SPLIT_REL),read_json(root/MASK_REL)
    equal(f,{'status':'frozen_for_final_test','contract_id':'four_arch_final_decision_freeze_v1','split_id':split['split_id'],'mask_plan_id':masks['mask_plan_id'],
        'split_manifest_sha256':sha256(root/SPLIT_REL),'mask_manifest_sha256':sha256(root/MASK_REL),'mask_config_sha256':masks['mask_config_sha256'],
        'final_test_access_reason':REASON,'frozen_at_utc':f['frozen_at_utc'],'frozen_artifacts':expected_artifacts,
        'protocol_sha256':r['protocol_sha256'],'primary':METHODS[-1],'bounded_subset_only':True,'selected_mask_count':126,'post_test_tuning_permitted':False,'optimizer_steps_after_freeze':0})
    equal(data['frozen_artifact_index.json'],expected_artifacts)
    equal(data['input_stage_receipt.json'],{'status':'staged_final_inputs_after_valid_freeze_v1','freeze_sha256':r['final_freeze_sha256'],
        'files':p['final_input_sha256'],'final_test_loader_constructed':False})
    with np.load(io.BytesIO(assets['scored_cells.npz']),allow_pickle=False) as saved:
        if set(saved.files)!={'quantiles','targets','interpolation_available'}:raise ValueError('Final NPZ members differ')
        q,y,available=saved['quantiles'],saved['targets'],saved['interpolation_available']
    if (q.shape!=(102072,6,5) or y.shape!=(102072,) or available.shape!=(102072,) or q.dtype.str!='<f8' or y.dtype.str!='<f8'
        or available.dtype.str!='|u1' or not np.isfinite(q).all() or not np.isfinite(y).all() or np.any(np.diff(q,axis=2)<0)
        or not np.all((available==0)|(available==1))):raise ValueError('Final physical arrays invalid')
    for i in (0,1,3,4):
        if not np.array_equal(q[:,i,:],np.repeat(q[:,i,2:3],5,axis=1)):raise ValueError('Point reference quantiles differ')
    completion=data['forecasts_completion.json'];offset=0;checkpoints={t['model']:t['checkpoint_sha256'] for t in trained['records']}
    equal({k:v for k,v in completion.items() if k!='artifacts'}, {'contract_id':'four_arch_all_final_forecasts_before_targets_v1',
        'identity_sha256':r['identity_sha256'],'freeze_sha256':r['final_freeze_sha256'],'frame_sha256':digest_json(frame),'case_count':126,'row_count':102072,'target_views_opened':0})
    if len(completion['artifacts'])!=126:raise ValueError('Final case receipts incomplete')
    rules=data['fusion_transfer.json'];iqrs=p['metric_normalizer_iqr_by_channel'];max_delta=0.
    for meta,a in zip(frame['examples'],completion['artifacts']):
        n=meta['masked_steps_per_channel']*len(meta['parameter_codes']);qs=q[offset:offset+n];av=available[offset:offset+n]
        if (a['example_id']!=meta['example_id'] or a['manifest']!='forecasts/'+meta['example_id']+'/prediction_manifest.json' or a['row_count']!=n
            or a['predictions_sha256']!=npy_sha(np,qs) or a['availability_sha256']!=npy_sha(np,av)):raise ValueError('Scored cells differ from committed target-free forecast bytes')
        for field in ('manifest_sha256','draws_sha256'):
            if len(a[field])!=64 or any(c not in '0123456789abcdef' for c in a[field]):raise ValueError('Invalid retained artifact hash')
        codes=np.asarray(sorted(meta['parameter_codes'])*meta['masked_steps_per_channel'])
        for c in sorted(meta['parameter_codes']):
            g=next(g for g in rules['groups'] if (g['window_family'],g['parameter_code'])==(meta['window_family'],c));w=[g['weights'][name] for name in MODELS]
            if min(w)<.1 or not math.isclose(sum(w),1.):raise ValueError('Four members no longer contribute')
            take=codes==c;part=qs[take];raw=sum(weight*part[:,i,:] for weight,i in zip(w,(1,2,3,4)))
            expected=raw.copy();expected[:,1]=np.minimum(raw[:,2],raw[:,1]-g['delta50_iqr']*iqrs[c]);expected[:,3]=np.maximum(raw[:,2],raw[:,3]+g['delta50_iqr']*iqrs[c])
            expected[:,0]=np.minimum(expected[:,1],raw[:,0]-g['delta90_iqr']*iqrs[c]);expected[:,4]=np.maximum(expected[:,3],raw[:,4]+g['delta90_iqr']*iqrs[c])
            max_delta=max(max_delta,float(np.max(np.abs(expected-part[:,5,:]))))
            if not np.allclose(expected,part[:,5,:],rtol=2e-12,atol=1e-12):raise ValueError('Final hybrid differs from frozen physical rule')
        offset+=n
    access=data['target_access_log.json'];allowed=sorted(m['source_dataset_index'] for m in frame['examples']);opened=access['opened_source_indices_this_process'];reused=access['reused_committed_target_examples']
    if type(reused) is not int or not 0<=reused<=126 or len(opened)!=len(set(opened)) or not set(opened)<=set(allowed) or len(opened)+reused!=126:raise ValueError('Final target access/resume scope differs')
    equal({k:v for k,v in access.items() if k not in ('opened_source_indices_this_process','reused_committed_target_examples')},
        {'contract_id':'four_arch_final_target_access_v1','completion_sha256':digest(assets['forecasts_completion.json']),'allowed_source_indices':allowed,
         'committed_target_examples':126,'all_forecasts_verified_before_target_views':True,'no_post_test_refitting':True,'validation_used':False,'final_test_used':True,'optimizer_steps':0})
    rows=independent_cells(np,frame,q,y,available,iqrs);strata,macro=independent_aggregate(rows)
    equal(rows,csv_rows(assets['example_channel_scores.csv']));equal(strata,csv_rows(assets['stratum_scores.csv']))
    s=data['summary.json'];equal(macro,s['macro_by_method']);_,common=independent_aggregate([r for r in rows if r['interpolation_common_support']]);equal(common,s['common_interpolation_support_macro'])
    family=[{'window_family':fam,'parameter_code':c,'method':method,**{m:average(r[m] for r in strata if (r['window_family'],r['parameter_code'],r['method'])==(fam,c,method)) for m in METRICS}}
        for fam in ('short','medium','long') for c in CODES for method in METHODS]
    equal(family,s['by_family_channel']);common_index={x['method']:x for x in common}
    equal(s['descriptive_paired_point_contrasts'],[{'method':m,'reference':'interpolation','common_support_macro_nmae_difference':common_index[m]['nmae']-common_index['interpolation']['nmae'],'confidence_interval_computed':False} for m in METHODS if m!='interpolation'])
    summary_flags={'station_id':'USGS-11447650','role':'final_test','primary':METHODS[-1],'selected_masks':126,'universe_masks':46608,'target_cell_count':102072,
        'selected_channel_strata':108,'case_score_rows':1296,'stratum_score_rows':648,'interpolation_available_channel_cases':sum(r['method']=='interpolation' and r['available'] for r in rows),
        'selected_overlap_cluster_ids':len({m['overlap_cluster_id'] for m in frame['examples']}),'full_46608_benchmark_completed':False,
        'new_station_population_confidence_interval_claimed':False,'confidence_intervals_computed':False,'calibration_transfer_from_2k_fit3_to_20k_all5':True,
        'coverage_guarantee_claimed':False,'validation_used':False,'final_test_used':True,'post_test_refitting':False,'optimizer_steps':0}
    equal(summary_flags,{k:s[k] for k in summary_flags})
    result={'status':'passed_four_arch_bounded_final_archive_v1','source_zip_sha256':sha256(source),'report_sha256':digest(assets['report.json']),
        'identity_sha256':r['identity_sha256'],'protocol_sha256':r['protocol_sha256'],'final_freeze_sha256':r['final_freeze_sha256'],
        'output_hashes_verified':16,'frozen_artifact_bindings_verified':len(expected_artifacts),'checkpoint_bindings_verified':4,
        'real_final_cells_replayed':102072,'forecast_array_hashes_reconstructed':252,'real_case_scores_replayed':len(rows),'real_stratum_scores_replayed':len(strata),
        'all_numerical_summaries_independently_reconstructed':True,'max_frozen_hybrid_cell_difference':max_delta,
        'raw_draws_or_checkpoint_tensor_bytes_replayed_locally':False,'new_final_loader_or_inference_run_locally':False,
        'post_test_refitting':False,'optimizer_steps':0,'validation_used':False,'final_test_evaluation_completed':True,'full_46608_benchmark_completed':False}
    return assets,result


def archive(root,source):
    assets,result=validate(root,source);folder=Path(root)/REPORT_REL;folder.mkdir(parents=True,exist_ok=True)
    for name,raw in {**assets,'results.zip':Path(source).read_bytes(),'archive_validation.json':encoded(result)}.items():
        path=folder/name
        if path.exists() and path.read_bytes()!=raw:raise ValueError('Existing final archive differs')
        if not path.exists():path.write_bytes(raw)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('archive',type=Path)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);a=parser.parse_args()
    import sys
    numeric=a.root/'data/interim/modeling/local_numeric_runtime_v1'
    if numeric.is_dir():sys.path.insert(0,str(numeric))
    print(json.dumps(archive(a.root,a.archive),indent=2))
