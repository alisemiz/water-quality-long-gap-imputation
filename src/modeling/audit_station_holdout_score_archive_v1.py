"""Validate the six-file score ZIP and independently reconstruct its aggregates.

Optional source audit rechecks ONLY already-scored TRAIN masks/interpolation.
No learner, optimizer, new diffusion draw, Florida or California access exists.
"""
from __future__ import annotations
import argparse,csv,hashlib,io,json,math,zipfile
from collections import defaultdict
from pathlib import Path
from station_holdout_development_v1 import atomic_json,read_json,sha256

REPORT_REL='data/interim/modeling/reports/station_holdout_pilot_scores_v1'
METRICS=('nmae','signed_bias_iqr','wis','coverage50','coverage90','width50_iqr','width90_iqr')
RAW=('mae_raw','signed_bias_raw','wis_raw')
MODELS=('epsilon','v','deterministic_tcn','interpolation')
FILES=('report.json','identity.json','gate.json','summary.json','example_channel_scores.csv','stratum_scores.csv')
COUNTS=('masked_steps_per_channel','selected_target_cell_count','scored_target_cell_count','selected_example_channel_count','scored_example_channel_count')

def digest(data):return hashlib.sha256(data).hexdigest()
def encoded(value):return (json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8')
def mean(values):
    values=list(values)
    return math.fsum(values)/len(values) if values else None
def close(a,b):
    if a is None or b is None:return a is b
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-11)
def parse_table(raw):
    rows=list(csv.DictReader(io.StringIO(raw.decode('utf-8'))))
    for row in rows:
        for k in (*METRICS,*RAW,'fit_iqr_raw'):
            if k in row:row[k]=float(row[k]) if row[k]!='' else None
        for k in COUNTS:
            if k in row:row[k]=int(row[k])
        if 'available' in row:
            if row['available'] not in ('True','False'):raise ValueError('Invalid availability')
            row['available']=row['available']=='True'
    return rows

def validate(root,source):
    root,source=Path(root).resolve(),Path(source)
    release=read_json(root/'dist/station_holdout_scores_v1_release.json')
    protocol=read_json(root/release['scoring_protocol'])
    pilot=read_json(root/'configs/modeling/station_holdout_pilot_protocol_v1.json')
    if sha256(root/release['package'])!=release['package_sha256'] or sha256(root/release['scoring_protocol'])!=release['scoring_protocol_sha256']:
        raise ValueError('Scoring package/protocol changed')
    for relative,expected in {**protocol['payload_dependency_sha256'],**pilot['frozen_dependency_sha256']}.items():
        if sha256(root/relative)!=expected:raise ValueError('Frozen dependency changed: '+relative)
    with zipfile.ZipFile(root/release['package']) as package:payload_sha=digest(package.read('payload_manifest.json'))
    with zipfile.ZipFile(source) as archive:
        entries=archive.infolist()
        if len(entries)!=6 or {i.filename for i in entries}!=set(FILES) or any(i.file_size>10_000_000 for i in entries):
            raise ValueError('Unexpected ZIP names/count/sizes')
        if archive.testzip() is not None:raise ValueError('ZIP CRC failed')
        assets={name:archive.read(name) for name in FILES}
    report=json.loads(assets['report.json']);identity=json.loads(assets['identity.json']);summary=json.loads(assets['summary.json']);gate=json.loads(assets['gate.json'])
    expected_identity={'contract_id':'station_holdout_pilot_score_run_v1','scoring_protocol_sha256':sha256(root/release['scoring_protocol']),
        'payload_manifest_sha256':payload_sha,'prediction_report_sha256':protocol['prediction_report_sha256'],
        'prediction_identity_sha256':protocol['prediction_identity_sha256'],'completion_manifest_sha256':protocol['completion_manifest_sha256'],
        'environment':identity['environment']}
    if identity!=expected_identity or digest(encoded(expected_identity))!=report['identity_sha256'] or digest(assets['identity.json'])!=report['identity_sha256']:
        raise ValueError('Scoring identity did not reconstruct')
    expected={'status':'completed_station_holdout_pilot_scoring_v1','scoring_protocol_sha256':sha256(root/release['scoring_protocol']),
        'prediction_report_sha256':protocol['prediction_report_sha256'],'completion_manifest_sha256':protocol['completion_manifest_sha256'],
        'selected_example_count':630,'target_view_count':630,'actual_prediction_csv_bytes_verified':20,
        'actual_terminal_checkpoint_bytes_verified':15,'all_sources_unchanged_after_scoring':True,
        'optimizer_steps':0,'new_reverse_draws':0,'heldout_targets_accessed':True,'validation_used':False,'final_test_used':False,
        'confidence_intervals_computed':False,'final_model_selected':False,'hybrid_or_calibration_fitted':False}
    for k,v in expected.items():
        if report.get(k)!=v:raise ValueError('Score report gate differs: '+k)
    if report['summary']!=summary:raise ValueError('Report and summary differ')
    if [a['path'] for a in report['output_artifacts']]!=list(FILES[1:]):raise ValueError('Output allowlist differs')
    for item in report['output_artifacts']:
        if digest(assets[item['path']])!=item['sha256']:raise ValueError('Score artifact bytes differ: '+item['path'])
    expected_gate={'status':'passed_all_bytes_before_any_target_access','prediction_report_sha256':protocol['prediction_report_sha256'],
        'prediction_identity_sha256':protocol['prediction_identity_sha256'],'completion_manifest_sha256':protocol['completion_manifest_sha256'],
        'verified_receipt_count':15,'selected_example_count':630,'target_views_opened_at_gate':0,'validation_used':False,'final_test_used':False}
    for k,v in expected_gate.items():
        if gate.get(k)!=v:raise ValueError('Pre-target gate differs: '+k)
    training=read_json(root/'data/interim/modeling/reports/station_holdout_pilot_training_v1/report.json')
    prediction=read_json(root/protocol['prediction_report'])
    manifest_lookup=read_json(root/protocol['expected_manifests'])
    ck={(r['fold_id'],r['model']):r['checkpoint_sha256'] for r in training['records']}
    actual_ck={(r['fold_id'],r['model']):r['checkpoint_sha256'] for r in gate['checkpoints']}
    if len(gate['checkpoints'])!=15 or actual_ck!=ck:raise ValueError('Checkpoint gate differs from R4')
    artifact={(r['fold_id'],r['model']):r for r in prediction['artifacts']}
    if len(gate['prediction_artifacts'])!=20 or len({(r['fold_id'],r['model']) for r in gate['prediction_artifacts']})!=20:raise ValueError('CSV gate incomplete')
    for item in gate['prediction_artifacts']:
        expected_artifact=artifact[(item['fold_id'],item['model'])]
        for key in ('prediction_manifest_sha256','prediction_csv_sha256'):
            if item[key]!=expected_artifact[key]:raise ValueError('CSV gate byte binding differs')
        if item['csv_checks']!=manifest_lookup[expected_artifact['prediction_manifest']]['full_manifest']['csv_checks']:
            raise ValueError('CSV gate content/support proof differs')
    examples=parse_table(assets['example_channel_scores.csv']);strata=parse_table(assets['stratum_scores.csv'])
    if len(examples)!=4320 or len(strata)!=2160:raise ValueError('Score table cardinality differs')
    expected_cases={}
    for fold in pilot['folds']:
        norms=fold['metric_normalizer_iqr_by_channel']
        for meta in read_json(root/fold['evaluation_selection'])['examples']:
            for kind in MODELS:
                for code in meta['parameter_codes']:expected_cases[(fold['fold_id'],kind,meta['example_id'],code)]=(meta,norms[code])
    seen=set();groups=defaultdict(list)
    for row in examples:
        key=tuple(row[k] for k in ('fold_id','model','example_id','parameter_code'))
        if key in seen or key not in expected_cases:raise ValueError('Unexpected/duplicate example score')
        seen.add(key);meta,scale=expected_cases[key]
        for field in ('station_id','window_family','pattern_id','masked_steps_per_channel'):
            if row[field]!=meta[field]:raise ValueError('Example score metadata differs')
        n=meta['masked_steps_per_channel']
        if not row['available'] or row['selected_target_cell_count']!=n or row['scored_target_cell_count']!=n or row['fit_iqr_raw']!=scale:
            raise ValueError('Example support/FIT IQR differs')
        if not all(row[m] is None or math.isfinite(row[m]) for m in (*METRICS,*RAW)):raise ValueError('Nonfinite metric')
        if not close(row['nmae'],row['mae_raw']/scale) or not close(row['signed_bias_iqr'],row['signed_bias_raw']/scale) or row['nmae']+1e-10<abs(row['signed_bias_iqr']):
            raise ValueError('Raw/normalized MAE or bias inconsistent')
        probabilistic=row['model'] in ('epsilon','v')
        for metric in ('wis','wis_raw','coverage50','coverage90','width50_iqr','width90_iqr'):
            if probabilistic!=(row[metric] is not None):raise ValueError('Point/interval metric contract differs')
        if probabilistic:
            if not 0<=row['coverage50']<=row['coverage90']<=1 or not 0<=row['width50_iqr']<=row['width90_iqr']:raise ValueError('Coverage/width constraints fail')
            if not close(row['wis'],row['wis_raw']/scale) or row['wis']+1e-10<.2*row['nmae']:raise ValueError('WIS normalization/lower bound fail')
            if row['wis']+1e-10<(.25*row['width50_iqr']+.05*row['width90_iqr'])/2.5:raise ValueError('WIS width lower bound fail')
            for metric in ('coverage50','coverage90'):
                if not math.isclose(row[metric]*n,round(row[metric]*n),abs_tol=1e-7):raise ValueError('Coverage does not reflect integer hit counts')
        skey=tuple(row[k] for k in ('fold_id','model','window_family','pattern_id','masked_steps_per_channel','parameter_code'))
        groups[skey].append(row)
    if seen!=set(expected_cases):raise ValueError('Fixed example score scope differs')
    reconstructed={}
    for key,rows in groups.items():
        if len(rows)!=2:raise ValueError('Expected exactly two masks per stratum')
        reconstructed[key]={m:mean(r[m] for r in rows) if rows[0][m] is not None else None for m in (*METRICS,*RAW)}
    seen_strata=set();maximum_error=0.0
    for row in strata:
        key=tuple(row[k] for k in ('fold_id','model','window_family','pattern_id','masked_steps_per_channel','parameter_code'))
        if key in seen_strata or key not in reconstructed:raise ValueError('Unexpected/duplicate stratum')
        seen_strata.add(key)
        if row['selected_example_channel_count']!=2 or row['scored_example_channel_count']!=2 or row['selected_target_cell_count']!=2*key[4] or row['scored_target_cell_count']!=2*key[4]:raise ValueError('Stratum support differs')
        for m,value in reconstructed[key].items():
            if not close(value,row[m]):raise ValueError('Independent stratum mean differs: '+m)
            if value is not None:maximum_error=max(maximum_error,abs(value-row[m]))
    if seen_strata!=set(reconstructed):raise ValueError('Stratum universe differs')
    # Reconstruct every station, family, channel and family/channel macro using
    # dictionary grouping rather than the original scorer implementation.
    core=[f['fold_id'] for f in pilot['folds'] if f['fold_identity']['reporting_group']=='primary_core']
    bad=[f['fold_id'] for f in pilot['folds'] if f['fold_identity']['reporting_group']=='supplemental_partial_channel']
    def aggregate(folds,kind,filters=()):
        per_fold=[]
        for fid in folds:
            keys=[k for k in reconstructed if k[0]==fid and k[1]==kind and all(k[pos]==value for pos,value in filters)]
            per_fold.append({m:mean(reconstructed[k][m] for k in keys) if keys and reconstructed[keys[0]][m] is not None else None for m in METRICS})
        return {m:mean(r[m] for r in per_fold) if per_fold and per_fold[0][m] is not None else None for m in METRICS}
    for table,folds,dimensions in (('primary_core_station_macro',core,()),('supplemental_partial_channel_station_macro',bad,()),
        ('common_support_core_station_macro',core,()),('core_by_family',core,(('window_family',2),)),
        ('core_by_channel',core,(('parameter_code',5),)),('core_by_family_channel',core,(('window_family',2),('parameter_code',5)))):
        for row in summary[table]:
            expected_metrics=aggregate(folds,row['model'],[(pos,row[field]) for field,pos in dimensions])
            for m,v in expected_metrics.items():
                if not close(v,row[m]):raise ValueError('Independent macro differs: '+table+'/'+m)
    for row in summary['fold_metrics']:
        for m,v in aggregate([row['fold_id']],row['model']).items():
            if not close(v,row[m]):raise ValueError('Independent fold mean differs')
        if row['selected_stratum_count']!=108 or row['scored_stratum_count']!=108 or row['scored_example_channel_count']!=216 or row['scored_target_cell_count']!=102072:raise ValueError('Fold support differs')
    for contrast in summary['common_support_point_contrasts']:
        values=[]
        for item in contrast['folds']:
            fid=item['fold_id'];difference=aggregate([fid],contrast['model'])['nmae']-aggregate([fid],'interpolation')['nmae']
            if not close(difference,item['nmae_model_minus_interpolation']) or item['common_example_channel_count']!=216:raise ValueError('Paired contrast differs')
            if fid in core:values.append(difference)
        if not close(mean(values),contrast['primary_core_mean_nmae_difference']) or contrast['confidence_interval'] is not None:raise ValueError('Core contrast/CI differs')
    validation={'status':'passed_score_zip_lineage_and_independent_aggregate_audit_v1','source_zip_sha256':sha256(source),
        'report_sha256':digest(assets['report.json']),'identity_sha256':report['identity_sha256'],
        'archive_file_hashes_verified':5,'gate_checkpoint_bindings_verified':15,'gate_prediction_bindings_verified':20,
        'example_channel_rows_verified':4320,'stratum_rows_recomputed':2160,'maximum_stratum_reconstruction_absolute_error':maximum_error,
        'all_macros_and_common_support_contrasts_recomputed':True,'normalization_and_probability_constraints_passed':True,
        'raw_learned_prediction_csvs_provided_locally':False,'learned_per_cell_metrics_independently_recomputed':False,
        'optimizer_steps':0,'new_reverse_draws':0,'validation_used':False,'final_test_used':False}
    return assets,examples,strata,validation

def source_audits(root,examples):
    from multistation_dataset import CHANNEL_CODES,MultistationMaskedDataset,parse_utc
    root=Path(root);pilot=read_json(root/'configs/modeling/station_holdout_pilot_protocol_v1.json')
    expected={(r['fold_id'],r['example_id'],r['parameter_code']):r for r in examples if r['model']=='interpolation'}
    print('Loading frozen TRAIN for a read-only audit of already-scored interpolation and visible-boundary feasibility...',flush=True)
    base=MultistationMaskedDataset(root,'train')
    views,cells,max_error=0,0,0.0
    for fold in pilot['folds']:
        scales=fold['metric_normalizer_iqr_by_channel']
        for chosen in read_json(root/fold['evaluation_selection'])['examples']:
            index=chosen['source_dataset_index'];sid,meta=base.examples[index]
            if sid!=fold['fold_identity']['heldout_station_id'] or meta['example_id']!=chosen['example_id']:raise ValueError('Source-audit scope differs')
            inputs=base.model_inputs_at(index);target,mask=base.loss_targets_at(index);views+=1
            first=int((parse_utc(meta['mask_start_utc'])-parse_utc(meta['window_start_utc'])).total_seconds()//900)
            last=first+meta['masked_steps_per_channel']
            for code in meta['parameter_codes']:
                c=CHANNEL_CODES.index(code)
                left=[t for t in range(first) if inputs.input_mask[t*5+c]]
                right=[t for t in range(last,inputs.shape[0]) if inputs.input_mask[t*5+c]]
                if not left or not right:raise ValueError('Archive claimed interpolation support but source lacks a visible boundary')
                a,b=left[-1],right[0];ya,yb=inputs.values_raw[a*5+c],inputs.values_raw[b*5+c]
                errors=[]
                for t in range(first,last):
                    flat=t*5+c
                    if not mask[flat] or inputs.input_mask[flat] or not math.isnan(inputs.values_raw[flat]):raise ValueError('Source audit mask/condition separation differs')
                    pred=ya+(yb-ya)*(t-a)/(b-a)
                    errors.append(pred-target[flat]);cells+=1
                mae=mean(abs(e) for e in errors);bias=mean(errors)
                row=expected[(fold['fold_id'],meta['example_id'],code)]
                for name,value in (('mae_raw',mae),('signed_bias_raw',bias),('nmae',mae/scales[code]),('signed_bias_iqr',bias/scales[code])):
                    if not close(value,row[name]):raise ValueError('Independent source interpolation differs: '+name)
                    max_error=max(max_error,abs(value-row[name]))
        print(f'Source interpolation audit passed: {fold["fold_id"]}.',flush=True)
    # Structural flags only: do not read blackout numeric values to design an
    # anchor. Check all original TRAIN masks and the paired optimizer schedules.
    availability={};all_counts=defaultdict(int);by_station=defaultdict(lambda:defaultdict(int))
    for index,(sid,meta) in enumerate(base.examples):
        station=base.stations[sid]
        start=int((parse_utc(meta['window_start_utc'])-station.grid_start_utc).total_seconds()//900)
        first=int((parse_utc(meta['mask_start_utc'])-station.grid_start_utc).total_seconds()//900)
        last=first+meta['masked_steps_per_channel'];end=start+meta['window_steps']
        statuses=[]
        for code in meta['parameter_codes']:
            eligible=station.eligible_by_channel[CHANNEL_CODES.index(code)]
            left=any(eligible[start:first]);right=any(eligible[last:end])
            status='both' if left and right else 'left_only' if left else 'right_only' if right else 'neither'
            all_counts[status]+=1;by_station[sid][status]+=1;statuses.append(status)
        availability[index]=statuses
    schedules=[]
    for fold in pilot['folds']:
        counts=defaultdict(int)
        for batch in read_json(root/fold['fit_schedule'])['batches']:
            for item in batch['examples']:
                if item['station_id'] not in fold['fold_identity']['fit_station_ids']:raise ValueError('Boundary probe crossed fit allowlist')
                for status in availability[item['source_dataset_index']]:counts[status]+=1
        schedules.append({'fold_id':fold['fold_id'],'scheduled_example_draw_count':4000,'target_channel_draw_boundary_counts':dict(counts)})
    return {'status':'passed_independent_source_interpolation_audit_v1','audit_target_scope':'Only the same 630 already-scored TRAIN internal-heldout masks; readonly replay, no model or calibration fit.',
        'already_scored_target_views_reopened_for_audit':views,'interpolation_target_cells_recomputed':cells,
        'maximum_interpolation_metric_absolute_difference':max_error,'optimizer_steps':0,'new_reverse_draws':0,'validation_used':False,'final_test_used':False},\
        {'status':'completed_train_visible_boundary_feasibility_v1','numeric_blackout_values_used_for_boundary_probe':False,
         'original_train_example_count':len(base.examples),'target_channel_example_boundary_counts':dict(all_counts),
         'by_station':{s:dict(v) for s,v in by_station.items()},'paired_fit_schedules':schedules,
         'old_data_masks_or_schedules_modified':False,'model_training_started':False}

def run(root,source,*,with_source_audit=False):
    root,source=Path(root).resolve(),Path(source)
    assets,examples,strata,validation=validate(root,source)
    folder=root/REPORT_REL;folder.mkdir(parents=True,exist_ok=True)
    for name,data in assets.items():
        path=folder/name
        if path.exists() and sha256(path)!=digest(data):raise ValueError('Existing archived score artifact differs')
        path.write_bytes(data)
    (folder/'results.zip').write_bytes(source.read_bytes())
    atomic_json(folder/'archive_validation.json',validation)
    print(json.dumps(validation,indent=2),flush=True)
    if with_source_audit:
        audit,boundary=source_audits(root,examples)
        atomic_json(folder/'independent_interpolation_audit.json',audit)
        atomic_json(folder/'train_boundary_feasibility.json',boundary)
        print(json.dumps(audit,indent=2),flush=True);print(json.dumps(boundary,indent=2),flush=True)
    return validation

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('archive',type=Path)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);parser.add_argument('--source-audit',action='store_true')
    args=parser.parse_args();run(args.root,args.archive,with_source_audit=args.source_audit)
