"""Validate residual score ZIP lineage and independently replay its aggregates.

No raw target views, learner, optimizer, new draws or global holdouts are used.
The 4320 reused reference rows must remain exactly equal to their old archive.
"""
from __future__ import annotations
import argparse,csv,hashlib,io,json,math,zipfile
from collections import defaultdict
from pathlib import Path
from station_holdout_development_v1 import atomic_json,read_json,sha256

REPORT_REL='data/interim/modeling/reports/interpolation_anchor_scores_v1'
METRICS=('nmae','signed_bias_iqr','wis','coverage50','coverage90','width50_iqr','width90_iqr')
RAW=('mae_raw','signed_bias_raw','wis_raw')
MODELS=('epsilon','v','deterministic_tcn','anchor_v','anchor_tcn','interpolation')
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
    release=read_json(root/'dist/interpolation_anchor_scores_v1_release.json')
    protocol=read_json(root/release['scoring_protocol'])
    pilot=read_json(root/'configs/modeling/interpolation_anchor_pilot_protocol_v1.json')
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
    expected_identity={'contract_id':'interpolation_anchor_score_run_v1','scoring_protocol_sha256':sha256(root/release['scoring_protocol']),
        'payload_manifest_sha256':payload_sha,'prediction_report_sha256':protocol['prediction_report_sha256'],
        'prediction_identity_sha256':protocol['prediction_identity_sha256'],'completion_manifest_sha256':protocol['completion_manifest_sha256'],
        'reference_score_report_sha256':protocol['reference_score_report_sha256'],'environment':identity['environment']}
    if identity!=expected_identity or digest(encoded(expected_identity))!=report['identity_sha256'] or digest(assets['identity.json'])!=report['identity_sha256']:
        raise ValueError('Scoring identity did not reconstruct')
    expected={'status':'completed_interpolation_anchor_pilot_scoring_v1','scoring_protocol_sha256':sha256(root/release['scoring_protocol']),
        'prediction_report_sha256':protocol['prediction_report_sha256'],'completion_manifest_sha256':protocol['completion_manifest_sha256'],
        'selected_example_count':630,'target_view_count':630,'actual_prediction_csv_bytes_verified':10,
        'actual_terminal_checkpoint_bytes_verified':10,'all_sources_unchanged_after_scoring':True,
        'optimizer_steps':0,'new_reverse_draws':0,'heldout_targets_accessed':True,'validation_used':False,'final_test_used':False,
        'confidence_intervals_computed':False,'final_model_selected':False,'hybrid_or_calibration_fitted':False,'new_example_channel_score_rows':2160,
        'old_reference_example_channel_rows_reused':4320,'reference_score_report_sha256':protocol['reference_score_report_sha256'],
        'old_raw_predictions_rescored':False}
    for k,v in expected.items():
        if report.get(k)!=v:raise ValueError('Score report gate differs: '+k)
    if report['summary']!=summary:raise ValueError('Report and summary differ')
    if [a['path'] for a in report['output_artifacts']]!=list(FILES[1:]):raise ValueError('Output allowlist differs')
    for item in report['output_artifacts']:
        if digest(assets[item['path']])!=item['sha256']:raise ValueError('Score artifact bytes differ: '+item['path'])
    expected_gate={'status':'passed_all_bytes_before_any_target_access','prediction_report_sha256':protocol['prediction_report_sha256'],
        'prediction_identity_sha256':protocol['prediction_identity_sha256'],'completion_manifest_sha256':protocol['completion_manifest_sha256'],
        'verified_receipt_count':10,'selected_example_count':630,'target_views_opened_at_gate':0,'validation_used':False,'final_test_used':False}
    for k,v in expected_gate.items():
        if gate.get(k)!=v:raise ValueError('Pre-target gate differs: '+k)
    generation=read_json(root/'configs/modeling/interpolation_anchor_predictions_protocol_v1_1.json')
    training=read_json(root/generation['training_report'])
    prediction=read_json(root/protocol['prediction_report'])
    manifest_lookup=read_json(root/protocol['expected_manifests'])
    ck={(r['fold_id'],r['model']):r['checkpoint_sha256'] for r in training['records']}
    actual_ck={(r['fold_id'],r['model']):r['checkpoint_sha256'] for r in gate['checkpoints']}
    if len(gate['checkpoints'])!=10 or actual_ck!=ck:raise ValueError('Checkpoint gate differs from R4')
    artifact={(r['fold_id'],r['model']):r for r in prediction['artifacts']}
    if len(gate['prediction_artifacts'])!=10 or len({(r['fold_id'],r['model']) for r in gate['prediction_artifacts']})!=10:raise ValueError('CSV gate incomplete')
    for item in gate['prediction_artifacts']:
        expected_artifact=artifact[(item['fold_id'],item['model'])]
        for key in ('prediction_manifest_sha256','prediction_csv_sha256'):
            if item[key]!=expected_artifact[key]:raise ValueError('CSV gate byte binding differs')
        if item['csv_checks']!=manifest_lookup[expected_artifact['prediction_manifest']]['full_manifest']['csv_checks']:
            raise ValueError('CSV gate content/support proof differs')
    from interpolation_anchor_score_references_v1 import load_reference_scores
    reference_rows,reference_proof=load_reference_scores(root,pilot,protocol['reference_score_file_sha256'])
    if gate.get('frozen_reference_scores')!=reference_proof:raise ValueError('Reference score provenance gate differs')
    examples=parse_table(assets['example_channel_scores.csv']);strata=parse_table(assets['stratum_scores.csv'])
    old_kinds={'epsilon','v','deterministic_tcn','interpolation'}
    row_key=lambda row:tuple(row[k] for k in ('fold_id','model','example_id','parameter_code'))
    reused=[row for row in examples if row['model'] in old_kinds]
    if len(reused)!=4320 or {row_key(r):r for r in reused}!={row_key(r):r for r in reference_rows}:
        raise ValueError('Frozen reference score rows were changed or not reused exactly')
    if len(examples)!=6480 or len(strata)!=3240:raise ValueError('Score table cardinality differs')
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
        probabilistic=row['model'] in ('epsilon','v','anchor_v')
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
    pairs=[(r['candidate'],r['reference']) for r in summary.get('paired_candidate_point_contrasts',[])]
    if pairs!=[tuple(pair) for pair in protocol['candidate_contrasts']]:raise ValueError('Candidate contrast pair allowlist differs')
    for contrast in summary['paired_candidate_point_contrasts']:
        if contrast['confidence_interval'] is not None:raise ValueError('Unregistered contrast CI')
        if [row['fold_id'] for row in contrast['folds']]!=core+bad:raise ValueError('Contrast fold order/scope differs')
        values=[]
        for item in contrast['folds']:
            fid=item['fold_id'];a=aggregate([fid],contrast['candidate'])['nmae'];b=aggregate([fid],contrast['reference'])['nmae']
            if not close(a-b,item['nmae_candidate_minus_reference']) or item['common_example_channel_count']!=216:
                raise ValueError('Independent candidate paired contrast differs')
            if fid in core:values.append(a-b)
        if not close(mean(values),contrast['primary_core_mean_nmae_difference']):raise ValueError('Candidate contrast core mean differs')
    if summary.get('reference_scores_reused_without_old_raw_rescoring') is not True or summary.get('evaluation_reuse_disclosure')!=pilot['evaluation_reuse_disclosure']:
        raise ValueError('Exploratory/reference disclosure differs')
    if summary['stratum_count_total']!=3240 or summary['example_channel_score_count']!=6480 or summary['interpolation_available_example_channel_count']!=1080:
        raise ValueError('Summary cardinalities differ')
    if summary['confidence_intervals_computed'] or summary['automatic_model_selection_performed']:raise ValueError('Unexpected CI/selection')
    validation={'status':'passed_residual_score_zip_lineage_and_independent_aggregate_audit_v1','source_zip_sha256':sha256(source),
        'report_sha256':digest(assets['report.json']),'identity_sha256':report['identity_sha256'],
        'archive_file_hashes_verified':5,'gate_checkpoint_bindings_verified':10,'gate_prediction_bindings_verified':10,
        'example_channel_rows_verified':6480,'stratum_rows_recomputed':3240,
        'frozen_reference_rows_reused_exactly':4320,'new_example_channel_rows_verified':2160,
        'candidate_paired_contrasts_recomputed':len(pairs),'maximum_stratum_reconstruction_absolute_error':maximum_error,
        'all_macros_and_common_support_contrasts_recomputed':True,'normalization_and_probability_constraints_passed':True,
        'raw_learned_prediction_csvs_provided_locally':False,'learned_per_cell_metrics_independently_recomputed':False,
        'optimizer_steps':0,'new_reverse_draws':0,'validation_used':False,'final_test_used':False}
    return assets,examples,strata,validation


def ingest(root,source):
    root,source=Path(root).resolve(),Path(source)
    assets,examples,strata,validation=validate(root,source)
    folder=root/REPORT_REL;folder.mkdir(parents=True,exist_ok=True)
    for name,data in {**assets,'results.zip':source.read_bytes()}.items():
        path=folder/name
        if path.exists() and sha256(path)!=digest(data):raise ValueError('Existing residual score archive differs')
        path.write_bytes(data)
    atomic_json(folder/'archive_validation.json',validation)
    return validation

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('archive',type=Path)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);args=parser.parse_args()
    print(json.dumps(ingest(args.root,args.archive),indent=2))
