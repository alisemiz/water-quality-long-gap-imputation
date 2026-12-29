"""Reuse byte-frozen old scores on identical keys; no raw target API here."""
import math
from pathlib import Path
from audit_station_holdout_score_archive_v1 import parse_table,MODELS as OLD_MODELS
from station_holdout_scoring_metrics_v1 import build_summary as old_summary
from station_holdout_development_v1 import read_json,sha256
from interpolation_anchor_scoring_metrics_v1 import make_strata,fold_means,average

REFERENCE_REL='data/interim/modeling/reports/station_holdout_pilot_scores_v1'
REFERENCE_FILES=('report.json','identity.json','gate.json','summary.json',
                 'example_channel_scores.csv','stratum_scores.csv')

def load_reference_scores(payload,pilot,expected_hashes):
    """Check old byte lineage + same mask/scaler scope before any new targets."""
    payload=Path(payload)
    if set(expected_hashes)!={f'{REFERENCE_REL}/{name}' for name in REFERENCE_FILES}:
        raise ValueError('Old score file allowlist differs')
    for name,expected in expected_hashes.items():
        if sha256(payload/name)!=expected:raise ValueError('Frozen old score bytes differ: '+name)
    report=read_json(payload/REFERENCE_REL/'report.json')
    if report['status']!='completed_station_holdout_pilot_scoring_v1' or report['validation_used'] or report['final_test_used']:
        raise ValueError('Wrong old reference score run')
    for artifact in report['output_artifacts']:
        relative=f"{REFERENCE_REL}/{artifact['path']}"
        if relative not in expected_hashes or sha256(payload/relative)!=artifact['sha256']:
            raise ValueError('Old score report artifact binding differs')
    summary=read_json(payload/REFERENCE_REL/'summary.json')
    if report['summary']!=summary:raise ValueError('Old report/summary differ')
    rows=parse_table((payload/REFERENCE_REL/'example_channel_scores.csv').read_bytes())
    expected={}
    for fold in pilot['folds']:
        for meta in read_json(payload/fold['evaluation_selection'])['examples']:
            for kind in OLD_MODELS:
                for code in meta['parameter_codes']:
                    expected[(fold['fold_id'],kind,meta['example_id'],code)]=(meta,fold['metric_normalizer_iqr_by_channel'][code])
    seen=set()
    for row in rows:
        key=tuple(row[k] for k in ('fold_id','model','example_id','parameter_code'))
        if key in seen or key not in expected:raise ValueError('Old score scope duplicated or crossed')
        seen.add(key);meta,scale=expected[key]
        if any(row[k]!=meta[k] for k in ('station_id','window_family','pattern_id','masked_steps_per_channel')):
            raise ValueError('Old score metadata differs from new fixed evaluation')
        if not row['available'] or row['selected_target_cell_count']!=meta['masked_steps_per_channel'] or row['scored_target_cell_count']!=meta['masked_steps_per_channel'] or row['fit_iqr_raw']!=scale:
            raise ValueError('Old reference support/FIT normalizer differs')
        if not math.isclose(row['nmae'],row['mae_raw']/scale,rel_tol=1e-10,abs_tol=1e-11):
            raise ValueError('Old reference physical normalization differs')
    if seen!=set(expected) or len(rows)!=4320:raise ValueError('Old reference grid incomplete')
    reproduced,strata=old_summary(rows,pilot['folds'])
    if reproduced!=summary or strata!=parse_table((payload/REFERENCE_REL/'stratum_scores.csv').read_bytes()):
        raise ValueError('Old frozen score aggregates do not reconstruct')
    return rows,{'reference_report_sha256':expected_hashes[f'{REFERENCE_REL}/report.json'],
        'reference_example_channel_rows_reused':len(rows),'reference_target_views_reopened':0,
        'old_raw_prediction_csvs_rescored':False,'same_selection_and_fit_normalizers_verified':True,
        'reference_file_sha256':expected_hashes}

def candidate_contrasts(examples,folds):
    """Equal-stratum then equal-core-fold paired NMAE, never pooled cells."""
    core=[f['fold_id'] for f in folds if f['fold_identity']['reporting_group']=='primary_core']
    supplemental=[f['fold_id'] for f in folds if f['fold_identity']['reporting_group']=='supplemental_partial_channel']
    results=[]
    for candidate,reference in (('anchor_v','v'),('anchor_tcn','deterministic_tcn'),
            ('anchor_v','anchor_tcn'),('anchor_v','interpolation'),('anchor_tcn','interpolation')):
        keys=lambda kind:{(r['fold_id'],r['example_id'],r['parameter_code']) for r in examples if r['model']==kind and r['available']}
        support=keys(candidate)&keys(reference)
        paired=[r for r in examples if r['model'] in (candidate,reference) and (r['fold_id'],r['example_id'],r['parameter_code']) in support]
        means={(r['fold_id'],r['model']):r for r in fold_means(make_strata(paired))}
        values=[]
        for fid in (*core,*supplemental):
            a,b=means.get((fid,candidate)),means.get((fid,reference))
            diff=a['nmae']-b['nmae'] if a and b else None
            values.append({'fold_id':fid,'nmae_candidate_minus_reference':diff,
                'common_example_channel_count':sum(key[0]==fid for key in support)})
        core_values=[r['nmae_candidate_minus_reference'] for r in values if r['fold_id'] in core]
        results.append({'candidate':candidate,'reference':reference,'folds':values,
            'primary_core_mean_nmae_difference':average(core_values) if len(core_values)==len(core) and all(v is not None for v in core_values) else None,
            'confidence_interval':None,'interpretation':'descriptive paired exploratory contrast; no CI or model selection'})
    return results
