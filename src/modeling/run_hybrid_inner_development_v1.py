"""CPU artifact audit -> selected inner targets -> fixed hybrid development fit."""
import csv,json,platform,zipfile
from pathlib import Path
from station_holdout_development_v1 import read_json,sha256,atomic_json
from generate_hybrid_inner_predictions_v1 import static_preflight as generation_preflight
from hybrid_inner_development_io_v1 import audit_generation,records_after_audit
from hybrid_quantile_pool_development_v1 import candidates,fit_and_score,aggregate

PROTOCOL_REL='configs/modeling/hybrid_inner_development_protocol_v1.json'
OUTPUTS=('identity.json','protocol.json','artifact_audit_completion.json','pipeline_parameters.json',
    'inner_case_scores.csv','inner_stratum_scores.csv','inner_summary.json','target_access_log.json')

def preflight(root,payload):
    root,payload=Path(root),Path(payload);p=read_json(payload/PROTOCOL_REL)
    if p['protocol_id']!='hybrid_inner_development_v1' or p['status']!='frozen_before_inner_targets' or p['candidate_grid']!=candidates() or p['optimizer_steps'] or p['outer_targets_permitted'] or p['validation_used'] or p['final_test_access_permitted']:raise ValueError('Hybrid development scope/grid differs')
    for name,expected in p['payload_dependency_sha256'].items():
        if sha256(payload/name)!=expected:raise ValueError('Hybrid development payload changed: '+name)
    gp,training,train,pools=generation_preflight(root,payload)
    if sha256(payload/p['generation']['report'])!=p['generation']['report_sha256']:raise ValueError('Completed inner generation evidence changed')
    return p,training,pools

def runtime_checks(np):
    from hybrid_quantile_pool_development_v1 import fit_group,pool_quantiles,adjust_intervals,weighted_quantile,score,effective_weights,case_weights
    if len(candidates())!=35 or sum(sum(c['weights'][3:])>=.25 for c in candidates())!=23:raise AssertionError('Frozen grid counts differ')
    records=[]
    for station in ('A','B','C','D'):
        y=np.asarray([0.,1.]);q=np.empty((2,5,5),dtype=np.float64)
        for i,bias in enumerate((1.,0.,2.,.5,3.)):
            q[:,i,:]=y[:,None]+bias+(np.asarray([-2.,-1.,0.,1.,2.])[None,:] if i>=3 else 0)
        records.append({'station_id':station,'pattern_id':'p','duration':1,'iqr':1.,'q':q,'target':y,'interpolation_available':True})
    point=fit_group(np,records,0.);generative=fit_group(np,records,.25)
    if point['candidate_id']!='anchor_tcn' or point['inner_fit_nmae']!=0 or generative['weights']['anchor_v']!=.25 or generative['weights']['anchor_tcn']!=.75:raise AssertionError('Known synthetic point/generative optimum differs')
    if not np.allclose(pool_quantiles(np,records[0],[0,.5,.5,0,0])[:,2],records[0]['target']+1):raise AssertionError('Quantile pool point incoherent')
    adjusted=adjust_intervals(np,records[0]['q'][:,3,:],1.,1.,-100.)
    if np.any(np.diff(adjusted,axis=1)<0) or not np.array_equal(adjusted[:,2],records[0]['q'][:,3,2]):raise AssertionError('Adjusted interval nesting/point differs')
    if weighted_quantile(np,[0.,100.],[.9,.1],.5)!=0 or effective_weights([1,0,0,0,0],False)!=[0.,1.,0.,0.,0.]:raise AssertionError('Empirical weights/unavailable fallback differs')
    s=score(np,np.asarray([14.]),np.asarray([[10.,11.,12.,13.,14.]]),2.,probabilistic=True)
    if abs(s['wis']-.54)>1e-12 or s['nmae']!=1 or s['coverage90']!=1 or s['coverage50']!=0:raise AssertionError('Independent scalar WIS oracle differs')
    if abs(sum(case_weights(records))-1)>1e-12:raise AssertionError('Station/stratum weights do not sum to one')
    return {'status':'passed_hybrid_inner_development_synthetic_math_v1','candidate_grid_and_known_optima_checked':True,
        'coherent_pool_median_checked':True,'weighted_quantile_and_missing_support_checked':True,
        'nested_adjusted_intervals_checked':True,'scalar_wis_oracle_checked':True,'real_targets_accessed':False,'optimizer_steps':0}

def write_csv(path,rows):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w',encoding='utf-8',newline='') as handle:
        w=csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    temporary.replace(path)

def package_results(output,report):
    output=Path(output)
    if [a['path'] for a in report['output_artifacts']]!=list(OUTPUTS):raise ValueError('Hybrid result allowlist differs')
    temporary=output/'results.zip.tmp'
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name in ('report.json',*OUTPUTS):z.write(output/name,arcname=name)
    temporary.replace(output/'results.zip')

def run(root,payload,output_dir,*,preflight_only=False):
    root,payload,runs=Path(root).resolve(),Path(payload).resolve(),Path(output_dir).resolve();p,training,metadata_pools=preflight(root,payload)
    if preflight_only:return {'status':'passed_hybrid_inner_development_preflight_v1','candidate_count':35,'generative_candidate_count':23,'selected_inner_masks':628,'optimizer_steps':0,'targets_opened':False}
    import numpy as np
    if np.__version__!='2.1.3' or not platform.python_version().startswith('3.13.'):raise RuntimeError('Use existing Colab2026.10 / Python3.13.x / NumPy2.1.3. No Torch/CUDA changes required.')
    print('Checking synthetic pool selection, weighted interval adjustment and WIS...',flush=True);runtime=runtime_checks(np)
    protocol_sha=sha256(payload/PROTOCOL_REL);p={**p,'protocol_sha256':protocol_sha}
    output=runs/('hybrid_inner_development_v1_'+protocol_sha[:12])
    if root==output or root in output.parents or payload==output or payload in output.parents:raise ValueError('Development output must be separate')
    identity={'contract_id':'hybrid_inner_development_run_v1','protocol_sha256':protocol_sha,
        'payload_manifest_sha256':sha256(payload/'payload_manifest.json'),'generation_report_sha256':p['generation']['report_sha256'],
        'environment':{'python':platform.python_version(),'numpy':np.__version__,'device':'cpu'}}
    if (output/'identity.json').exists() and read_json(output/'identity.json')!=identity:raise ValueError('Hybrid development run identity differs')
    atomic_json(output/'identity.json',identity);(output/'protocol.json').write_bytes((payload/PROTOCOL_REL).read_bytes())
    print('Verifying all85 groups, every case CSV/marker and5024 retained draw files before targets...',flush=True)
    data,views,proof=audit_generation(np,payload,runs,output,p,training,metadata_pools)
    if (output/'report.json').exists():
        old=read_json(output/'report.json')
        if old['identity_sha256']!=sha256(output/'identity.json') or any(sha256(output/a['path'])!=a['sha256'] for a in old['output_artifacts']):raise ValueError('Completed development outputs changed')
        package_results(output,old);return old
    from multistation_dataset import MultistationMaskedDataset
    print('All target-free files passed. Opening only628 selected TRAIN targets; outer630/Florida/California remain sealed.',flush=True)
    base=MultistationMaskedDataset(root,'train')
    records,access=records_after_audit(np,base,data,views,training,payload,proof,p['generation']['report_sha256'])
    print('Fitting fixed35/23-candidate marginal pools and empirical inner-development interval adjustments...',flush=True)
    parameters,scores=fit_and_score(np,records)
    parameters.update({'protocol_sha256':protocol_sha,'generation_report_sha256':p['generation']['report_sha256'],
        'metric_normalizer':'Frozen outer-FIT4 raw IQR; base predictions inverse-transformed using their own FIT3 scaler first.'})
    atomic_json(output/'pipeline_parameters.json',parameters);strata,summary=aggregate(scores)
    if len(scores)!=38520 or len(strata)!=19260 or any(len(rows)!=75 for rows in parameters['pipelines'].values()):raise ValueError('Hybrid fit/score support count differs')
    write_csv(output/'inner_case_scores.csv',scores);write_csv(output/'inner_stratum_scores.csv',strata)
    atomic_json(output/'inner_summary.json',summary);atomic_json(output/'target_access_log.json',access)
    result={'status':'completed_hybrid_inner_development_v1','identity_sha256':sha256(output/'identity.json'),'protocol_sha256':protocol_sha,
        'generation_report_sha256':p['generation']['report_sha256'],'runtime_contracts':runtime,'artifact_group_count':85,'retained_draw_files_verified':5024,
        'selected_inner_target_views':628,'case_channel_count':4280,'method_case_score_count':38520,'method_stratum_score_count':19260,
        'pipeline_count':2,'fitted_group_count_per_pipeline':75,'hybrid_weights_fitted':True,'empirical_interval_adjustment_fitted':True,
        'inner_scores_are_fit_diagnostics':True,'outer_hybrid_quality_evaluated':False,'final_model_selected':False,
        'optimizer_steps':0,'new_reverse_draws':0,'outer630_targets_accessed':False,'validation_used':False,'final_test_used':False,
        'output_artifacts':[{'path':name,'sha256':sha256(output/name)} for name in OUTPUTS],
        'report':str(output/'report.json'),'results_archive':str(output/'results.zip')}
    atomic_json(output/'report.json',result);package_results(output,result);return result
