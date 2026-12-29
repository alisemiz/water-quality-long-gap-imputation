"""Verify learned-rule ZIP and independently replay all hierarchical summaries."""
import argparse,csv,hashlib,io,json,math,zipfile
from pathlib import Path
from collections import defaultdict,Counter
from station_holdout_development_v1 import read_json,sha256,atomic_json
from run_hybrid_inner_development_v1 import PROTOCOL_REL,OUTPUTS,preflight
from hybrid_inner_prediction_artifacts_v1 import contexts
from hybrid_quantile_pool_development_v1 import COMPONENTS,METRICS,candidates

REPORT_REL='data/interim/modeling/reports/hybrid_inner_development_v1'
METHODS=(*COMPONENTS,'point_pool_raw','point_pool_adjusted','generative_pool_raw','generative_pool_adjusted')
def encoded(x):return (json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
def digest(x):return hashlib.sha256(x).hexdigest()
def mean(values):
    values=[v for v in values if v is not None];return math.fsum(values)/len(values) if values else None
def close(a,b):return a is b if a is None or b is None else math.isclose(a,b,rel_tol=2e-9,abs_tol=2e-10)

def summarize(rows):
    keys=('outer_id','station_id','method','window_family','pattern_id','duration','parameter_code');groups=defaultdict(list)
    for row in rows:groups[tuple(row[k] for k in keys)].append(row)
    strata=[]
    for key,items in sorted(groups.items()):
        valid=[r for r in items if r['available']]
        strata.append({**dict(zip(keys,key)),'example_count':len(items),'available_example_count':len(valid),
            'target_cell_count':sum(r['target_cell_count'] for r in items),**{m:mean(r[m] for r in valid) for m in METRICS}})
    macro=[]
    for outer,method in sorted({(r['outer_id'],r['method']) for r in strata}):
        selected=[r for r in strata if (r['outer_id'],r['method'])==(outer,method)];stations=sorted({r['station_id'] for r in selected})
        macro.append({'outer_id':outer,'method':method,'station_ids':stations,
            'supported_station_strata':{s:sum(r['available_example_count']>0 for r in selected if r['station_id']==s) for s in stations},
            **{m:mean(mean(r[m] for r in selected if r['station_id']==s) for s in stations) for m in METRICS}})
    return strata,macro

def validate(root,source):
    root,source=Path(root),Path(source);p,training,pools=preflight(root,root)
    release=read_json(root/'dist/hybrid_inner_development_v1_release.json');protocol_sha=sha256(root/PROTOCOL_REL)
    if sha256(root/release['package'])!=release['package_sha256'] or protocol_sha!=release['protocol_sha256']:raise ValueError('Frozen development release changed')
    with zipfile.ZipFile(root/release['package']) as z:payload_sha=digest(z.read('payload_manifest.json'))
    files=('report.json',*OUTPUTS)
    with zipfile.ZipFile(source) as z:
        if len(z.namelist())!=9 or set(z.namelist())!=set(files) or any(i.file_size>20_000_000 for i in z.infolist()) or z.testzip() is not None:raise ValueError('Unexpected development ZIP members/CRC/size')
        assets={n:z.read(n) for n in files}
    report=json.loads(assets['report.json']);identity=json.loads(assets['identity.json']);parameters=json.loads(assets['pipeline_parameters.json'])
    if assets['protocol.json']!=(root/PROTOCOL_REL).read_bytes():raise ValueError('Archived protocol differs')
    env=identity['environment']
    if not env['python'].startswith('3.13.') or env['numpy']!='2.1.3' or env['device']!='cpu':raise ValueError('Unexpected CPU fit environment')
    expected_identity={'contract_id':'hybrid_inner_development_run_v1','protocol_sha256':protocol_sha,'payload_manifest_sha256':payload_sha,
        'generation_report_sha256':p['generation']['report_sha256'],'environment':env}
    if identity!=expected_identity or assets['identity.json']!=encoded(identity):raise ValueError('Development identity does not reconstruct')
    gates={'status':'completed_hybrid_inner_development_v1','identity_sha256':digest(assets['identity.json']),'protocol_sha256':protocol_sha,
        'generation_report_sha256':p['generation']['report_sha256'],'artifact_group_count':85,'retained_draw_files_verified':5024,
        'selected_inner_target_views':628,'case_channel_count':4280,'method_case_score_count':38520,'method_stratum_score_count':19260,
        'pipeline_count':2,'fitted_group_count_per_pipeline':75,'hybrid_weights_fitted':True,'empirical_interval_adjustment_fitted':True,
        'inner_scores_are_fit_diagnostics':True,'outer_hybrid_quality_evaluated':False,'final_model_selected':False,
        'optimizer_steps':0,'new_reverse_draws':0,'outer630_targets_accessed':False,'validation_used':False,'final_test_used':False}
    if any(report.get(k)!=v for k,v in gates.items()):raise ValueError('Completed fit report gate differs')
    if [a['path'] for a in report['output_artifacts']]!=list(OUTPUTS) or any(digest(assets[a['path']])!=a['sha256'] for a in report['output_artifacts']):raise ValueError('Development output hash/allowlist differs')
    runtime={'status':'passed_hybrid_inner_development_synthetic_math_v1','candidate_grid_and_known_optima_checked':True,
        'coherent_pool_median_checked':True,'weighted_quantile_and_missing_support_checked':True,'nested_adjusted_intervals_checked':True,
        'scalar_wis_oracle_checked':True,'real_targets_accessed':False,'optimizer_steps':0}
    if report['runtime_contracts']!=runtime:raise ValueError('Mandatory fit runtime checks differ')
    run='/content/drive/MyDrive/CEVRE_PRO_COLAB_RUNS/hybrid_inner_development_v1_'+protocol_sha[:12]
    if report['report']!=run+'/report.json' or report['results_archive']!=run+'/results.zip':raise ValueError('Development run path differs')
    views=contexts(next(iter(pools.values())).base,pools,training,root);opened=[]
    for v in views:
        for m in v.metas:
            if m['source_dataset_index'] not in opened:opened.append(m['source_dataset_index'])
    target_log={'unique_selected_inner_target_views':628,'allowed_source_indices':sorted(opened),'opened_source_indices':opened,
        'outer630_target_id_intersection':0,'targets_opened_only_after_all_artifacts':True,'validation_used':False,'final_test_used':False}
    if json.loads(assets['target_access_log.json'])!=target_log:raise ValueError('Selected inner target scope/order differs')
    generation=read_json(root/p['generation']['report']);audit=json.loads(assets['artifact_audit_completion.json']);receipts=[]
    for i,a in enumerate(generation['artifacts']):
        body={'status':'passed_target_free_inner_group_audit_v1','protocol_sha256':protocol_sha,
            'generation_report_sha256':p['generation']['report_sha256'],'manifest_sha256':a['sha256'],'case_count':a['example_count'],
            'draw_quantile_case_checks':a['example_count'] if a['model'].endswith('_v') else 0,'target_views_opened':0}
        receipts.append({'path':f'audit_groups/{i:03d}.json','sha256':digest(encoded(body))})
    expected_audit={'status':'passed_all_inner_artifacts_before_targets_v1','protocol_sha256':protocol_sha,
        'generation_report_sha256':p['generation']['report_sha256'],'group_count':85,'draw_file_count':5024,
        'checkpoint_byte_hash_count':40,'group_receipts':receipts,'target_views_opened':0,'validation_used':False,'final_test_used':False}
    if audit!=expected_audit:raise ValueError('85 target-free audit receipt bindings do not reconstruct')
    pilot=read_json(root/'configs/modeling/interpolation_anchor_pilot_protocol_v1.json');iqrs={f['fold_id']:f['metric_normalizer_iqr_by_channel'] for f in pilot['folds']}
    reader=csv.DictReader(io.StringIO(assets['inner_case_scores.csv'].decode()));rows=[];lookup={}
    for view in views:
        a=view.assignment
        for meta in view.metas:
            for code in ('00010','00095','00300','00400','63680'):
                if code not in meta['parameter_codes']:continue
                common={'outer_id':a['outer_id'],'inner_id':a['inner_id'],'station_id':a['inner_heldout_station_id'],
                    'example_id':meta['example_id'],'parameter_code':code,'window_family':meta['window_family'],
                    'pattern_id':meta['pattern_id'],'duration':meta['masked_steps_per_channel'],'target_cell_count':meta['masked_steps_per_channel']}
                for method in METHODS:
                    r=next(reader,None)
                    if r is None or None in r:raise ValueError('Missing/malformed case score')
                    for key in ('duration','target_cell_count'):r[key]=int(r[key])
                    if any(r[k]!=v for k,v in common.items()) or r['method']!=method:raise ValueError('Case score metadata/order differs')
                    for key in ('available','interpolation_common_support'):
                        if r[key] not in ('True','False'):raise ValueError('Invalid score support flag')
                        r[key]=r[key]=='True'
                    if r['available']!=(method!='interpolation' or r['interpolation_common_support']):raise ValueError('Score availability differs')
                    for metric in METRICS:r[metric]=float(r[metric]) if r[metric]!='' else None
                    probability=method.endswith('_v') or method not in COMPONENTS
                    for metric in METRICS:
                        required=r['available'] and (metric in ('nmae','mae_raw','bias_iqr','bias_raw') or probability)
                        if required!=(r[metric] is not None) or (required and not math.isfinite(r[metric])):raise ValueError('Case metric finite/probability contract differs')
                    if r['available']:
                        iqr=iqrs[a['outer_id']][code]
                        if r['nmae']<0 or not close(r['mae_raw']/iqr,r['nmae']) or not close(r['bias_raw']/iqr,r['bias_iqr']) or abs(r['bias_iqr'])>r['nmae']+1e-9:raise ValueError('Raw/IQR metric relation differs')
                        if probability and (r['wis']<0 or not 0<=r['coverage50']<=r['coverage90']<=1 or not 0<=r['width50_iqr']<=r['width90_iqr']):raise ValueError('Invalid interval metric ordering')
                    rows.append(r);lookup[a['outer_id'],meta['example_id'],code,method]=r
    if next(reader,None) is not None or len(rows)!=38520:raise ValueError('Case score scope differs')
    expected_strata,macro=summarize(rows);stored=list(csv.DictReader(io.StringIO(assets['inner_stratum_scores.csv'].decode())))
    if len(stored)!=19260:raise ValueError('Stratum grid differs')
    maximum=0.
    def compare(a,b):
        nonlocal maximum
        if isinstance(b,dict):
            if set(a)!=set(b):raise ValueError('Summary schema differs')
            for k in b:compare(a[k],b[k])
        elif isinstance(b,list):
            if len(a)!=len(b):raise ValueError('Summary grid differs')
            for x,y in zip(a,b):compare(x,y)
        elif isinstance(b,float):
            if not close(a,b):raise ValueError('Independent hierarchical metric differs')
            maximum=max(maximum,abs(a-b))
        elif a!=b:raise ValueError('Summary metadata differs')
    for a,b in zip(stored,expected_strata):
        for key in ('duration','example_count','available_example_count','target_cell_count'):a[key]=int(a[key])
        for key in METRICS:a[key]=float(a[key]) if a[key]!='' else None
        compare(a,b)
    summary=json.loads(assets['inner_summary.json']);compare(summary['inner_development_station_macro'],macro)
    _,common_macro=summarize([r for r in rows if r['interpolation_common_support']]);compare(summary['common_interpolation_support_station_macro'],common_macro)
    if summary['outer_hybrid_quality_evaluated'] or summary['confidence_intervals_computed']:raise ValueError('Inner fit mislabeled as external validation')
    if parameters['contract_id']!='hybrid_quantile_pool_inner_fit_v1' or parameters['component_order']!=list(COMPONENTS) or parameters['outer_targets_used'] or parameters['validation_used'] or parameters['final_test_used'] or parameters['protocol_sha256']!=protocol_sha or parameters['generation_report_sha256']!=p['generation']['report_sha256']:raise ValueError('Fitted parameter provenance differs')
    grid={c['id']:dict(zip(COMPONENTS,c['weights'])) for c in candidates()};groups=defaultdict(list)
    for r in rows:
        if r['method'] in ('point_pool_raw','generative_pool_raw'):groups[r['method'][:-4],r['outer_id'],r['parameter_code'],r['window_family']].append(r)
    fitted={};selection_counts={}
    for pipeline,minimum,count in (('point_pool',0.,35),('generative_pool',.25,23)):
        specs=parameters['pipelines'][pipeline]
        if len(specs)!=75:raise ValueError('Need75 fitted groups per pipeline')
        selection_counts[pipeline]=dict(Counter(s['candidate_id'] for s in specs))
        for spec in specs:
            key=(pipeline,spec['outer_id'],spec['parameter_code'],spec['window_family'])
            if key in fitted or spec['weights']!=grid.get(spec['candidate_id']) or spec['candidate_count']!=count or spec['minimum_diffusion_weight']!=minimum or sum(spec['weights'][c] for c in ('anchor_v','absolute_v'))<minimum:raise ValueError('Fitted candidate grid/constraint differs')
            group=groups[key];stations=sorted({r['station_id'] for r in group});sub=defaultdict(list)
            for r in group:sub[r['station_id'],r['pattern_id'],r['duration']].append(r['nmae'])
            cost=mean(mean(mean(v) for k,v in sub.items() if k[0]==s) for s in stations)
            if spec['fit_station_ids']!=stations or len(stations)!=4 or spec['selected_case_channel_count']!=len(group) or not close(cost,spec['inner_fit_nmae']) or not spec['inner_scores_are_selection_and_calibration_fit_scores'] or spec['coverage_guarantee_claimed']:raise ValueError('Fitted scope/objective differs')
            if any(not math.isfinite(spec[d]) for d in ('delta50_iqr','delta90_iqr')):raise ValueError('Nonfinite interval adjustment')
            for r in group:
                adjusted=lookup[r['outer_id'],r['example_id'],r['parameter_code'],pipeline+'_adjusted']
                if any(not close(r[m],adjusted[m]) for m in ('nmae','mae_raw','bias_iqr','bias_raw')):raise ValueError('Interval adjustment changed the point')
                for width,delta in (('width50_iqr','delta50_iqr'),('width90_iqr','delta90_iqr')):
                    if adjusted[width]-r[width]<2*spec[delta]-1e-8:raise ValueError('Interval width adjustment inconsistent')
                if spec['delta50_iqr']>=0 and not close(adjusted['width50_iqr']-r['width50_iqr'],2*spec['delta50_iqr']):raise ValueError('Positive50 adjustment does not reconstruct')
            fitted[key]=spec
    if len(fitted)!=150 or any(fitted['point_pool',*key[1:]]['inner_fit_nmae']>spec['inner_fit_nmae']+1e-9 for key,spec in fitted.items() if key[0]=='generative_pool'):raise ValueError('35/23 subset objective ordering differs')
    validation={'status':'passed_hybrid_inner_development_archive_v1','source_zip_sha256':sha256(source),'report_sha256':digest(assets['report.json']),
        'pipeline_parameters_sha256':digest(assets['pipeline_parameters.json']),'output_artifact_hashes_verified':8,'audit_receipt_bindings_reconstructed':85,
        'target_scope_verified':628,'case_score_rows_checked':38520,'independent_stratum_rows_recomputed':19260,'fitted_groups_checked':150,
        'maximum_hierarchical_metric_difference':maximum,'selected_candidate_counts':selection_counts,
        'raw_drive_bytes_verified_locally':False,'global_grid_optimality_and_empirical_delta_quantiles_replayed_locally':False,
        'new_target_views_opened':0,'new_optimizer_steps':0,'outer_hybrid_quality_evaluated':False,'validation_used':False,'final_test_used':False}
    return assets,validation

def archive(root,source):
    assets,v=validate(root,source);folder=Path(root)/REPORT_REL;folder.mkdir(parents=True,exist_ok=True)
    for name,raw in assets.items():
        path=folder/name
        if path.exists() and path.read_bytes()!=raw:raise ValueError('Existing inner development archive differs')
        path.write_bytes(raw)
    (folder/'results.zip').write_bytes(Path(source).read_bytes());atomic_json(folder/'archive_validation.json',v);return v
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);a=p.parse_args();print(json.dumps(archive(a.root,a.archive),indent=2))
