"""Archive outer results and independently replay all score/lineage summaries."""
import argparse,csv,hashlib,io,json,math,zipfile
from pathlib import Path
from collections import defaultdict
from station_holdout_development_v1 import read_json,sha256,atomic_json
from evaluate_hybrid_outer_v1 import OUTPUTS,preflight
from hybrid_outer_application_v1 import PROTOCOL_REL,FREEZE_REL,INNER_REL,METHODS
from hybrid_quantile_pool_development_v1 import COMPONENTS,METRICS,effective_weights
from audit_hybrid_inner_development_archive_v1 import encoded,digest,mean,close,summarize

REPORT_REL='data/interim/modeling/reports/hybrid_outer_evaluation_v1'
ALL_METHODS=(*COMPONENTS,*METHODS)

def independent_summary(rows,core):
    strata,folds=summarize(rows);_,common=summarize([r for r in rows if r['interpolation_common_support']])
    normalized=[m for m in METRICS if m not in ('mae_raw','bias_raw')];names=sorted({r['method'] for r in rows})
    def macro(items,metrics):return {m:mean(r[m] for r in items) for m in metrics}
    core_macro=[{'method':method,**macro([r for r in folds if r['method']==method and r['outer_id'] in core],normalized)} for method in names]
    family=[]
    for fam in ('short','medium','long'):
        for code in ('00010','00095','00300','00400','63680'):
            for method in names:
                selected=[r for r in strata if (r['window_family'],r['parameter_code'],r['method'])==(fam,code,method) and r['outer_id'] in core]
                station_means=[macro([r for r in selected if r['outer_id']==f],METRICS) for f in sorted(core)]
                family.append({'window_family':fam,'parameter_code':code,'method':method,**macro(station_means,METRICS)})
    common_core=[{'method':m,**macro([r for r in common if r['outer_id'] in core and r['method']==m],normalized)} for m in names]
    baseline=next(r for r in common_core if r['method']=='interpolation')['nmae']
    summary={'core_equal_four_station_macro':core_macro,'fold_metrics':[{k:v for k,v in r.items() if k not in ('mae_raw','bias_raw')} for r in folds],
        'bad_river_supplemental':[r for r in folds if r['outer_id'] not in core],'core_by_family_channel':family,
        'common_interpolation_support_core_macro':common_core,
        'descriptive_paired_point_contrasts':[{'method':m,'reference':'interpolation',
            'paired_core_macro_nmae_difference':next(r for r in common_core if r['method']==m)['nmae']-baseline,'confidence_interval_computed':False} for m in METHODS],
        'reference_scores_reused':True,'weight_or_interval_refitting_performed':False,'confidence_intervals_computed':False,
        'outer630_is_reused_exploratory_development':True,'new_station_population_claim':False,'final_model_selected':False}
    return strata,summary

def validate(root,source):
    root,source=Path(root),Path(source);p,contexts=preflight(root,root);release=read_json(root/'dist/hybrid_outer_evaluation_v1_release.json')
    if sha256(root/release['package'])!=release['package_sha256'] or sha256(root/PROTOCOL_REL)!=release['protocol_sha256']:raise ValueError('Frozen outer release changed')
    with zipfile.ZipFile(root/release['package']) as z:
        raw=z.read('payload_manifest.json');manifest=json.loads(raw)
        if any(sha256(root/n)!=h or digest(z.read(n))!=h for n,h in manifest['file_sha256'].items()):raise ValueError('Frozen outer payload changed')
    files=('report.json',*OUTPUTS)
    with zipfile.ZipFile(source) as z:
        if len(z.namelist())!=11 or set(z.namelist())!=set(files) or any(i.file_size>10_000_000 for i in z.infolist()) or z.testzip() is not None:raise ValueError('Unexpected outer ZIP members/CRC/size')
        assets={n:z.read(n) for n in files}
    report=json.loads(assets['report.json']);identity=json.loads(assets['identity.json']);env=identity['environment'];protocol_sha=sha256(root/PROTOCOL_REL)
    expected_identity={'contract_id':'hybrid_outer_evaluation_run_v1','protocol_sha256':protocol_sha,'payload_manifest_sha256':digest(raw),
        'rules_freeze_sha256':p['rules_freeze_sha256'],'pipeline_parameters_sha256':p['pipeline_parameters_sha256'],'environment':env}
    if identity!=expected_identity or assets['identity.json']!=encoded(identity) or not env['python'].startswith('3.13.') or env['numpy']!='2.1.3' or env['device']!='cpu':raise ValueError('Outer identity/environment differs')
    if assets['protocol.json']!=(root/PROTOCOL_REL).read_bytes() or assets['rules_freeze.json']!=(root/FREEZE_REL).read_bytes() or assets['pipeline_parameters.json']!=(root/INNER_REL/'pipeline_parameters.json').read_bytes():raise ValueError('Outer protocol/frozen rules changed')
    gates={'status':'completed_hybrid_outer_evaluation_v1','identity_sha256':digest(assets['identity.json']),'protocol_sha256':protocol_sha,
        'pipeline_parameters_sha256':p['pipeline_parameters_sha256'],'rules_freeze_sha256':p['rules_freeze_sha256'],
        'source_prediction_groups_verified':25,'source_checkpoint_bytes_verified':20,'new_hybrid_forecast_groups':20,'selected_outer_target_views':630,
        'reused_reference_case_scores':5400,'new_hybrid_case_scores':4320,'combined_case_scores':9720,'combined_stratum_scores':4860,
        'hybrid_weights_refitted':False,'interval_adjustments_refitted':False,'optimizer_steps':0,'new_reverse_draws':0,
        'core_station_count':4,'bad_river_reported_separately':True,'outer630_is_reused_exploratory_development':True,
        'confidence_intervals_computed':False,'final_model_selected':False,'validation_used':False,'final_test_used':False}
    if any(report.get(k)!=v for k,v in gates.items()):raise ValueError('Outer report gate differs')
    if [a['path'] for a in report['output_artifacts']]!=list(OUTPUTS) or any(digest(assets[a['path']])!=a['sha256'] for a in report['output_artifacts']):raise ValueError('Outer artifact hash/allowlist differs')
    runtime=read_json(root/INNER_REL/'report.json')['runtime_contracts']
    if report['runtime_contracts']!=runtime:raise ValueError('Outer numerical runtime differs')
    runs='/content/drive/MyDrive/CEVRE_PRO_COLAB_RUNS/';run=runs+'hybrid_outer_evaluation_v1_'+protocol_sha[:12]
    if report['report']!=run+'/report.json' or report['results_archive']!=run+'/results.zip':raise ValueError('Outer run path differs')
    inputs=[];checkpoints=[]
    for src in p['source_sets']:
        score_config=read_json(root/src['scoring_protocol']);generation=read_json(root/src['generation_protocol'])
        old_report=read_json(root/score_config['prediction_report']);train=read_json(root/generation['training_report'])
        for c in contexts:
            fold=c['spec'].fold_id
            for component,old_kind in src['components'].items():
                a=next(r for r in old_report['artifacts'] if (r['fold_id'],r['model'])==(fold,old_kind));folder=runs+score_config['prediction_run_name']+'/'+fold+'/'+old_kind
                inputs.append({'fold_id':fold,'component':component,'manifest_path':folder+'/prediction_manifest.json','manifest_sha256':a['prediction_manifest_sha256'],
                    'csv_path':folder+'/predictions.csv','csv_sha256':a['prediction_csv_sha256']})
                if component!='interpolation':
                    cp=next(r for r in train['records'] if (r['fold_id'],r['model'])==(fold,old_kind))
                    checkpoints.append({'path':runs+generation['training_run_name']+'/'+fold+'/'+old_kind+'/checkpoint_0002000.pt','sha256':cp['checkpoint_sha256']})
    gate={'prediction_inputs':inputs,'checkpoints':checkpoints,'outer_targets_opened':0}
    if json.loads(assets['source_gate.json'])!=gate:raise ValueError('25 original input /20 checkpoint bindings differ')
    completion=json.loads(assets['prediction_completion.json']);new=[]
    for c in contexts:
        for method in METHODS:
            index=len(new);a=completion['artifacts'][index];fold=c['spec'].fold_id;count=sum(m['masked_steps_per_channel']*len(m['parameter_codes']) for m in c['metas'])
            mf={'contract_id':'target_free_outer_hybrid_forecasts_v1','binding':{'protocol_sha256':protocol_sha,'rules_freeze_sha256':p['rules_freeze_sha256'],
                'pipeline_parameters_sha256':p['pipeline_parameters_sha256'],'fold_identity':c['spec'].identity(),'method':method,'source_gate_sha256':digest(assets['source_gate.json'])},
                'prediction_csv_sha256':a['prediction_csv_sha256'],'csv_checks':{'row_count':count,'available_row_count':count,'available_example_channel_count':None,'unavailable_example_channel_count':None},'outer_targets_accessed':False}
            wanted={'fold_id':fold,'method':method,'manifest':f'forecasts/{fold}/{method}/prediction_manifest.json','manifest_sha256':digest(encoded(mf)),
                'prediction_csv_sha256':a['prediction_csv_sha256'],'row_count':count}
            if a!=wanted:raise ValueError('20 frozen forecast manifests do not reconstruct')
            new.append(wanted)
    expected_completion={'contract_id':'all_target_free_outer_hybrid_forecasts_v1','protocol_sha256':protocol_sha,'rules_freeze_sha256':p['rules_freeze_sha256'],
        'pipeline_parameters_sha256':p['pipeline_parameters_sha256'],'source_prediction_count':25,'source_checkpoint_count':20,
        'new_forecast_group_count':20,'artifacts':new,'selected_outer_mask_count':630,'outer_targets_accessed':False}
    if completion!=expected_completion:raise ValueError('Outer all-forecasts gate differs')
    opened=[m['source_dataset_index'] for c in contexts for m in c['metas']]
    access={'unique_outer_target_views':630,'allowed_source_indices':sorted(opened),'opened_source_indices':opened,
        'all_forecasts_completed_before_targets':True,'inner_targets_reopened':False,'validation_used':False,'final_test_used':False}
    if len(set(opened))!=630 or json.loads(assets['target_access_log.json'])!=access:raise ValueError('630 outer target order/scope differs')
    expected={(c['spec'].fold_id,m['example_id'],code):(c,m) for c in contexts for m in c['metas'] for code in m['parameter_codes']}
    rows=list(csv.DictReader(io.StringIO(assets['example_channel_scores.csv'].decode())));lookup={}
    if len(rows)!=9720:raise ValueError('Need9720 example-channel scores')
    probabilistic={'absolute_v','anchor_v',*METHODS}
    for r in rows:
        key=r['outer_id'],r['example_id'],r['parameter_code'];method=r['method']
        if key not in expected or method not in ALL_METHODS or (*key,method) in lookup:raise ValueError('Duplicate/unexpected outer case score')
        c,m=expected[key]
        for name in ('duration','target_cell_count'):r[name]=int(r[name])
        if r['station_id']!=m['station_id'] or r['window_family']!=m['window_family'] or r['pattern_id']!=m['pattern_id'] or r['duration']!=m['masked_steps_per_channel'] or r['target_cell_count']!=m['masked_steps_per_channel']:raise ValueError('Outer case metadata differs')
        for name in ('available','interpolation_common_support'):
            if r[name] not in ('True','False'):raise ValueError('Invalid support flag')
            r[name]=r[name]=='True'
        if r['available']!=(method!='interpolation' or r['interpolation_common_support']):raise ValueError('Outer availability differs')
        for metric in METRICS:
            r[metric]=float(r[metric]) if r[metric]!='' else None
            need=r['available'] and (metric in ('nmae','mae_raw','bias_iqr','bias_raw') or method in probabilistic)
            if need!=(r[metric] is not None) or (need and not math.isfinite(r[metric])):raise ValueError('Invalid outer metric schema/finite values')
        if r['available']:
            iqr=c['entry']['metric_normalizer_iqr_by_channel'][r['parameter_code']]
            if r['nmae']<0 or not close(r['nmae'],r['mae_raw']/iqr) or not close(r['bias_iqr'],r['bias_raw']/iqr) or abs(r['bias_iqr'])>r['nmae']+1e-9:raise ValueError('Outer raw/IQR metric relation differs')
            if method in probabilistic and (r['wis']<0 or not 0<=r['coverage50']<=r['coverage90']<=1 or not 0<=r['width50_iqr']<=r['width90_iqr']):raise ValueError('Invalid outer interval metrics')
        lookup[*key,method]=r
    old_map={'v':'absolute_v','deterministic_tcn':'absolute_tcn','anchor_v':'anchor_v','anchor_tcn':'anchor_tcn','interpolation':'interpolation'};reused=0
    with (root/p['reference_scores']).open(encoding='utf-8',newline='') as h:
        for old in csv.DictReader(h):
            if old['model'] not in old_map:continue
            r=lookup[old['fold_id'],old['example_id'],old['parameter_code'],old_map[old['model']]];rename={'bias_iqr':'signed_bias_iqr','bias_raw':'signed_bias_raw'}
            if r['available']!=(old['available']=='True'):raise ValueError('Frozen reference support changed')
            for metric in METRICS:
                value=old[rename.get(metric,metric)];value=float(value) if value!='' else None
                if r[metric]!=value:raise ValueError('5400 reused reference metrics changed')
            reused+=1
    if reused!=5400:raise ValueError('Frozen reference count differs')
    params=json.loads(assets['pipeline_parameters.json']);linear_checks=0
    for key,(c,m) in expected.items():
        refs=[lookup[*key,component] for component in COMPONENTS];support=refs[0]['interpolation_common_support']
        if any(lookup[*key,method]['interpolation_common_support']!=support for method in ALL_METHODS):raise ValueError('Common-support flags differ across methods')
        for pipeline in ('point_pool','generative_pool'):
            spec=next(s for s in params['pipelines'][pipeline] if (s['outer_id'],s['parameter_code'],s['window_family'])==(key[0],key[2],m['window_family']))
            w=effective_weights([spec['weights'][name] for name in COMPONENTS],support);raw_row=lookup[*key,pipeline+'_raw'];adj=lookup[*key,pipeline+'_adjusted']
            for metric in ('bias_iqr','bias_raw','width50_iqr','width90_iqr'):
                predicted=math.fsum(weight*(r[metric] if r[metric] is not None else 0.) for r,weight in zip(refs,w) if weight)
                if not close(predicted,raw_row[metric]):raise ValueError('Raw hybrid linear bias/width does not reconstruct from component references')
                linear_checks+=1
            if raw_row['nmae']>math.fsum(weight*r['nmae'] for r,weight in zip(refs,w) if weight)+1e-9:raise ValueError('Convex point-error bound violated')
            if any(not close(raw_row[k],adj[k]) for k in ('nmae','mae_raw','bias_iqr','bias_raw')):raise ValueError('Outer adjustment changed q50 metrics')
            for width,delta in (('width50_iqr','delta50_iqr'),('width90_iqr','delta90_iqr')):
                if adj[width]-raw_row[width]<2*spec[delta]-1e-8:raise ValueError('Outer interval width/delta relation violated')
            if spec['delta50_iqr']>=0 and not close(adj['width50_iqr']-raw_row['width50_iqr'],2*spec['delta50_iqr']):raise ValueError('Positive50 interval adjustment differs')
    strata,summary=independent_summary(rows,set(p['core_outer_fold_ids']));stored=list(csv.DictReader(io.StringIO(assets['stratum_scores.csv'].decode())))
    if len(stored)!=4860:raise ValueError('Outer stratum grid differs')
    maximum=0.
    def compare(a,b):
        nonlocal maximum
        if isinstance(b,dict):
            if set(a)!=set(b):raise ValueError('Outer summary schema differs')
            for k in b:compare(a[k],b[k])
        elif isinstance(b,list):
            if len(a)!=len(b):raise ValueError('Outer summary size differs')
            for x,y in zip(a,b):compare(x,y)
        elif isinstance(b,float):
            if not close(a,b):raise ValueError('Independent outer hierarchical metric differs')
            maximum=max(maximum,abs(a-b))
        elif a!=b:raise ValueError('Outer summary metadata differs')
    for a,b in zip(stored,strata):
        for k in ('duration','example_count','available_example_count','target_cell_count'):a[k]=int(a[k])
        for k in METRICS:a[k]=float(a[k]) if a[k]!='' else None
        compare(a,b)
    compare(json.loads(assets['summary.json']),summary)
    validation={'status':'passed_hybrid_outer_archive_v1','source_zip_sha256':sha256(source),'report_sha256':digest(assets['report.json']),
        'pipeline_parameters_sha256':p['pipeline_parameters_sha256'],'output_hashes_verified':10,'source_bindings_reconstructed':25,
        'checkpoint_bindings_reconstructed':20,'new_forecast_manifests_reconstructed':20,'target_scope_verified':630,
        'case_score_rows_checked':9720,'frozen_reference_rows_identical':5400,'stratum_rows_independently_recomputed':4860,
        'raw_hybrid_linear_metric_checks':linear_checks,'maximum_hierarchical_metric_difference':maximum,
        'raw_forecast_and_checkpoint_bytes_verified_locally':False,'cellwise_errors_recomputed_locally':False,
        'new_target_views_opened':0,'new_optimizer_steps':0,'new_reverse_draws':0,'validation_used':False,'final_test_used':False}
    return assets,rows,validation

def archive(root,source):
    assets,rows,v=validate(root,source);folder=Path(root)/REPORT_REL;folder.mkdir(parents=True,exist_ok=True)
    for name,raw in assets.items():
        path=folder/name
        if path.exists() and path.read_bytes()!=raw:raise ValueError('Existing outer archive differs')
        path.write_bytes(raw)
    (folder/'results.zip').write_bytes(Path(source).read_bytes());atomic_json(folder/'archive_validation.json',v);return v
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);a=p.parse_args();print(json.dumps(archive(a.root,a.archive),indent=2))
