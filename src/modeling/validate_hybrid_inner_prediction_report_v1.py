"""Validate/retain the completed inner report. Raw Drive files are not local."""
import argparse,hashlib,json,re,zipfile
from pathlib import Path
from station_holdout_development_v1 import read_json,sha256,atomic_json,digest_json
from generate_hybrid_inner_predictions_v1 import static_preflight
from hybrid_inner_prediction_artifacts_v1 import PROTOCOL_REL,TRAIN_REPORT_REL,contexts,target_layout
from hybrid_inner_components_contract_v1 import MODELS

REPORT_REL='data/interim/modeling/reports/hybrid_inner_predictions_v1'
def encoded(x):return (json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()

def validate(root,source):
    root,source=Path(root),Path(source);r=read_json(source);p,training,train,pools=static_preflight(root,root)
    release=read_json(root/'dist/hybrid_inner_predictions_v1_release.json')
    if sha256(root/release['package'])!=release['package_sha256'] or sha256(root/PROTOCOL_REL)!=release['protocol_sha256']:raise ValueError('Prediction release changed')
    with zipfile.ZipFile(root/release['package']) as z:
        raw=z.read('payload_manifest.json');m=json.loads(raw)
        if any(sha256(root/n)!=h or hashlib.sha256(z.read(n)).hexdigest()!=h for n,h in m['file_sha256'].items()):raise ValueError('Prediction payload changed')
    identity={'contract_id':'hybrid_inner_predictions_run_v1','protocol_sha256':sha256(root/PROTOCOL_REL),
        'payload_manifest_sha256':hashlib.sha256(raw).hexdigest(),'training_report_sha256':p['training_report_sha256'],'environment':train['environment']}
    identity_sha=hashlib.sha256(encoded(identity)).hexdigest()
    expected={'status':'completed_hybrid_inner_target_free_predictions_v1','identity_sha256':identity_sha,'protocol_sha256':sha256(root/PROTOCOL_REL),
        'training_report_sha256':p['training_report_sha256'],'environment':train['environment'],'terminal_checkpoint_bytes_verified':40,
        'unique_inner_mask_count':628,'inner_assignment_count':20,'learned_prediction_case_count':10048,'interpolation_case_count':628,
        'learned_prediction_row_count':7904640,'interpolation_prediction_row_count':494040,'retained_diffusion_draw_count':502400,
        'retained_draw_file_count':5024,'retained_float32_draw_bytes_excluding_headers':1580928000,'model_weights_updated':False,
        'optimizer_steps':0,'heldout_targets_accessed':False,'hybrid_weights_fitted':False,'calibration_fitted':False,
        'candidate_quality_evaluated':False,'validation_used':False,'final_test_used':False}
    if any(r.get(k)!=v for k,v in expected.items()):raise ValueError('Completed generation scope/identity differs')
    if any(type(r[k]) is not int or r[k]<0 for k in ('fresh_case_count','resumed_case_count')) or r['fresh_case_count']+r['resumed_case_count']!=10676:raise ValueError('Generation resume/fresh scope differs')
    runtime={'status':'passed_hybrid_inner_prediction_runtime_v1','four_real_branches_and_native_sampler':{
        'status':'passed_residual_fit_diagnostic_runtime_v1','all_four_prediction_branches_checked':True,
        'true_native_residual_and_public_sampler_exact_physical_quantile_parity':True,
        'zero_weight_point_and_visible_anchor_physical_decode_checked':True,'synthetic_diffusion_draws':300,
        'real_data_optimizer_steps':0,'synthetic_optimizer_steps':0,'synthetic_targets_only':True},
        'four_new_generator_physical_branches_checked':True,'all_five_channel_layout_checked':True,
        'retained_draw_roundtrip_and_exact_physical_quantiles_checked':True,'synthetic_only':True,
        'real_data_optimizer_steps':0,'synthetic_optimizer_steps':0,'real_targets_accessed':False}
    if r['runtime_contracts']!=runtime:raise ValueError('Generation numerical runtime gate differs')
    views=contexts(next(iter(pools.values())).base,pools,training,root);wanted=[]
    for sid in sorted(next(iter(pools.values())).base.stations):
        v=next(v for v in views if v.assignment['inner_heldout_station_id']==sid)
        wanted.append((f'baselines/{sid}/prediction_manifest.json','interpolation',v.metas,
            {'identity_sha256':identity_sha,'station_id':sid,'selection_sha256':v.selection_sha}))
    for entry in training['pools']:
        for kind in MODELS:
            cp=next(x for x in train['records'] if (x['pool_id'],x['model'])==(entry['pool_id'],kind))
            for v in (v for v in views if v.fit.pool_id==entry['pool_id']):
                wanted.append((f'models/{entry["pool_id"]}/{v.assignment["inner_heldout_station_id"]}/{kind}/prediction_manifest.json',kind,v.metas,
                    {'identity_sha256':identity_sha,'inner_view':v.identity(),'checkpoint_sha256':cp['checkpoint_sha256'],'scaler_sha256':entry['scaler_sha256']}))
    if len(r['artifacts'])!=85 or len({a['path'] for a in r['artifacts']})!=85:raise ValueError('Need85 distinct group artifacts')
    for a,(path,kind,metas,binding) in zip(r['artifacts'],wanted):
        rows=sum(len(target_layout(m)) for m in metas)
        if a['path']!=path or a['model']!=kind or a['binding']!=binding or a['example_count']!=len(metas) or a['prediction_row_count']!=rows or not 0<=a['available_row_count']<=rows or (kind!='interpolation' and a['available_row_count']!=rows):raise ValueError('Generation artifact station/checkpoint/binding/count differs')
        if any(not re.fullmatch('[0-9a-f]{64}',a[k]) for k in ('sha256','prediction_csv_sha256')):raise ValueError('Invalid artifact hash')
    run_name='hybrid_inner_predictions_v1_'+sha256(root/PROTOCOL_REL)[:12]
    if r['report']!='/content/drive/MyDrive/CEVRE_PRO_COLAB_RUNS/'+run_name+'/report.json':raise ValueError('Generation run path differs')
    completion={'contract_id':'hybrid_inner_all_target_free_predictions_v1','identity_sha256':identity_sha,'training_report_sha256':p['training_report_sha256'],
        'artifacts':r['artifacts'],'retained_draw_file_count':5024,'heldout_targets_accessed':False}
    if hashlib.sha256(encoded(completion)).hexdigest()!=r['completion_manifest_sha256']:raise ValueError('Generation completion does not reconstruct')
    v={'status':'passed_hybrid_inner_prediction_report_v1','report_sha256':sha256(source),'identity_sha256':identity_sha,
        'completion_manifest_sha256':r['completion_manifest_sha256'],'protocol_sha256':r['protocol_sha256'],'run_name':run_name,
        'group_bindings_verified':85,'learned_cases_verified':10048,'retained_draw_files_reported':5024,
        'raw_prediction_and_draw_bytes_verified_locally':False,'checkpoint_bytes_verified_locally':False,
        'real_artifact_checks_required_before_targets':True,'new_optimizer_steps':0,'target_views_opened_locally':0,'validation_used':False,'final_test_used':False}
    return identity,completion,v

def ingest(root,source):
    root=Path(root);identity,completion,v=validate(root,source);folder=root/REPORT_REL;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'report.json').exists() and sha256(folder/'report.json')!=v['report_sha256']:raise ValueError('Different generation report already archived')
    (folder/'report.json').write_bytes(Path(source).read_bytes());(folder/'identity.json').write_bytes(encoded(identity));(folder/'completion.json').write_bytes(encoded(completion));atomic_json(folder/'validation.json',v)
    return v
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('report',type=Path);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);a=p.parse_args();print(json.dumps(ingest(a.root,a.report),indent=2))
