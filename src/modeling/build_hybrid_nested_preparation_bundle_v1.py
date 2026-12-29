"""Freeze the CPU nested-data preparation package; no model training command."""
import argparse,json,zipfile
from pathlib import Path
from station_holdout_development_v1 import read_json,sha256,atomic_json,digest_json
from hybrid_nested_data_v1 import PLAN_REL,PROTOCOL_REL
from prepare_hybrid_nested_development_v1 import metadata_plan,source_identity
from validate_python_global_names_v1 import validate_file

BUNDLE_REL='dist/CEVRE_PRO_hybrid_nested_preparation_v1.pyz'
CODE=('hybrid_nested_data_v1.py','prepare_hybrid_nested_development_v1.py',
    'build_hybrid_nested_preparation_bundle_v1.py','station_holdout_development_v1.py',
    'station_holdout_pilot_contract_v1.py','fit_train_scaler_candidates.py','validate_python_global_names_v1.py')
BOOTSTRAP=r'''"""CEVRE_PRO CPU nested hybrid preparation; no training/heldout targets."""
import argparse,hashlib,json,sys,tempfile,zipfile
from pathlib import Path,PurePosixPath
def digest(x):return hashlib.sha256(x).hexdigest()
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root',type=Path);p.add_argument('--output-dir',type=Path)
p.add_argument('--inspect',action='store_true');p.add_argument('--verify-extract',action='store_true')
p.add_argument('--preflight-only',action='store_true');a=p.parse_args();sys.dont_write_bytecode=True
with zipfile.ZipFile(sys.argv[0]) as z:
    raw=z.read('payload_manifest.json');m=json.loads(raw);files=m['file_sha256'];names=z.namelist()
    if len(names)!=len(set(names)) or set(names)!=set(files)|{'payload_manifest.json','__main__.py'}:raise ValueError('Unexpected/duplicate preparation member')
    for name,expected in files.items():
        path=PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or not path.parts or ':' in path.parts[0] or chr(92) in name:raise ValueError('Unsafe preparation path')
        if digest(z.read(name))!=expected:raise ValueError('Preparation payload changed: '+name)
    if a.inspect:
        print(json.dumps({'status':'verified_hybrid_nested_preparation_bundle_v1','payload_file_count':len(files)},indent=2));sys.exit(0)
    if not a.verify_extract and (a.root is None or a.output_dir is None):p.error('--root and --output-dir required')
    payload=Path(tempfile.gettempdir())/('CEVRE_PRO_hybrid_nested_prep_v1_'+digest(raw)[:16]);payload.mkdir(parents=True,exist_ok=True)
    for name,expected in {**files,'payload_manifest.json':digest(raw)}.items():
        path=payload.joinpath(*PurePosixPath(name).parts)
        if path.exists():
            if digest(path.read_bytes())!=expected:raise ValueError('Existing preparation payload changed: '+name)
        else:path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(z.read(name))
if a.verify_extract:
    print(json.dumps({'status':'verified_extracted_hybrid_preparation_v1','payload_root':str(payload)},indent=2));sys.exit(0)
sys.path.insert(0,str(a.root.resolve()/'src/modeling'));sys.path.insert(0,str(payload/'src/modeling'))
from prepare_hybrid_nested_development_v1 import run
r=run(a.root,payload,a.output_dir,preflight_only=a.preflight_only)
keys=('status','unique_fit3_pool_count','nested_assignment_count','new_selection_mask_count','resumed_pool_count',
      'optimizer_steps','synthetic_target_views_opened','new_model_training_started','hybrid_weights_fitted',
      'validation_used','final_test_used','report','results_archive')
print(json.dumps({k:r[k] for k in keys if k in r},indent=2))
'''

def run(root):
    root=Path(root).resolve()
    from audit_residual_fit_diagnostic_archive_v1 import validate,REPORT_REL
    _,_,_,validation=validate(root,root/REPORT_REL/'results.zip')
    if validation!=read_json(root/REPORT_REL/'archive_validation.json'):raise ValueError('FIT diagnostic evidence differs')
    pools,assignments,selections,excluded=metadata_plan(root,root)
    pilot_rel='configs/modeling/interpolation_anchor_pilot_protocol_v1.json'
    pilot=read_json(root/pilot_rel)
    files={PLAN_REL,pilot_rel,'configs/modeling/residual_anchor_train_diagnostic_selection_v2.json',
        f'{REPORT_REL}/report.json',f'{REPORT_REL}/summary.json',f'{REPORT_REL}/archive_validation.json',
        *(f['evaluation_selection'] for f in pilot['folds']),*(f'src/modeling/{name}' for name in CODE)}
    for name in files:
        if name.endswith('.py'):validate_file(root/name)
    for name,expected in pilot['frozen_dependency_sha256'].items():
        if sha256(root/name)!=expected:raise ValueError('Original frozen source changed: '+name)
    p={'protocol_id':'hybrid_nested_preparation_v1','status':'frozen_preparation_only',
        'purpose':'Prepare station-disjoint inner data/scalers for a multiple-component hybrid; no model/gate/calibration fitting.',
        'source_identity':source_identity(root),'frozen_dependency_sha256':pilot['frozen_dependency_sha256'],
        'payload_dependency_sha256':{name:sha256(root/name) for name in sorted(files)},
        'diagnostic_report_sha256':validation['report_sha256'],'expected_pool_ids':sorted(pools),
        'nested_assignments':assignments,'unique_fit3_pool_count':10,'nested_assignment_count':20,
        'station_selection_content_sha256':{sid:digest_json(r) for sid,r in selections.items()},
        'new_selection_mask_count':628,'selection_uses_numeric_targets':False,
        'selection_role':'inner_oof_development_only','original_outer_evaluation_mask_count':630,
        'outer_evaluation_references':[{'fold_id':f['fold_id'],'path':f['evaluation_selection'],'sha256':f['evaluation_selection_sha256']} for f in pilot['folds']],
        'support_exception':'Roanoke long full-five-channel 17-day stratum has only 2 original masks, both previously scored, so inner selection has 0 here; 62 supported strata/124 masks there, 63/126 elsewhere. No old-ID reuse, task fabrication or change to original outer V1 frame.',
        'selection_exclusions':'Original 630 scored masks plus latest FIT diagnostic V2 unique masks; ID-disjoint does not imply independent new test stations.',
        'scaler_candidate':'robust_iqr_global_pooled','scaler_scope':'Unique numeric eligible cells of exactly each three-station FIT set; both excluded stations absent from fitting.',
        'shared_pool_rule':'A model/scaler trained on the same exact three stations can serve two nested assignments that swap the two excluded stations, only with identical source/scaler/schedule/model/seed contracts. No outer-heldout station enters fitting.',
        'candidate_schedule':'2000 proposed balanced batches x2 per pool, metadata-only; a later separate model training protocol must freeze actual component list and execution budget.',
        'existing_four_station_checkpoints_allowed_for_inner_oof':False,
        'fit3_scaler_final_for_project':False,'clipping':False,'data_or_mask_modification_permitted':False,
        'optimizer_steps':0,'synthetic_target_views_permitted':False,'new_component_training_started':False,
        'hybrid_weights_fitted':False,'validation_used':False,'final_test_access_permitted':False,
        'technical_stop':'Hash/provenance/support/nonfinite/nonpositive-IQR error: stop; do not change transformations or tasks automatically.',
        'next_step':'Validate complete preparation archive; then version a fresh three-station component training protocol. Selection/gates/calibration use only inner out-of-station development outputs.'}
    atomic_json(root/PROTOCOL_REL,p);files.add(PROTOCOL_REL)
    manifest={'contract_id':'hybrid_nested_preparation_bundle_v1','protocol_sha256':sha256(root/PROTOCOL_REL),
        'file_sha256':{name:sha256(root/name) for name in sorted(files)}}
    content={name:(root/name).read_bytes() for name in sorted(files)}
    content['payload_manifest.json']=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode()
    content['__main__.py']=BOOTSTRAP.encode()
    package=root/BUNDLE_REL;package.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name,raw in content.items():
            entry=zipfile.ZipInfo(name,date_time=(2026,12,10,0,0,0));entry.compress_type=zipfile.ZIP_DEFLATED
            entry.external_attr=0o100644<<16;z.writestr(entry,raw)
    result={'status':'ready_hybrid_nested_data_preparation_v1_cpu_execution_pending','package':BUNDLE_REL,
        'package_sha256':sha256(package),'package_bytes':package.stat().st_size,'payload_file_count':len(files),
        'protocol':PROTOCOL_REL,'protocol_sha256':sha256(root/PROTOCOL_REL),'unique_fit3_pool_count':10,
        'nested_assignment_count':20,'new_selection_mask_count':628,'optimizer_steps':0,
        'synthetic_target_views_opened_locally':0,'new_model_training_started':False,'hybrid_weights_fitted':False,
        'validation_used':False,'final_test_used':False}
    atomic_json(root/'dist/hybrid_nested_preparation_v1_release.json',result)
    print(json.dumps(result,indent=2));return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    run(parser.parse_args().root)
