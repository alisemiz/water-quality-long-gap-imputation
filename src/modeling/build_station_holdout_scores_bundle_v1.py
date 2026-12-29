"""Package the fixed scoring phase; it opens targets only after the byte gate."""
from __future__ import annotations
import argparse,ast,json,zipfile
from pathlib import Path
from station_holdout_development_v1 import atomic_json,read_json,sha256
from station_holdout_prediction_artifacts_v1 import PROTOCOL_REL as GENERATION_REL
from station_holdout_pilot_contract_v1 import PROTOCOL_REL as PILOT_REL
from score_station_holdout_pilot_v1 import PROTOCOL_REL
from validate_station_holdout_prediction_report_v1 import REPORT_REL,validate

BUNDLE_REL='dist/CEVRE_PRO_station_holdout_scores_v1.pyz'
CODE=('validate_station_holdout_prediction_report_v1.py','station_holdout_scoring_metrics_v1.py',
      'score_station_holdout_pilot_v1.py','build_station_holdout_scores_bundle_v1.py')

BOOTSTRAP=r'''"""CEVRE_PRO frozen pilot scoring bootstrap; no training or new predictions."""
import argparse,hashlib,json,sys,tempfile,zipfile
from pathlib import Path,PurePosixPath
def digest(data):return hashlib.sha256(data).hexdigest()
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',type=Path);parser.add_argument('--output-dir',type=Path)
parser.add_argument('--inspect',action='store_true');parser.add_argument('--verify-extract',action='store_true')
parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args();sys.dont_write_bytecode=True
with zipfile.ZipFile(sys.argv[0]) as archive:
    names=archive.namelist();raw=archive.read('payload_manifest.json');manifest=json.loads(raw);files=manifest['file_sha256']
    if len(names)!=len(set(names)) or set(names)!=set(files)|{'payload_manifest.json','__main__.py'}:raise ValueError('Unexpected/duplicate scoring package member')
    for name,expected in files.items():
        p=PurePosixPath(name)
        if p.is_absolute() or '..' in p.parts or not p.parts or ':' in p.parts[0] or chr(92) in name:raise ValueError('Unsafe payload path')
        if digest(archive.read(name))!=expected:raise ValueError('Scoring payload bytes changed: '+name)
    if args.inspect:
        print(json.dumps({'status':'verified_scoring_bundle_v1','payload_file_count':len(files),'scoring_protocol_sha256':manifest['scoring_protocol_sha256']},indent=2));sys.exit(0)
    if not args.verify_extract and (args.root is None or args.output_dir is None):parser.error('--root and --output-dir are required')
    payload=Path(tempfile.gettempdir())/('CEVRE_PRO_scores_v1_'+digest(raw)[:16]);payload.mkdir(parents=True,exist_ok=True)
    for name,expected in {**files,'payload_manifest.json':digest(raw)}.items():
        path=payload.joinpath(*PurePosixPath(name).parts)
        if path.exists():
            if digest(path.read_bytes())!=expected:raise ValueError('Existing scoring payload differs: '+name)
        else:path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(archive.read(name))
if args.verify_extract:
    print(json.dumps({'status':'verified_extracted_scoring_bundle_v1','payload_root':str(payload)},indent=2));sys.exit(0)
sys.path.insert(0,str(args.root.resolve()/'src/modeling'));sys.path.insert(0,str(payload/'src/modeling'))
from score_station_holdout_pilot_v1 import run
report=run(args.root,payload,args.output_dir,preflight_only=args.preflight_only)
fields=('status','selected_example_count','target_view_count','actual_prediction_csv_bytes_verified',
        'actual_terminal_checkpoint_bytes_verified','optimizer_steps','new_reverse_draws','heldout_targets_accessed',
        'validation_used','final_test_used','report','results_archive')
result={k:report[k] for k in fields if k in report}
if 'summary' in report:result['primary_core_station_macro']=report['summary']['primary_core_station_macro']
print(json.dumps(result,indent=2))
'''

def run(root):
    root=Path(root).resolve()
    _,_,_,validation=validate(root,root/REPORT_REL/'report.json')
    if validation!=read_json(root/REPORT_REL/'report_validation.json'):raise ValueError('Archived R5 validation differs')
    generation=read_json(root/GENERATION_REL);pilot=read_json(root/PILOT_REL)
    files={*generation['payload_dependency_sha256'],GENERATION_REL,
        *(f'{REPORT_REL}/{name}' for name in ('report.json','identity.json','completion.json','expected_manifests.json','report_validation.json')),
        *(f'src/modeling/{name}' for name in CODE)}
    for name in files:
        if name.endswith('.py'):ast.parse((root/name).read_text(encoding='utf-8'),filename=name)
    protocol={'protocol_id':'station_holdout_pilot_scoring_v1','status':'ready_frozen_metric_scoring',
        'prediction_report':f'{REPORT_REL}/report.json','prediction_report_sha256':validation['report_sha256'],
        'prediction_identity_sha256':validation['reconstructed_identity_sha256'],
        'completion_manifest_sha256':validation['reconstructed_completion_sha256'],
        'prediction_run_name':validation['prediction_run_name'],'expected_completion':f'{REPORT_REL}/completion.json',
        'expected_manifests':f'{REPORT_REL}/expected_manifests.json',
        'payload_dependency_sha256':{name:sha256(root/name) for name in sorted(files)},
        'metric_specification':pilot['evaluation'],'scoring_device':'cpu_standard_library',
        'gate':'Verify actual training/prediction identities, complete global manifest, 15 terminal checkpoint SHA/markers, 20 prediction manifests and CSV SHA/keys/finite/quantile/support counts, and 15 loader receipts before any target view.',
        'target_scope':'Exactly 630 fixed internal TRAIN-station-heldout synthetic masks, one raw target view each cached for all four methods; global TRAIN __getitem__ stays blocked.',
        'target_access_before_gate_permitted':False,'heldout_target_access_after_gate_permitted':True,
        'optimizer_steps':0,'new_reverse_draws':0,'validation_used':False,'final_test_access_permitted':False,
        'interval_method':'WIS, inclusive central coverage and widths for diffusion only; deterministic/reference intervals remain null.',
        'aggregation':'Equal example/channel -> equal family/pattern/duration/channel strata -> equal four core folds. Raw-unit MAE/bias only in per-channel example/stratum tables. Bad River separate.',
        'support':'Interpolation unavailable remains missing; recompute all-method contrasts on paired example/channel support with explicit denominators.',
        'confidence_intervals_computed':False,'automatic_model_selection_performed':False,
        'model_scaler_checkpoint_hybrid_calibration_changes_permitted':False,
        'output_policy':'Write score tables/report only after deterministic scoring and final source rehash. Completed results reused after source and output verification; incomplete CPU scoring may be rerun with same immutable inputs.',
        'next_step':'Review complete score ZIP before any new experiment. Florida is reused validation, California stays sealed.'}
    atomic_json(root/PROTOCOL_REL,protocol);files.add(PROTOCOL_REL)
    manifest={'contract_id':'station_holdout_scores_bundle_v1','scoring_protocol_sha256':sha256(root/PROTOCOL_REL),
        'file_sha256':{name:sha256(root/name) for name in sorted(files)}}
    contents={name:(root/name).read_bytes() for name in sorted(files)}
    contents['payload_manifest.json']=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    contents['__main__.py']=BOOTSTRAP.encode('utf-8')
    package=root/BUNDLE_REL;package.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name,data in contents.items():
            entry=zipfile.ZipInfo(name,date_time=(2026,12,9,0,0,0));entry.compress_type=zipfile.ZIP_DEFLATED;entry.external_attr=0o100644<<16
            archive.writestr(entry,data)
    release={'status':'ready_fixed_scoring_bundle_v1_actual_drive_gate_and_targets_pending','package':BUNDLE_REL,
        'package_sha256':sha256(package),'package_bytes':package.stat().st_size,'payload_file_count':len(files),
        'scoring_protocol':PROTOCOL_REL,'scoring_protocol_sha256':sha256(root/PROTOCOL_REL),
        'prediction_report_sha256':validation['report_sha256'],'selected_example_count':630,
        'actual_prediction_csv_bytes_verified_locally':False,'scores_computed_locally':False,
        'optimizer_steps':0,'new_reverse_draws':0,'heldout_targets_accessed_locally':False,'validation_used':False,'final_test_used':False}
    atomic_json(root/'dist/station_holdout_scores_v1_release.json',release)
    print(json.dumps(release,indent=2));return release

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    run(parser.parse_args().root)
