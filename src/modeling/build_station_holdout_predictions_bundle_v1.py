"""Package the frozen, target-free 630-example prediction phase."""
from __future__ import annotations
import argparse
import ast
import json
import zipfile
from pathlib import Path

from station_holdout_development_v1 import atomic_json,read_json,sha256
from station_holdout_prediction_artifacts_v1 import PROTOCOL_REL
from station_holdout_pilot_contract_v1 import PROTOCOL_REL as PILOT_REL
from validate_station_holdout_training_report_v1 import REPORT_REL,validate

BUNDLE_REL='dist/CEVRE_PRO_station_holdout_predictions_v1.pyz'
CODE=('validate_station_holdout_training_report_v1.py','station_holdout_prediction_artifacts_v1.py',
      'generate_station_holdout_predictions_v1.py','build_station_holdout_predictions_bundle_v1.py')

BOOTSTRAP=r'''"""CEVRE_PRO target-free pilot prediction bootstrap."""
import argparse,hashlib,json,sys,tempfile,zipfile
from pathlib import Path,PurePosixPath
def digest(data):return hashlib.sha256(data).hexdigest()
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',type=Path)
parser.add_argument('--output-dir',type=Path)
parser.add_argument('--inspect',action='store_true')
parser.add_argument('--verify-extract',action='store_true')
parser.add_argument('--preflight-only',action='store_true')
args=parser.parse_args()
sys.dont_write_bytecode=True
with zipfile.ZipFile(sys.argv[0]) as archive:
    names=archive.namelist()
    raw=archive.read('payload_manifest.json');manifest=json.loads(raw);files=manifest['file_sha256']
    if len(names)!=len(set(names)) or set(names)!=set(files)|{'payload_manifest.json','__main__.py'}:
        raise ValueError('Unexpected or duplicate prediction package member')
    for name,expected in files.items():
        p=PurePosixPath(name)
        if p.is_absolute() or '..' in p.parts or not p.parts or ':' in p.parts[0] or chr(92) in name:raise ValueError('Unsafe payload path')
        if digest(archive.read(name))!=expected:raise ValueError('Prediction payload bytes changed: '+name)
    if args.inspect:
        print(json.dumps({'status':'verified_prediction_bundle_v1','payload_file_count':len(files),'generation_protocol_sha256':manifest['generation_protocol_sha256']},indent=2));sys.exit(0)
    if not args.verify_extract and (args.root is None or args.output_dir is None):parser.error('--root and --output-dir are required')
    payload=Path(tempfile.gettempdir())/('CEVRE_PRO_predictions_v1_'+digest(raw)[:16]);payload.mkdir(parents=True,exist_ok=True)
    for name,expected in {**files,'payload_manifest.json':digest(raw)}.items():
        path=payload.joinpath(*PurePosixPath(name).parts)
        if path.exists():
            if digest(path.read_bytes())!=expected:raise ValueError('Existing prediction payload differs: '+name)
        else:
            path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(archive.read(name))
if args.verify_extract:
    print(json.dumps({'status':'verified_extracted_prediction_bundle_v1','payload_root':str(payload)},indent=2));sys.exit(0)
sys.path.insert(0,str(args.root.resolve()/'src/modeling'));sys.path.insert(0,str(payload/'src/modeling'))
from generate_station_holdout_predictions_v1 import run
report=run(args.root,payload,args.output_dir,preflight_only=args.preflight_only)
fields=('status','selected_example_count','terminal_checkpoint_bytes_verified','learned_prediction_case_count',
        'learned_prediction_row_count','resumed_learned_case_count','optimizer_steps','heldout_targets_accessed','validation_used','final_test_used','report')
print(json.dumps({k:report[k] for k in fields if k in report},indent=2))
'''


def run(root):
    root=Path(root).resolve()
    _,validation=validate(root,root/REPORT_REL/'report.json')
    if validation!=read_json(root/REPORT_REL/'validation.json'):raise ValueError('Archived training validation changed')
    pilot=read_json(root/PILOT_REL)
    files={*pilot['payload_dependency_sha256'],PILOT_REL,
        f'{REPORT_REL}/report.json',f'{REPORT_REL}/identity.json',f'{REPORT_REL}/validation.json',
        *(f'src/modeling/{name}' for name in CODE)}
    for name in files:
        if name.endswith('.py'):ast.parse((root/name).read_text(encoding='utf-8'),filename=name)
    protocol={'protocol_id':'station_holdout_pilot_predictions_v1','status':'ready_frozen_target_free_generation',
        'purpose':'Verify all 15 terminal checkpoint bytes, then persist fixed heldout predictions only; no scoring or target opening.',
        'pilot_protocol_sha256':sha256(root/PILOT_REL),'training_report':f'{REPORT_REL}/report.json',
        'training_report_sha256':validation['report_sha256'],'training_identity_sha256':validation['reconstructed_identity_sha256'],
        'training_run_name':validation['training_run_name'],'terminal_checkpoint_byte_checks_required':15,
        'payload_dependency_sha256':{name:sha256(root/name) for name in sorted(files)},
        'sampling_specification':pilot['evaluation'],
        'source_role':'train','selected_example_count':630,'learned_model_example_predictions':1890,
        'retained_diffusion_draw_count':126000,'learned_prediction_rows_expected':1531080,
        'interpolation_target_rows_expected':510360,'optimizer_steps':0,'model_weights_updated':False,
        'heldout_target_access_permitted':False,'validation_used':False,'final_test_access_permitted':False,
        'checkpoint_selection_changed':False,'scaler_decision_changed':False,'clipping':False,'raw_draws_saved':False,
        'inverse_quantile_order':'Float64 raw affine inverse before linear quantiles; cross-check actual cells with checked fold scaler and scalar rank oracle.',
        'interpolation':'Two visible eligible same-channel boundaries inside window; missing boundary => unavailable, no fallback.',
        'resume':'One atomic CSV and committed marker per model/example. Bind generation identity, source/selection/scaler/checkpoint, example metadata and seed. Verify existing CSV keys/finiteness/hash. Completed run/report immutable.',
        'model_state_check':'Exact state hash after any actual model inference; original checkpoint file hashes also rechecked after generation.',
        'target_gate':'Block global-TRAIN __getitem__, loss_targets_at, and receipt-based heldout access throughout generation. Create complete receipts after all cases; never unlock them in this command.',
        'next_phase':'After all fifteen model manifests plus five interpolation manifests pass completion, use a separate scoring command under original frozen metrics. No model changes or selection from partial outputs.'}
    atomic_json(root/PROTOCOL_REL,protocol);files.add(PROTOCOL_REL)
    manifest={'contract_id':'station_holdout_predictions_bundle_v1','generation_protocol_sha256':sha256(root/PROTOCOL_REL),
        'file_sha256':{name:sha256(root/name) for name in sorted(files)}}
    contents={name:(root/name).read_bytes() for name in sorted(files)}
    contents['payload_manifest.json']=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    contents['__main__.py']=BOOTSTRAP.encode('utf-8')
    package=root/BUNDLE_REL;package.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name,data in contents.items():
            entry=zipfile.ZipInfo(name,date_time=(2026,12,9,0,0,0));entry.compress_type=zipfile.ZIP_DEFLATED;entry.external_attr=0o100644<<16
            archive.writestr(entry,data)
    result={'status':'ready_target_free_prediction_bundle_v1_gpu_generation_pending','package':BUNDLE_REL,
        'package_sha256':sha256(package),'package_bytes':package.stat().st_size,'payload_file_count':len(files),
        'generation_protocol':PROTOCOL_REL,'generation_protocol_sha256':sha256(root/PROTOCOL_REL),
        'training_report_sha256':validation['report_sha256'],'selected_example_count':630,
        'learned_prediction_rows_expected':1531080,'terminal_checkpoint_bytes_verified_locally':False,
        'optimizer_steps':0,'heldout_targets_accessed':False,'validation_used':False,'final_test_used':False}
    atomic_json(root/'dist/station_holdout_predictions_v1_release.json',result)
    print(json.dumps(result,indent=2));return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    run(parser.parse_args().root)
