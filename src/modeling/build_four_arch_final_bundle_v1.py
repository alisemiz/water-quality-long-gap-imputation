"""Package frozen decisions and opaque California bytes; no numeric final loader locally."""
import argparse
import json
import zipfile
from pathlib import Path
from station_holdout_development_v1 import read_json,sha256,atomic_json
from audit_four_arch_full_training_v1 import REPORT_REL as TRAIN_REL
from four_arch_final_contract_v1 import (PROTOCOL_REL,ARTIFACT_REL,MODELS,METHODS,metadata_frame,preflight,relative,SPLIT_REL,MASK_REL)
from build_station_holdout_pilot_bundle_v1 import BOOTSTRAP
from validate_python_global_names_v1 import validate_file

BUNDLE_REL='dist/CEVRE_PRO_four_arch_final_evaluation_v1.pyz'
CODE=('audit_four_arch_full_training_v1.py','four_arch_final_contract_v1.py','four_arch_final_scoring_v1.py',
    'four_arch_final_artifacts_v1.py','evaluate_four_arch_final_v1.py','build_four_arch_final_bundle_v1.py')


def bootstrap():
    s=BOOTSTRAP.replace('from train_station_holdout_pilot_v1 import run','from evaluate_four_arch_final_v1 import run')
    s=s.replace('CEVRE_PRO_pilot_v1_','CEVRE_PRO_four_arch_final_v1_').replace('pilot_bundle_v1','four_arch_final_evaluation_bundle_v1')
    start=s.index("fields=('status'");end=s.index('print(json.dumps',start)
    return s[:start]+"fields=('status','selected_final_masks','target_cells','channel_strata','target_free_forecast_cases','optimizer_steps','validation_used','final_test_used','all_decisions_frozen_before_final_access','full_46608_benchmark_completed','report','results_archive')\n"+s[end:]


def zip_bytes(z,name,raw):
    info=zipfile.ZipInfo(name,date_time=(2026,12,14,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o100644<<16
    z.writestr(info,raw)


def run(root):
    root=Path(root).resolve();trained=read_json(root/TRAIN_REL/'report.json');audit=read_json(root/TRAIN_REL/'archive_validation.json')
    if (audit['status']!='passed_four_arch_full_training_archive_v1' or sha256(root/TRAIN_REL/'report.json')!=audit['report_sha256']
        or any(sha256(root/TRAIN_REL/a['path'])!=a['sha256'] for a in trained['output_artifacts'])):raise ValueError('Completed full-training evidence changed')
    release=read_json(root/'dist/four_arch_full_training_v1_release.json')
    if sha256(root/release['package'])!=release['package_sha256']:raise ValueError('Published training package changed')
    with zipfile.ZipFile(root/release['package']) as z:old=json.loads(z.read('payload_manifest.json'))
    files=set(old['file_sha256'])|{*(f'src/modeling/{n}' for n in CODE)}
    files.update(f'{TRAIN_REL}/{n}' for n in ('report.json','archive_validation.json',*(a['path'] for a in trained['output_artifacts'])))
    split=read_json(root/SPLIT_REL);masks=read_json(root/MASK_REL);e=next(e for e in split['stations'] if e['role']=='final_test')
    o=next(o for o in masks['station_outputs'] if o['station_id']==e['station_id']);local=read_json(root/relative(e['dataset_manifest']))
    # Metadata selection only. CSV bytes are copied as opaque artifacts below;
    # no numerical CSV parser or final-test dataset is constructed by the builder.
    mask_path=relative(o['path']);csv_path=relative(e['output_csv'])
    if sha256(root/mask_path)!=o['sha256'] or sha256(root/csv_path)!=e['output_sha256']:raise ValueError('Frozen California source hash differs')
    with (root/mask_path).open(encoding='utf-8') as f:records=[json.loads(line) for line in f if line.strip()]
    frame=metadata_frame(records,e['output_sha256'],o['sha256']);frame_rel=ARTIFACT_REL+'/metadata_frame.json'
    atomic_json(root/frame_rel,frame);del records
    sealed_rel=ARTIFACT_REL+'/sealed_california_inputs_v1.zip';sealed=root/sealed_rel;sealed.parent.mkdir(parents=True,exist_ok=True)
    inputs=[csv_path,mask_path,relative(e['dataset_manifest']),relative(local['config'])]
    with zipfile.ZipFile(sealed,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name in inputs:zip_bytes(z,name,(root/name).read_bytes())
    files.update((frame_rel,sealed_rel))
    for name in files:
        if name.endswith('.py'):validate_file(root/name)
    train_p=read_json(root/'configs/modeling/four_arch_full_training_protocol_v1.json')
    stats=read_json(root/train_p['scaler_report'])['pooled_train_statistics']
    p={'protocol_id':'four_arch_final_evaluation_v1','status':'frozen_before_final_test_access',
        'purpose':'One bounded final evaluation after all four terminal models and all model/scaler/fusion/scoring/postprocessing decisions are frozen. No tuning from final targets.',
        'payload_dependency_sha256':{n:sha256(root/n) for n in sorted(files)},
        'training_report_sha256':audit['report_sha256'],'training_run_name':trained['report'].split('/')[-2],
        'models':list(MODELS),'methods':list(METHODS),'primary':'four_weighted_adjusted',
        'frame':frame_rel,'frame_sha256':sha256(root/frame_rel),'sealed_inputs':sealed_rel,
        'final_input_sha256':{n:sha256(root/n) for n in inputs},'final_mask_path':mask_path,
        'source_csv_sha256':e['output_sha256'],'mask_jsonl_sha256':o['sha256'],
        'scaler_report':train_p['scaler_report'],'scaler_candidate':train_p['scaler_candidate'],
        'fusion_transfer':train_p['fusion_transfer'],'fusion_transfer_sha256':train_p['fusion_transfer_sha256'],
        'backbone':train_p['backbone'],'diffusion':train_p['diffusion'],'new_architecture_settings':train_p['new_architecture_settings'],
        'metric_normalizer_iqr_by_channel':{c:stats[c]['iqr'] for c in stats},
        'sampling':{'draws':100,'steps':50,'chunk_size':8,'quantiles':[.05,.25,.5,.75,.95],'quantile_method':'linear'},
        'sampler_seed':'SHA256 four_arch_final_sample_v1|2026121416|example_id, first8 bytes big-endian modulo2**63, independent CUDA generator per mask; batch1/chunk8.',
        'model_inputs':'25 visible-only condition planes. Four public outputs already absolute_scaled, anchor added once in each model. Convert once to physical units. No clipping/smoothing.',
        'interpolation':'Retrospective two-visible-boundary linear reference. No available boundary pair => unavailable reference, no fallback score; learned anchored models retain declared zero-scaled residual-anchor fallback.',
        'fusion':'Use published arithmetic-mean fifteen weighted-four rules, every deep member >=0.1. Same convex weights at every marginal quantile, signed delta adjusted in global TRAIN IQR preserving q50/nesting. No post-test change.',
        'metrics':['nmae','mae_raw','bias_iqr','bias_raw','wis','coverage50','coverage90','width50_iqr','width90_iqr'],
        'wis':'Mean (0.5*abs(y-q50)+0.25*IS50+0.05*IS90)/2.5 divided by TRAIN IQR; only diffusion and final hybrid are probabilistic.',
        'aggregation':'Cell mean per example/channel, equal examples within family/pattern/duration/channel stratum, equal108 strata for macro. Report15 family/channel groups and equal-support paired point contrasts; single California station.',
        'support':'126 masks, two distinct overlap clusters per63 pattern-duration tasks;216 case/channel,102072 target cells,108 channel strata. Actual full source universe46608. No selection by prediction/target/error.',
        'confidence_intervals_computed':False,'population_claim':'None: one final station and two masks/task; no coverage guarantee or independent/conformal calibration claim.',
        'calibration_transfer_limit':train_p['calibration_transfer_limit'],
        'target_access_order':'Audit all4 checkpoint bytes/state/initialization and synthetic inverse; persist project-local valid final-freeze with actual4 checkpoint hashes, configs/scaler/fusion/metrics/frame/evidence. Only then unpack sealed California bytes and create final_test loader. Persist126 target-free forecasts with100 physical draws/mask. Verify all receipts and frozen fusion algebra before126 target views. Cache committed scoring targets to resume without refitting.',
        'resume':'Same identity/protocol/freeze/seeds. Reuse committed forecast/draw and scoring-target receipts. Completed report verifies artifacts and forecasts then returns without constructing final loader or reopening target views.',
        'export':'Results includes physical scored_cells.npz for independent local score replay, case/stratum tables, full summary, final freeze, checkpoint index and audit receipts. Raw100-draw arrays and checkpoint bytes stay on Drive.',
        'optimizer_steps':0,'validation_used':False,'final_test_access_requires_valid_freeze':True,
        'post_test_tuning_permitted':False,'full_46608_benchmark_completed':False}
    atomic_json(root/PROTOCOL_REL,p);preflight(root,root);files.add(PROTOCOL_REL)
    manifest={'contract_id':'four_arch_final_evaluation_bundle_v1','protocol_sha256':sha256(root/PROTOCOL_REL),
        'file_sha256':{n:sha256(root/n) for n in sorted(files)}}
    with zipfile.ZipFile(root/BUNDLE_REL,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name in sorted(files):zip_bytes(z,name,(root/name).read_bytes())
        zip_bytes(z,'payload_manifest.json',(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode());zip_bytes(z,'__main__.py',bootstrap().encode())
    result={'status':'ready_four_arch_bounded_final_evaluation_v1_colab_execution_pending','package':BUNDLE_REL,
        'package_sha256':sha256(root/BUNDLE_REL),'package_bytes':(root/BUNDLE_REL).stat().st_size,'payload_file_count':len(files),
        'protocol':PROTOCOL_REL,'protocol_sha256':sha256(root/PROTOCOL_REL),'training_report_sha256':audit['report_sha256'],
        'metadata_frame_sha256':sha256(root/frame_rel),'selected_final_masks':126,'target_cells':102072,'channel_strata':108,
        'local_final_test_loader_constructed':False,'numeric_final_target_views_opened_locally':0,
        'opaque_final_source_bytes_packaged':True,'optimizer_steps_executed_locally':0,'final_freeze_created_locally':False,'final_test_evaluated_locally':False}
    atomic_json(root/'dist/four_arch_final_evaluation_v1_release.json',result);print(json.dumps(result,indent=2));return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);run(parser.parse_args().root)
