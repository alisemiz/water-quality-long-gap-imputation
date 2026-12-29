"""Freeze a new exploratory anchor-residual pilot without editing old artifacts."""
import argparse
import ast
import copy
import json
import zipfile
from pathlib import Path
from interpolation_anchor_reference_v1 import ANCHOR_POLICY,ANCHOR_POLICY_SHA256
from interpolation_anchor_pilot_contract_v1 import MODELS,MODEL_IDS,PROTOCOL_REL
from station_holdout_development_v1 import atomic_json,read_json,sha256
from build_station_holdout_pilot_bundle_v1 import BOOTSTRAP as ORIGINAL_BOOTSTRAP

BUNDLE_REL='dist/CEVRE_PRO_interpolation_anchor_pilot_v1.pyz'
RELEASE_REL='dist/interpolation_anchor_pilot_v1_release.json'
REFERENCE_REL='configs/modeling/station_holdout_pilot_protocol_v1.json'
DRAFT_REL='configs/modeling/interpolation_anchor_residual_development_draft_v1.json'
TRAIN_REPORT='data/interim/modeling/reports/station_holdout_pilot_training_v1/report.json'
SCORES='data/interim/modeling/reports/station_holdout_pilot_scores_v1'
CODE=('interpolation_anchor_reference_v1.py','interpolation_anchored_models_v1.py',
      'interpolation_anchor_pilot_contract_v1.py','interpolation_anchor_runtime_checks_v1.py',
      'train_interpolation_anchor_pilot_v1.py','build_interpolation_anchor_pilot_bundle_v1.py')
EVIDENCE={'score_report_sha256':'report.json',
          'independent_aggregate_audit_sha256':'archive_validation.json',
          'independent_interpolation_audit_sha256':'independent_interpolation_audit.json',
          'train_boundary_feasibility_sha256':'train_boundary_feasibility.json'}

def bootstrap():
    text=ORIGINAL_BOOTSTRAP
    text=text.replace('from train_station_holdout_pilot_v1 import run','from train_interpolation_anchor_pilot_v1 import run')
    text=text.replace('CEVRE_PRO_pilot_v1_','CEVRE_PRO_anchor_pilot_v1_')
    text=text.replace('pilot_bundle_v1','interpolation_anchor_bundle_v1')
    text=text.replace('pilot package','interpolation anchor package')
    text=text.replace('pilot payload','interpolation anchor payload')
    text=text.replace('Pilot payload','Interpolation anchor payload')
    return text

def run(root):
    root=Path(root).resolve()
    if sha256(root/REFERENCE_REL)!='cac43fb6441503043c0a92bbe53dde7c0a5cdfd9607bc02efa29983d0b84d377':
        raise ValueError('Absolute pilot protocol changed')
    if sha256(root/DRAFT_REL)!='ce1300c0be03839ebb9b86453b2c049c39a0a3cfd80199f7b9c5dbfd05aa59a8':
        raise ValueError('Reviewed residual development draft changed')
    if sha256(root/TRAIN_REPORT)!='9b78471c212527a9cece5d30fb96cf7ca3a047263419465f694bc6ed8d0df680':
        raise ValueError('Completed reference training report changed')
    reference=read_json(root/REFERENCE_REL);draft=read_json(root/DRAFT_REL)
    for relative,expected in {**reference['frozen_dependency_sha256'],**reference['payload_dependency_sha256']}.items():
        if sha256(root/relative)!=expected:raise ValueError('Old frozen bytes changed: '+relative)
    for key,name in EVIDENCE.items():
        if sha256(root/SCORES/name)!=draft['evidence'][key]:raise ValueError('Score/feasibility evidence changed: '+name)
    if sha256(root/SCORES/'results.zip')!=draft['evidence']['score_zip_sha256']:raise ValueError('Reviewed score archive changed')
    train=read_json(root/TRAIN_REPORT)
    files=set(reference['payload_dependency_sha256'])|{REFERENCE_REL,DRAFT_REL,TRAIN_REPORT}
    files.update(f'{SCORES}/{name}' for name in EVIDENCE.values())
    files.update(f'src/modeling/{name}' for name in CODE)
    for name in files:
        if name.endswith('.py'):ast.parse((root/name).read_text(encoding='utf-8'),filename=name)
    protocol=copy.deepcopy(reference)
    protocol.update({
        'protocol_id':'interpolation_anchor_pilot_v1','status':'frozen_for_pilot_training_only',
        'purpose':'Exploratory visible interpolation anchor plus residual native-v and matched residual point TCN; not a final hybrid or final model.',
        'reference_protocol_sha256':sha256(root/REFERENCE_REL),
        'reference_training_report':TRAIN_REPORT,'reference_training_report_sha256':sha256(root/TRAIN_REPORT),
        'reviewed_draft_sha256':sha256(root/DRAFT_REL),'evidence_sha256':draft['evidence'],
        'candidate_models':list(MODELS),'semantic_model_ids':MODEL_IDS,
        'anchor_policy':ANCHOR_POLICY,'anchor_policy_sha256':ANCHOR_POLICY_SHA256,
        'native_coordinates':'r0 = target_absolute_scaled - visible_anchor_scaled = (target_raw-anchor_raw)/fold_FIT_IQR',
        'native_diffusion_target':'v = sqrt(alpha_bar)*epsilon - sqrt(1-alpha_bar)*r0; q_t and DDPM reverse state are residuals',
        'native_point_target':'residual r0; absolute output = native point residual + visible anchor; balanced Huber delta=1 on absolute output versus scaled target',
        'public_prediction_coordinates':'absolute_scaled=anchor_scaled+native_residual; physical=center+scale*absolute_scaled; center once',
        'inference_api':'sample and point forward return absolute scaled predictions; diffusion forward/native/x0 methods describe residual state only. No target argument to sampling or anchor.',
        'numerical_anchor_precision':'float32 scaled model inputs; mathematically linear but may differ by float32 rounding from archived float64 raw interpolation. Do not claim exact raw-byte parity.',
        'initialization':'Fresh random weights using original per-fold seed; initial tensors match respective original v/TCN fingerprint, but semantics/checkpoint contract differ. No old learned weights loaded.',
        'hybrid_or_gating_rule':'fixed visible linear anchor; missing either boundary -> fold FIT median; no learned mixing/gating/calibration',
        'training_command_scope':'TRAIN role, five disjoint development FIT folds, two new residual models; no inference or heldout target scoring',
        'evaluation_reuse_disclosure':'These same 630 TRAIN internal-heldout masks were already scored and inspected. This experiment is adaptive exploratory development, not untouched confirmation or final test.',
        'new_candidate_quality_evaluated':False,'new_training_started_at_release':False,
        'runtime_gate':'Mandatory synthetic GPU visible-anchor/poisoning/native-v/residual sampler/point-gradient/physical-decode tests before real optimizer steps. AdamW serialization also checked on a synthetic CPU Linear (3 steps); not real-data training.',
        'local_gpu_training_executed':False})
    protocol['training']['planned_total_retained_optimizer_steps']=20000
    protocol['diffusion']['native_targets']=['v=a*epsilon-b*r0']
    protocol['diffusion']['loss']='masked residual native-v MSE: time -> available channel -> example -> batch'
    protocol['evaluation']['target_gate']='Later separate commands: verify all 10 new terminal checkpoints; persist/hash all 10 new fold/model prediction manifests for fixed 630 masks before opening any new heldout scoring views. Existing absolute/interpolation scores remain frozen references.'
    protocol['evaluation']['candidate_budget_extension']='No extension or checkpoint selection from new heldout outcomes; terminal step 2000 only.'
    protocol['evaluation']['sampling_seed_rule']=reference['evaluation']['sampling_seed_rule']+' New anchor_v reuses same per-example seed; no new epsilon candidate.'
    protocol['paired_initial_state_sha256']={
        f['fold_id']:{model:next(r['initial_state_sha256'] for r in train['records']
            if r['fold_id']==f['fold_id'] and r['model']==old)
            for model,old in (('anchor_v','v'),('anchor_tcn','deterministic_tcn'))}
        for f in protocol['folds']}
    boundary=read_json(root/SCORES/'train_boundary_feasibility.json')
    protocol['expected_anchor_usage']={}
    for entry in boundary['paired_fit_schedules']:
        counts=entry['target_channel_draw_boundary_counts'];both=counts.get('both',0);total=sum(counts.values())
        protocol['expected_anchor_usage'][entry['fold_id']]={'target_channel_draws':total,
            'two_boundary_draws':both,'median_fallback_draws':total-both}
    protocol['payload_dependency_sha256']={p:sha256(root/p) for p in sorted(files)}
    atomic_json(root/PROTOCOL_REL,protocol)
    files.add(PROTOCOL_REL)
    manifest={'contract_id':'interpolation_anchor_pilot_bundle_v1','protocol_sha256':sha256(root/PROTOCOL_REL),
              'file_sha256':{p:sha256(root/p) for p in sorted(files)}}
    content={p:(root/p).read_bytes() for p in sorted(files)}
    content['payload_manifest.json']=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    content['__main__.py']=bootstrap().encode('utf-8')
    package=root/BUNDLE_REL;package.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name,data in content.items():
            entry=zipfile.ZipInfo(name,date_time=(2026,12,9,0,0,0));entry.compress_type=zipfile.ZIP_DEFLATED
            entry.external_attr=0o100644<<16;archive.writestr(entry,data)
    release={'status':'ready_interpolation_anchor_pilot_training_v1_gpu_execution_pending',
        'package':BUNDLE_REL,'package_sha256':sha256(package),'package_bytes':package.stat().st_size,
        'protocol':PROTOCOL_REL,'protocol_sha256':sha256(root/PROTOCOL_REL),'payload_file_count':len(files),
        'candidate_models':list(MODELS),'fold_count':5,'optimizer_steps_per_model_per_fold':2000,
        'planned_total_retained_optimizer_steps':20000,'evaluation_example_count':630,
        'optimizer_steps_executed_locally':0,'training_complete':False,'candidate_quality_evaluated':False,
        'validation_used':False,'final_test_used':False}
    atomic_json(root/RELEASE_REL,release)
    print(json.dumps(release,indent=2))
    return release

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    run(parser.parse_args().root)
