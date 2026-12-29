"""Freeze the bounded pilot protocol/schedules and create one Colab upload."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import zipfile
from pathlib import Path

from station_holdout_development_v1 import (
    PLAN_REL, DevelopmentView, FoldSpec, atomic_json, balanced_fit_schedule,
    read_json, schedule_manifest, sha256,
)
from station_holdout_pilot_contract_v1 import ARTIFACT_REL, PROTOCOL_REL, evaluation_selection, metadata_train

REPORT_REL = 'data/interim/modeling/reports/station_holdout_candidate_profile_v1'
BUNDLE_REL = 'dist/CEVRE_PRO_station_holdout_pilot_v1.pyz'
CODE = ('station_holdout_development_v1.py', 'station_holdout_pilot_contract_v1.py',
    'diffusion_parameterization_math_v1.py', 'multistation_parameterized_diffusion_v1.py',
    'profile_station_holdout_candidates_v1.py', 'train_station_holdout_pilot_v1.py',
    'build_station_holdout_pilot_bundle_v1.py', 'validate_station_holdout_profile_report_v1.py')

BOOTSTRAP = r'''"""CEVRE_PRO frozen pilot: new payload only; original project files stay unchanged."""
import argparse,hashlib,json,sys,tempfile,zipfile
from pathlib import Path,PurePosixPath
def digest(data): return hashlib.sha256(data).hexdigest()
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
    raw=archive.read('payload_manifest.json')
    manifest=json.loads(raw)
    files=manifest['file_sha256']
    if len(names)!=len(set(names)) or set(names)!=set(files)|{'payload_manifest.json','__main__.py'}:
        raise ValueError('Unexpected or duplicate pilot package member')
    for name,expected in files.items():
        relative=PurePosixPath(name)
        if relative.is_absolute() or '..' in relative.parts or not relative.parts or ':' in relative.parts[0] or '\\' in name:
            raise ValueError('Unsafe payload path')
        if digest(archive.read(name))!=expected: raise ValueError('Pilot payload bytes changed: '+name)
    if args.inspect:
        print(json.dumps({'status':'verified_pilot_bundle_v1','payload_file_count':len(files),'protocol_sha256':manifest['protocol_sha256']},indent=2))
        sys.exit(0)
    if not args.verify_extract and (args.root is None or args.output_dir is None):
        parser.error('--root and --output-dir are required')
    payload=Path(tempfile.gettempdir())/('CEVRE_PRO_pilot_v1_'+digest(raw)[:16])
    payload.mkdir(parents=True,exist_ok=True)
    for name,expected in {**files,'payload_manifest.json':digest(raw)}.items():
        path=payload.joinpath(*PurePosixPath(name).parts)
        if path.exists():
            if digest(path.read_bytes())!=expected: raise ValueError('Existing pilot payload differs: '+name)
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(archive.read(name))
if args.verify_extract:
    print(json.dumps({'status':'verified_extracted_pilot_bundle_v1','payload_root':str(payload)},indent=2))
    sys.exit(0)
sys.path.insert(0,str(args.root.resolve()/'src/modeling'))
sys.path.insert(0,str(payload/'src/modeling'))
from train_station_holdout_pilot_v1 import run
report=run(args.root,payload,args.output_dir,preflight_only=args.preflight_only)
fields=('status','completed_model_count','optimizer_steps_per_model_per_fold','total_retained_optimizer_steps',
        'optimizer_steps_executed','heldout_targets_accessed','validation_used','final_test_used','report')
print(json.dumps({k:report[k] for k in fields if k in report},indent=2))
'''


def run(root):
    root = Path(root).resolve()
    from validate_station_holdout_profile_report_v1 import validate
    _, validation = validate(root, root / REPORT_REL / 'report.json')
    stored = read_json(root / REPORT_REL / 'validation.json')
    if validation != stored: raise ValueError('Verified GPU profile archive changed')
    base = metadata_train(root)
    prep_rel = 'data/interim/modeling/development_v1'
    prep = read_json(root / prep_rel / 'preparation_report.json')
    folds, artifacts = [], []
    for number, item in enumerate(prep['folds']):
        spec = FoldSpec.from_plan(root, base, item['fold_id'])
        fit, held = DevelopmentView(base, spec, 'fit'), DevelopmentView(base, spec, 'heldout')
        relative = f'{ARTIFACT_REL}/{spec.fold_id}'
        schedule_seed = 20261230 + number
        schedule = schedule_manifest(fit, balanced_fit_schedule(fit, batch_size=2, num_batches=2000, seed=schedule_seed),
                                     batch_size=2, seed=schedule_seed)
        schedule_path = relative + '/fit_schedule.json'
        selection_path = relative + '/evaluation_selection.json'
        atomic_json(root / schedule_path, schedule)
        selected = evaluation_selection(held, seed=20261211, masks_per_stratum=2)
        atomic_json(root / selection_path, selected)
        scaler_path = f"{prep_rel}/{spec.fold_id}/scaler_candidates.json"
        if sha256(root / scaler_path) != item['scaler_report_sha256']: raise ValueError('Prepared scaler changed')
        folds.append({'fold_id': spec.fold_id, 'fold_identity': spec.identity(),
            'initialization_seed': 20261210 + number, 'noise_seed': 20261220 + number, 'schedule_seed': schedule_seed,
            'fit_schedule': schedule_path, 'fit_schedule_sha256': sha256(root / schedule_path),
            'evaluation_selection': selection_path, 'evaluation_selection_sha256': sha256(root / selection_path),
            'evaluation_example_count': selected['example_count'], 'evaluation_stratum_count': selected['stratum_count'],
            'scaler_report': scaler_path, 'scaler_report_sha256': sha256(root / scaler_path),
            'metric_normalizer_iqr_by_channel': item['metric_normalizer_iqr_by_channel']})
        artifacts.extend([schedule_path, selection_path, scaler_path])
    files = {PLAN_REL, f'{REPORT_REL}/report.json', f'{REPORT_REL}/identity.json', f'{REPORT_REL}/validation.json',
        *(f'src/modeling/{name}' for name in CODE), *artifacts}
    for name in files:
        if name.endswith('.py'): ast.parse((root / name).read_text(encoding='utf-8'), filename=name)
    protocol = {'protocol_id': 'station_holdout_pilot_v1', 'status': 'frozen_for_pilot_training_only',
        'purpose': 'Bounded exploratory epsilon/v objective pilot with fresh fold weights and matched deterministic TCN; not final model selection.',
        'verified_profile_report_sha256': validation['report_sha256'],
        'verified_profile_identity_sha256': validation['reconstructed_identity_sha256'],
        'frozen_dependency_sha256': read_json(root / prep_rel / 'identity.json')['frozen_file_sha256'],
        'payload_dependency_sha256': {p: sha256(root / p) for p in sorted(files)},
        'source_role': 'train', 'folds': folds, 'candidate_models': ['epsilon', 'v', 'deterministic_tcn'],
        'scaler_candidate': 'robust_iqr_global_pooled', 'scaler_scope': 'fresh parameters from unique eligible observations in the four FIT stations of each fold',
        'scaler_final_for_project': False, 'clipping': False, 'hybrid_or_gating_rule': None,
        'initialization': 'Fresh random weights for each fold; paired epsilon/v identical initial state; old all-five-station weights prohibited, including warm-start.',
        'backbone': {'base_channels':32,'groups':8,'dilations':[1,2,4,8,16,32,64,128,256,512],
            'condition_planes':25,'diffusion_timestep_embedding_dim':128},
        'diffusion': {'steps':50,'beta_schedule':'quadratic','beta_start':0.0001,'beta_end':0.5,
            'native_targets':['epsilon','v=a*epsilon-b*x0'],'loss':'masked native MSE: time -> available channel -> example -> batch',
            'v_changes_implicit_snr_weighting':True},
        'deterministic_loss': 'masked balanced Huber, delta=1.0; backbone matched, parameter count is smaller than diffusion',
        'training': {'optimizer_steps_per_model_per_fold':2000,'planned_total_retained_optimizer_steps':30000,
            'batch_size':2,'optimizer':'AdamW','learning_rate':0.001,'weight_decay':0.0001,'betas':[0.9,0.999],
            'epsilon':1e-8,'foreach':False,'gradient_clip_global_norm':1.0,'dtype':'float32','amp':False,'tf32':False,
            'cudnn_deterministic':True,'cudnn_benchmark':False,'checkpoint_interval':250,'log_interval':100,
            'technical_stop_peak_allocated_bytes':2147483648,
            'technical_stop_rule':'Nonfinite loss/gradient/state, allocation above cap, source/protocol/checkpoint mismatch or OOM: stop, no automatic batch/seed/budget change.',
            'first_three_optimizer_steps':'Counted within fixed 2000; all three families, measure optimizer-inclusive compute and AdamW state memory.',
            'checkpoint_selection':'Terminal optimizer step 2000 only; no best-loss selection, early stopping, validation tuning or heldout-dependent extension.',
            'resume':'Same fold/model/protocol/schedule/scaler/environment and committed checkpoint SHA only; restore optimizer, torch/CUDA/noise RNG, counts and pending loss records. Uncommitted work may be recomputed.'},
        'evaluation': {'phase':'later separate target-free prediction then scoring command; this training package does neither',
            'selection_seed':20261211,'selection':'At most 2 unique masks per supported family/pattern/duration; lowest SHA256(pilot_eval_v1|seed|fold|example_id); metadata only.',
            'selected_example_count':sum(f['evaluation_example_count'] for f in folds),
            'diffusion_draws_per_example':100,'reverse_steps':50,'sample_chunk_size':8,'inference_batch_size':1,
            'sampling_seed_rule':'First 8 SHA256 bytes of UTF-8 pilot_sample_v1|20261212|fold_id|example_id, big-endian modulo 2**63; same seed for epsilon and v.',
            'quantiles':[0.05,0.25,0.5,0.75,0.95],'quantile_method':'linear (n-1)*p, after inverse transform to physical units',
            'target_gate':'All 15 terminal checkpoints verified and all epsilon/v/TCN predictions for all fixed fold subsets persisted and hashed before any heldout scoring view. No train-only generation target values in model condition.',
            'point_metric':'MAE at deterministic point or diffusion q50, normalized by that fold FIT raw-channel IQR.',
            'wis':'K=2: (0.5*abs(y-q50) + 0.25*IS_alpha=.5 + 0.05*IS_alpha=.1)/2.5, divided by fold FIT raw-channel IQR.',
            'interval_score':'IS_alpha=(upper-lower)+2/alpha*(lower-y) if below, +2/alpha*(y-upper) if above; otherwise width.',
            'coverage':'Inclusive central 50% and 90% intervals; mean over target cells then task/channel strata.',
            'aggregation':'First mean target-cell scores within each example/channel; equal examples within family/pattern/duration/channel strata; equal 108 supported strata per core fold; equal four core station folds. Bad River separate supplemental partial-channel.',
            'bias':'Mean signed (prediction-target)/fold FIT channel IQR, same hierarchy; long temperature and DO reported separately.',
            'interpolation':'Retrospective linear interpolation using two eligible visible same-channel boundaries inside input window; if either absent, mark unavailable without median/single-side substitution. Common-support contrasts additionally reported, denominator explicit.',
            'uncertainty':'Descriptive pilot; no row-level independence assumption, no bootstrap/CI without separately frozen overlap clustering and more station support.',
            'selection_rule':'No automatic winner, hybrid weights, final scaler, calibration or final-test freeze from this small single-seed pilot. Review complete five-fold point/WIS/coverage/bias tables before preregistering any next experiment; terminal checkpoints only.',
            'candidate_budget_extension':'Never extend this run based on heldout outcomes; a later exploratory experiment requires a new version and disclosed reuse.'},
        'validation_used':False,'final_test_access_permitted':False,'final_model_decisions_frozen':False,
        'local_gpu_training_executed':False,'training_command_scope':'Train-only all five folds and three models; no inference/scoring'}
    atomic_json(root / PROTOCOL_REL, protocol)
    files.add(PROTOCOL_REL)
    manifest = {'contract_id':'station_holdout_pilot_bundle_v1','protocol_sha256':sha256(root / PROTOCOL_REL),
        'file_sha256':{p:sha256(root / p) for p in sorted(files)}}
    package = root / BUNDLE_REL
    package.parent.mkdir(parents=True,exist_ok=True)
    content={p:(root/p).read_bytes() for p in sorted(files)}
    content['payload_manifest.json']=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    content['__main__.py']=BOOTSTRAP.encode('utf-8')
    with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name,data in content.items():
            entry=zipfile.ZipInfo(name,date_time=(2026,12,7,0,0,0));entry.compress_type=zipfile.ZIP_DEFLATED
            entry.external_attr=0o100644<<16;archive.writestr(entry,data)
    release={'status':'ready_frozen_pilot_training_bundle_v1_gpu_training_pending','package':BUNDLE_REL,
        'package_sha256':sha256(package),'package_bytes':package.stat().st_size,'payload_file_count':len(files),
        'protocol':PROTOCOL_REL,'protocol_sha256':sha256(root/PROTOCOL_REL),
        'profile_report_sha256':validation['report_sha256'],'evaluation_example_count':protocol['evaluation']['selected_example_count'],
        'optimizer_steps_executed_locally':0,'planned_total_retained_optimizer_steps':30000,
        'training_complete':False,'validation_used':False,'final_test_used':False}
    atomic_json(root/'dist/station_holdout_pilot_v1_release.json',release)
    print(json.dumps(release,indent=2))
    return release


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    run(parser.parse_args().root)
