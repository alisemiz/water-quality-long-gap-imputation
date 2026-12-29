"""Archive/verify the completed pilot report. Actual .pt bytes remain on Drive."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import math
import re
import zipfile
from collections import Counter
from pathlib import Path

from station_holdout_development_v1 import atomic_json, read_json, sha256
from interpolation_anchor_pilot_contract_v1 import MODELS, MODEL_IDS, PROTOCOL_REL
from interpolation_anchor_reference_v1 import ANCHOR_POLICY_SHA256

REPORT_REL = 'data/interim/modeling/reports/interpolation_anchor_pilot_training_v1'


def identity_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')


def validate(root, source):
    root, source = Path(root).resolve(), Path(source)
    report = read_json(source)
    protocol_path = root / PROTOCOL_REL
    protocol = read_json(protocol_path)
    release = read_json(root / 'dist/interpolation_anchor_pilot_v1_release.json')
    if sha256(root / release['package']) != release['package_sha256'] or sha256(protocol_path) != release['protocol_sha256']:
        raise ValueError('Pilot package/protocol changed')
    with zipfile.ZipFile(root / release['package']) as archive:
        manifest_raw = archive.read('payload_manifest.json')
        manifest = json.loads(manifest_raw)
        for name, expected in manifest['file_sha256'].items():
            if sha256(root / name) != expected or hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError('Pilot payload changed: ' + name)
    for name, expected in protocol['frozen_dependency_sha256'].items():
        if sha256(root / name) != expected: raise ValueError('Frozen source changed: ' + name)
    identity = {'contract_id':'interpolation_anchor_pilot_run_v1','protocol_sha256':sha256(protocol_path),
        'payload_manifest_sha256':hashlib.sha256(manifest_raw).hexdigest(),'environment':report['environment'],
        'anchor_policy_sha256':ANCHOR_POLICY_SHA256,
        'reference_protocol_sha256':protocol['reference_protocol_sha256']}
    identity_sha = hashlib.sha256(identity_bytes(identity)).hexdigest()
    expected = {'status':'completed_interpolation_anchor_pilot_training_v1','identity_sha256':identity_sha,
        'protocol_sha256':sha256(protocol_path),'completed_model_count':10,'optimizer_steps_per_model_per_fold':2000,
        'total_retained_optimizer_steps':20000,'checkpoint_codec_smoke_passed':True,'old_checkpoint_loaded':False,
        'heldout_targets_accessed':False,'validation_used':False,'final_test_used':False,
        'candidate_quality_evaluated':False,'final_model_selected':False,
        'anchor_policy_sha256':ANCHOR_POLICY_SHA256,'reference_protocol_sha256':protocol['reference_protocol_sha256'],
        'synthetic_cpu_codec_optimizer_steps':3}
    for name, value in expected.items():
        if report.get(name) != value: raise ValueError('Completed training report gate differs: ' + name)
    runtime=report.get('runtime_contracts',{})
    tree=ast.parse((root/'src/modeling/interpolation_anchor_runtime_checks_v1.py').read_text(encoding='utf-8'))
    calls=sorted((n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='ok'),key=lambda n:n.lineno)
    check_names=[n.args[0].value for n in calls]
    expected_runtime={'status':'passed_interpolation_anchor_runtime_contracts_v1','checks':check_names,
        'synthetic_cases_only':True,'real_data_optimizer_steps':0,'synthetic_model_optimizer_steps':0,
        'device':'cuda:0','torch':report['environment']['torch'],'validation_used':False,'final_test_used':False}
    if runtime!=expected_runtime or len(check_names)!=9:raise ValueError('Mandatory GPU residual/anchor runtime contract report differs')
    environment = report['environment']
    if not environment['python'].startswith('3.13.') or environment['numpy']!='2.1.3' or environment['torch'].split('+')[0]!='2.11.0' or environment['gpu_name']!='Tesla T4':
        raise ValueError('Training environment differs')
    run_name = 'interpolation_anchor_pilot_v1_' + sha256(protocol_path)[:12]
    run_path = '/content/drive/MyDrive/CEVRE_PRO_COLAB_RUNS/' + run_name
    if report.get('report') != run_path + '/report.json': raise ValueError('Training run path differs')
    records = report['records']
    if len(records)!=10 or len({(r['fold_id'],r['model']) for r in records})!=10:
        raise ValueError('Need ten distinct terminal model records')
    summaries = []
    for fold in protocol['folds']:
        schedule = read_json(root / fold['fit_schedule'])['batches']
        counts = dict(Counter(e['station_id'] for batch in schedule for e in batch['examples']))
        if sha256(root / fold['fit_schedule']) != fold['fit_schedule_sha256']: raise ValueError('Fit schedule changed')
        for kind in MODELS:
            found = [r for r in records if r['fold_id']==fold['fold_id'] and r['model']==kind]
            if len(found)!=1: raise ValueError('Missing fold/model terminal record')
            item = found[0]
            required = {'status':'completed_fixed_budget_fit_only','optimizer_steps':2000,
                'fit_station_ids_seen':sorted(fold['fold_identity']['fit_station_ids']),
                'seen_station_counts':counts,'heldout_targets_accessed':False,
                'checkpoint':f"{run_path}/{fold['fold_id']}/{kind}/checkpoint_0002000.pt",
                'anchor_usage':protocol['expected_anchor_usage'][fold['fold_id']],
                'semantic_model_id':MODEL_IDS[kind],'anchor_policy_sha256':ANCHOR_POLICY_SHA256,
                'initial_state_sha256':protocol['paired_initial_state_sha256'][fold['fold_id']][kind]}
            for name,value in required.items():
                if item.get(name)!=value: raise ValueError('Terminal record differs: ' + name)
            if type(item['resumed_from_step']) is not int or not 0<=item['resumed_from_step']<=2000:
                raise ValueError('Invalid resume step')
            for key in ('checkpoint_sha256','initial_state_sha256','model_state_sha256'):
                if not re.fullmatch('[0-9a-f]{64}',item[key]): raise ValueError('Invalid recorded SHA256')
            if item['initial_state_sha256']==item['model_state_sha256']: raise ValueError('Terminal model state did not change')
            if not math.isfinite(item['elapsed_training_seconds']) or item['elapsed_training_seconds']<=0:
                raise ValueError('Invalid elapsed training time')
            measurements = item['first_step_measurements']
            if len(measurements)!=3: raise ValueError('Missing optimizer-inclusive first-three measurements')
            for index, measurement in enumerate(measurements):
                if measurement['step']!=index+1 or measurement['family']!=schedule[index]['window_family']:
                    raise ValueError('First-three families/steps differ from schedule')
                if not 0<measurement['peak_allocated_bytes']<=protocol['training']['technical_stop_peak_allocated_bytes']:
                    raise ValueError('Measured memory exceeds gate')
                if not math.isfinite(measurement['optimizer_inclusive_compute_seconds']) or measurement['optimizer_inclusive_compute_seconds']<=0 or measurement['optimizer_state_tensor_bytes']<=0:
                    raise ValueError('Invalid optimizer measurement')
            trace = item['loss_trace']
            if [r['step'] for r in trace]!=list(range(100,2001,100)): raise ValueError('Loss trace budget differs')
            for point in trace:
                values = point['native_training_loss_by_family']
                if set(values)!= {'short','medium','long'} or point['losses_across_objectives_comparable'] is not False:
                    raise ValueError('Loss trace family/objective contract differs')
                if not all(math.isfinite(v) and v>=0 for v in [point['mean_native_training_loss'],*values.values()]):
                    raise ValueError('Nonfinite/negative training loss')
                family_counts = Counter(b['window_family'] for b in schedule[point['step']-100:point['step']])
                mean = sum(values[f]*n for f,n in family_counts.items())/100
                if not math.isclose(mean,point['mean_native_training_loss'],rel_tol=1e-10,abs_tol=1e-10):
                    raise ValueError('Training loss family means do not reconstruct overall mean')
            summaries.append({'fold_id':fold['fold_id'],'model':kind,'optimizer_steps':2000,
                'resumed_from_step':item['resumed_from_step'],'checkpoint_sha256':item['checkpoint_sha256'],
                'model_state_sha256':item['model_state_sha256'],'initial_state_sha256':item['initial_state_sha256'],
                'elapsed_training_seconds':item['elapsed_training_seconds'],
                'terminal_native_train_loss':trace[-1]['mean_native_training_loss'],
                'maximum_logged_native_train_loss':max(t['mean_native_training_loss'] for t in trace),
                'native_losses_used_to_rank_models':False,'anchor_usage':item['anchor_usage'],
                'semantic_model_id':item['semantic_model_id']})
    result = {'status':'passed_completed_interpolation_anchor_training_report_v1','report_sha256':sha256(source),
        'reconstructed_identity_sha256':identity_sha,'protocol_sha256':sha256(protocol_path),
        'training_run_name':run_name,'record_count':10,'retained_optimizer_steps':20000,
        'summed_recorded_training_seconds':sum(r['elapsed_training_seconds'] for r in records),
        'max_first_three_step_allocated_mib':max(m['peak_allocated_bytes'] for r in records for m in r['first_step_measurements'])/2**20,
        'all_station_exposures_match_fixed_fit_schedules':True,'all_recorded_losses_finite':True,
        'frozen_dependency_byte_checks':len(protocol['frozen_dependency_sha256']),
        'terminal_checkpoint_bytes_verified_locally':False,'terminal_checkpoint_byte_checks_required_in_generation':10,
        'mandatory_gpu_runtime_contracts_reported_passed':True,
        'all_anchor_usage_counts_match_frozen_eligibility_audit':True,
        'anchor_policy_sha256':ANCHOR_POLICY_SHA256,
        'records':summaries,'candidate_quality_evaluated':False,'heldout_targets_accessed':False,
        'validation_used':False,'final_test_used':False}
    return identity,result


def ingest(root,source):
    identity,result=validate(root,source)
    folder=Path(root)/REPORT_REL
    folder.mkdir(parents=True,exist_ok=True)
    target=folder/'report.json'
    if target.exists() and sha256(target)!=result['report_sha256']: raise ValueError('Another training report is already archived')
    target.write_bytes(Path(source).read_bytes())
    (folder/'identity.json').write_bytes(identity_bytes(identity))
    atomic_json(folder/'validation.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    args=parser.parse_args()
    result=ingest(args.root,args.report)
    print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))
