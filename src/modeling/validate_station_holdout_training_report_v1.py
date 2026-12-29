"""Archive/verify the completed pilot report. Actual .pt bytes remain on Drive."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import re
import zipfile
from collections import Counter
from pathlib import Path

from station_holdout_development_v1 import atomic_json, read_json, sha256
from station_holdout_pilot_contract_v1 import MODELS, PROTOCOL_REL

REPORT_REL = 'data/interim/modeling/reports/station_holdout_pilot_training_v1'


def identity_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')


def validate(root, source):
    root, source = Path(root).resolve(), Path(source)
    report = read_json(source)
    protocol_path = root / PROTOCOL_REL
    protocol = read_json(protocol_path)
    release = read_json(root / 'dist/station_holdout_pilot_v1_release.json')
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
    identity = {'contract_id':'station_holdout_pilot_run_v1','protocol_sha256':sha256(protocol_path),
        'payload_manifest_sha256':hashlib.sha256(manifest_raw).hexdigest(),'environment':report['environment'],
        'profile_report_sha256':protocol['verified_profile_report_sha256']}
    identity_sha = hashlib.sha256(identity_bytes(identity)).hexdigest()
    expected = {'status':'completed_station_holdout_pilot_training_v1','identity_sha256':identity_sha,
        'protocol_sha256':sha256(protocol_path),'completed_model_count':15,'optimizer_steps_per_model_per_fold':2000,
        'total_retained_optimizer_steps':30000,'checkpoint_codec_smoke_passed':True,'old_checkpoint_loaded':False,
        'heldout_targets_accessed':False,'validation_used':False,'final_test_used':False,
        'candidate_quality_evaluated':False,'final_model_selected':False}
    for name, value in expected.items():
        if report.get(name) != value: raise ValueError('Completed training report gate differs: ' + name)
    environment = report['environment']
    if not environment['python'].startswith('3.13.') or environment['numpy']!='2.1.3' or environment['torch'].split('+')[0]!='2.11.0' or environment['gpu_name']!='Tesla T4':
        raise ValueError('Training environment differs')
    run_name = 'station_holdout_pilot_v1_' + sha256(protocol_path)[:12]
    run_path = '/content/drive/MyDrive/CEVRE_PRO_COLAB_RUNS/' + run_name
    if report.get('report') != run_path + '/report.json': raise ValueError('Training run path differs')
    records = report['records']
    if len(records)!=15 or len({(r['fold_id'],r['model']) for r in records})!=15:
        raise ValueError('Need fifteen distinct terminal model records')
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
                'checkpoint':f"{run_path}/{fold['fold_id']}/{kind}/checkpoint_0002000.pt"}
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
                'native_losses_used_to_rank_models':False})
        pair = [r for r in records if r['fold_id']==fold['fold_id'] and r['model'] in ('epsilon','v')]
        if pair[0]['initial_state_sha256']!=pair[1]['initial_state_sha256']:
            raise ValueError('Epsilon/v starting weights differ within fold')
    result = {'status':'passed_completed_pilot_training_report_v1','report_sha256':sha256(source),
        'reconstructed_identity_sha256':identity_sha,'protocol_sha256':sha256(protocol_path),
        'training_run_name':run_name,'record_count':15,'retained_optimizer_steps':30000,
        'summed_recorded_training_seconds':sum(r['elapsed_training_seconds'] for r in records),
        'max_first_three_step_allocated_mib':max(m['peak_allocated_bytes'] for r in records for m in r['first_step_measurements'])/2**20,
        'all_station_exposures_match_fixed_fit_schedules':True,'all_recorded_losses_finite':True,
        'frozen_dependency_byte_checks':len(protocol['frozen_dependency_sha256']),
        'terminal_checkpoint_bytes_verified_locally':False,'terminal_checkpoint_byte_checks_required_in_generation':15,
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
