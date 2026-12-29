"""Validate final-budget training metadata; raw checkpoint tensors stay on Drive."""
import argparse
import json
import math
import zipfile
from collections import Counter
from pathlib import Path
from station_holdout_development_v1 import read_json, sha256
from four_arch_full_training_contract_v1 import PROTOCOL_REL, MODELS, preflight
from train_four_arch_full_v1 import OUTPUTS
from audit_hybrid_inner_development_archive_v1 import encoded, digest
from audit_four_arch_development_v1 import equal

REPORT_REL = 'data/interim/modeling/reports/four_arch_full_training_v1'


def validate(root, source):
    root, source = Path(root), Path(source); p, _, batches = preflight(root, root)
    release = read_json(root/'dist/four_arch_full_training_v1_release.json')
    if sha256(root/release['package']) != release['package_sha256']: raise ValueError('Published training package changed')
    with zipfile.ZipFile(root/release['package']) as z: payload_sha = digest(z.read('payload_manifest.json'))
    with zipfile.ZipFile(source) as z:
        if len(z.namelist()) != 6 or set(z.namelist()) != {'report.json', *OUTPUTS} or any(i.file_size > 1_000_000 for i in z.infolist()) or z.testzip(): raise ValueError('Training ZIP schema/size/CRC differs')
        assets = {n: z.read(n) for n in z.namelist()}
    d = {n: json.loads(raw) for n, raw in assets.items()}; r = d['report.json']; identity = d['identity.json']; env = identity['environment']
    if (not env['python'].startswith('3.13.') or env['numpy'] != '2.1.3' or env['torch'] != '2.11.0+cu130'
        or env['cuda'] != '13.0' or env['gpu_name'] != 'Tesla T4'): raise ValueError('Training environment differs')
    equal(identity, {'contract_id': 'four_arch_full_training_run_v1', 'protocol_sha256': sha256(root/PROTOCOL_REL), 'payload_manifest_sha256': payload_sha, 'environment': env})
    # The runner intentionally writes parsed immutable JSON, so Windows CRLF
    # source bytes become canonical LF output on Colab. Payload hash pins source.
    equal(d['protocol.json'], p); equal(d['fusion_transfer.json'], read_json(root/p['fusion_transfer']))
    if assets['protocol.json'] != encoded(p) or assets['fusion_transfer.json'] != encoded(d['fusion_transfer.json']): raise ValueError('Output JSON encoding differs')
    flags = dict(status='completed_four_arch_full_training_v1', identity_sha256=digest(assets['identity.json']), protocol_sha256=sha256(root/PROTOCOL_REL),
        environment=env, completed_model_count=4, optimizer_steps_per_model=20000, total_retained_optimizer_steps=80000,
        train_station_ids=p['train_station_ids'], scaler_report_sha256=p['scaler_report_sha256'], fusion_transfer_sha256=p['fusion_transfer_sha256'],
        development_report_sha256=p['development_report_sha256'], fresh_weights=True, terminal_checkpoints_only=True, final_full_training_completed=True,
        heldout_inference_performed=False, validation_used=False, final_test_used=False, final_test_access_permitted=False,
        final_freeze_manifest_created=False, calibration_transfer_requires_evaluation=True, improved_accuracy_demonstrated=False)
    equal(flags, {k: r.get(k) for k in flags})
    if [a['path'] for a in r['output_artifacts']] != list(OUTPUTS): raise ValueError('Output allowlist differs')
    for a in r['output_artifacts']:
        if digest(assets[a['path']]) != a['sha256']: raise ValueError('Training output hash differs')
    run = '/content/drive/MyDrive/CEVRE_PRO_COLAB_RUNS/four_arch_full_training_v1_'+r['protocol_sha256'][:12]
    if r['report'] != run+'/report.json' or r['results_archive'] != run+'/results.zip': raise ValueError('Run path differs')
    if [x['model'] for x in r['records']] != list(MODELS): raise ValueError('Missing/duplicate architecture')
    exposure = dict(Counter(e['station_id'] for b in batches for e in b['examples'])); loss_count = 0; seconds = 0.
    for record in r['records']:
        kind = record['model']
        if record['step'] != 20000 or record['fit_station_ids'] != p['train_station_ids'] or record['seen_station_counts'] != exposure: raise ValueError('Terminal steps/station exposure differs')
        if (record['checkpoint'] != run+f'/{kind}/checkpoint_0020000.pt' or type(record['resumed_from_step']) is not int
            or not 0 <= record['resumed_from_step'] <= 20000 or record['resumed_from_step']%250): raise ValueError('Checkpoint path/resume differs')
        for key in ('initial_state_sha256', 'model_state_sha256', 'checkpoint_sha256'):
            if len(record[key]) != 64 or any(c not in '0123456789abcdef' for c in record[key]): raise ValueError('Invalid checkpoint fingerprint')
        if record['initial_state_sha256'] == record['model_state_sha256']: raise ValueError('Model did not change')
        if [x['step'] for x in record['loss_trace']] != list(range(50,20001,50)): raise ValueError('Loss history incomplete')
        for trace in record['loss_trace']:
            counts = Counter(b['window_family'] for b in batches[trace['step']-50:trace['step']])
            if set(trace['by_family']) != set(counts) or trace['losses_across_objectives_comparable']: raise ValueError('Loss family/objective semantics differ')
            values = [trace['mean_native_training_loss'], *trace['by_family'].values()]
            if any(not math.isfinite(v) or v < 0 for v in values): raise ValueError('Invalid loss history')
            equal(math.fsum(counts[f]*trace['by_family'][f] for f in counts)/50, trace['mean_native_training_loss']); loss_count += 1
        if len(record['first_step_measurements']) != 3: raise ValueError('Missing profile')
        for i, profile in enumerate(record['first_step_measurements']):
            if profile['step'] != i+1 or profile['family'] != batches[i]['window_family'] or not 0 < profile['optimizer_inclusive_compute_seconds'] <= 5 or not 0 < profile['peak_allocated_bytes'] <= 2147483648: raise ValueError('Profile technical gate failed')
        if not math.isfinite(record['elapsed_training_seconds']) or record['elapsed_training_seconds'] <= 0: raise ValueError('Invalid elapsed time')
        seconds += record['elapsed_training_seconds']
    runtime = d['runtime_contracts.json']
    if runtime['status'] != 'passed_four_arch_full_runtime_v1' or runtime['real_target_views'] or runtime['real_optimizer_steps'] or not runtime['synthetic_reverse_rollout_test']: raise ValueError('GPU runtime gate failed')
    new = runtime['new_experts']
    if new['status'] != 'passed_four_arch_new_experts_runtime_v1' or new['real_target_views'] or new['real_optimizer_steps'] or not new['linear_optimizer_resume_codec_passed']: raise ValueError('New architecture gate failed')
    expected = {(kind, length) for kind in MODELS[2:] for length in (37,288,1344,2880)}
    if len(new['records']) != 8 or {(a['model'],a['length']) for a in new['records']} != expected or any(not a['shape_finite_backward_hidden_value_rejection_anchor_once'] or a['parameter_count'] != (49680 if a['model']=='anchor_bigru' else 97808) for a in new['records']): raise ValueError('New GPU checks incomplete')
    if len(runtime['tcn_diffusion']) != 8 or {(a['model'],a['length']) for a in runtime['tcn_diffusion']} != {(kind,length) for kind in MODELS[:2] for length in (37,288,1344,2880)} or any(not a['finite_backward_and_hidden_value_rejection'] for a in runtime['tcn_diffusion']): raise ValueError('TCN/diffusion checks incomplete')
    access = d['target_access_summary.json']; resumed = sum(a['resumed_from_step'] for a in r['records'])
    expected_requests = 2*(80000-resumed)
    if (access['expected_retained_target_exposures'] != 160000 or access['train_target_requests_this_process'] != expected_requests
        or access['train_station_ids'] != p['train_station_ids'] or not access['sampling_with_replacement']
        or access['all_49652_masks_exhaustively_visited_claimed'] or access['validation_used'] or access['final_test_used']): raise ValueError('Target exposure report differs')
    return assets, {'status':'passed_four_arch_full_training_archive_v1', 'source_zip_sha256':sha256(source),
        'report_sha256':digest(assets['report.json']), 'identity_sha256':r['identity_sha256'], 'protocol_sha256':r['protocol_sha256'],
        'output_hashes_verified':5, 'terminal_models':4, 'total_retained_optimizer_steps':80000, 'retained_target_exposures':160000,
        'loss_records_validated':loss_count, 'gpu_runtime_shape_checks':16, 'profile_records_validated':12,
        'elapsed_training_seconds_sum':seconds, 'local_raw_checkpoint_bytes_verified':False,
        'heldout_accuracy_measured':False, 'validation_used':False, 'final_test_used':False}


def archive(root, source):
    assets, result = validate(root, source); folder = Path(root)/REPORT_REL; folder.mkdir(parents=True,exist_ok=True)
    for n, raw in {**assets, 'results.zip':Path(source).read_bytes(), 'archive_validation.json':encoded(result)}.items():
        path = folder/n
        if path.exists() and path.read_bytes() != raw: raise ValueError('Existing training archive differs')
        if not path.exists(): path.write_bytes(raw)
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('archive',type=Path)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]); a=parser.parse_args()
    print(json.dumps(archive(a.root,a.archive),indent=2))
