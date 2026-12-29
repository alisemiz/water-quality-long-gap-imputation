"""Archive the completed30-model extension without accessing numeric targets."""
import argparse
import json
import math
import re
import zipfile
from collections import Counter
from pathlib import Path
from station_holdout_development_v1 import read_json, sha256, digest_json
from four_arch_training_contract_v1 import preflight, PROTOCOL_REL, MODELS
from train_four_arch_extension_v1 import OUTPUTS
from audit_hybrid_inner_development_archive_v1 import encoded, digest

REPORT_REL = 'data/interim/modeling/reports/four_arch_extension_training_v1'


def validate(root, source):
    root, source = Path(root), Path(source); p, scopes = preflight(root, root)
    release = read_json(root / 'dist/four_arch_extension_training_v1_release.json')
    if sha256(root / release['package']) != release['package_sha256'] or sha256(root / PROTOCOL_REL) != release['protocol_sha256']:
        raise ValueError('Frozen training release changed')
    with zipfile.ZipFile(root / release['package']) as z:
        raw = z.read('payload_manifest.json'); manifest = json.loads(raw)
        for name, h in manifest['file_sha256'].items():
            if sha256(root / name) != h or digest(z.read(name)) != h: raise ValueError('Frozen payload changed')
    with zipfile.ZipFile(source) as z:
        files = ('report.json', *OUTPUTS)
        if len(z.namelist()) != 5 or set(z.namelist()) != set(files) or any(a.file_size > 2_000_000 for a in z.infolist()) or z.testzip() is not None:
            raise ValueError('Unexpected training ZIP members/CRC/size')
        assets = {n: z.read(n) for n in files}
    report, identity = json.loads(assets['report.json']), json.loads(assets['identity.json']); env = identity['environment']
    if not env['python'].startswith('3.13.') or env['numpy'] != '2.1.3' or env['torch'].split('+')[0] != '2.11.0' or env['gpu_name'] != 'Tesla T4' or env['cuda'] != '13.0':
        raise ValueError('Training environment differs')
    expected_identity = {'contract_id': 'four_arch_extension_training_run_v1', 'protocol_sha256': sha256(root / PROTOCOL_REL),
        'payload_manifest_sha256': digest(raw), 'environment': env}
    if identity != expected_identity or assets['identity.json'] != encoded(identity) or assets['protocol.json'] != (root / PROTOCOL_REL).read_bytes():
        raise ValueError('Training identity/protocol does not reconstruct')
    flags = {'status': 'completed_four_arch_extension_training_v1', 'identity_sha256': digest(assets['identity.json']),
        'protocol_sha256': sha256(root / PROTOCOL_REL), 'environment': env, 'completed_model_count': 30, 'fit3_model_count': 20,
        'fit4_model_count': 10, 'optimizer_steps_per_model': 2000, 'total_retained_optimizer_steps': 60000,
        'four_distinct_families_planned': p['four_distinct_families'], 'new_architectures_trained': list(MODELS),
        'heldout_targets_accessed': False, 'heldout_inference_performed': False, 'hybrid_weights_fitted': False,
        'final_full_training_completed': False, 'validation_used': False, 'final_test_used': False}
    if any(report.get(k) != v for k, v in flags.items()): raise ValueError('Completed training scope differs')
    if [a['path'] for a in report['output_artifacts']] != list(OUTPUTS) or any(digest(assets[a['path']]) != a['sha256'] for a in report['output_artifacts']):
        raise ValueError('Output hashes differ')
    run = '/content/drive/MyDrive/CEVRE_PRO_COLAB_RUNS/four_arch_extension_training_v1_' + report['protocol_sha256'][:12]
    if report['report'] != run + '/report.json' or report['results_archive'] != run + '/results.zip': raise ValueError('Training path differs')
    expected_keys = [(e['scope_id'], m) for e in p['scopes'] for m in MODELS]
    if [(r['scope_id'], r['model']) for r in report['records']] != expected_keys: raise ValueError('Model grid/order differs')
    maximum_seconds = 0.; maximum_memory = 0; totals = Counter()
    for r in report['records']:
        entry = next(e for e in p['scopes'] if e['scope_id'] == r['scope_id']); view = scopes[r['scope_id']]
        batches = read_json(root / entry['schedule'])['batches']
        if (r['scope_kind'] != entry['kind'] or r['step'] != 2000 or r['excluded_target_views'] != 0
            or type(r['resumed_from_step']) is not int or r['resumed_from_step'] not in range(0, 2001, 250)):
            raise ValueError('Checkpoint step/holdout scope differs')
        expected_counts = dict(Counter(e['station_id'] for b in batches for e in b['examples']))
        if r['seen_station_counts'] != expected_counts or set(expected_counts) - set(view.station_ids) or sum(expected_counts.values()) != 4000:
            raise ValueError('Training station exposure differs')
        for field in ('initial_state_sha256', 'model_state_sha256', 'checkpoint_sha256'):
            if not re.fullmatch('[a-f0-9]{64}', r[field]): raise ValueError('Invalid state/checkpoint digest')
        if r['checkpoint'] != run + f'/{r["scope_id"]}/{r["model"]}/checkpoint_0002000.pt': raise ValueError('Checkpoint path differs')
        if not math.isfinite(r['elapsed_training_seconds']) or r['elapsed_training_seconds'] <= 0: raise ValueError('Invalid training timing')
        totals[r['model']] += r['elapsed_training_seconds']
        if [x['step'] for x in r['loss_trace']] != list(range(50, 2001, 50)): raise ValueError('Training loss trace scope differs')
        for trace in r['loss_trace']:
            counts = Counter(b['window_family'] for b in batches[trace['step'] - 50:trace['step']])
            if set(trace['by_family']) != set(counts) or not all(math.isfinite(v) and v >= 0 for v in [trace['mean_training_huber'], *trace['by_family'].values()]):
                raise ValueError('Nonfinite/invalid training loss trace')
            weighted = math.fsum(counts[f] * trace['by_family'][f] for f in counts) / 50
            if not math.isclose(weighted, trace['mean_training_huber'], rel_tol=1e-12, abs_tol=1e-12): raise ValueError('Family loss weighting differs')
        if len(r['first_step_measurements']) != 3: raise ValueError('Missing first-three-step profiles')
        for pos, row in enumerate(r['first_step_measurements']):
            if row['step'] != pos + 1 or row['family'] != batches[pos]['window_family'] or not 0 < row['optimizer_inclusive_compute_seconds'] <= 5 or not 0 < row['peak_allocated_bytes'] <= 2147483648:
                raise ValueError('Training compute/memory gate differs')
            maximum_seconds = max(maximum_seconds, row['optimizer_inclusive_compute_seconds']); maximum_memory = max(maximum_memory, row['peak_allocated_bytes'])
    runtime = json.loads(assets['runtime_contracts.json']); lengths = sorted(set((37, *p['window_lengths'])))
    expected_runtime = {'status': 'passed_four_arch_new_experts_runtime_v1',
        'records': [{'model': m, 'length': n, 'parameter_count': 49680 if m == MODELS[0] else 97808,
            'shape_finite_backward_hidden_value_rejection_anchor_once': True} for m in MODELS for n in lengths],
        'linear_optimizer_resume_codec_passed': True, 'real_target_views': 0, 'real_optimizer_steps': 0}
    if runtime != expected_runtime: raise ValueError('Mandatory architecture runtime checks differ')
    access = json.loads(assets['target_access_summary.json'])
    expected_access = {'fit_target_requests_this_process': sum((2000 - r['resumed_from_step']) * 2 for r in report['records']),
        'selected_scope_source_index_sha256': {k: digest_json(list(v.source_indices)) for k, v in scopes.items()},
        'excluded_station_target_views': 0, 'heldout_inference_performed': False, 'validation_used': False, 'final_test_used': False}
    if access != expected_access: raise ValueError('Training target allowlist proof differs')
    result = {'status': 'passed_four_arch_training_archive_v1', 'source_zip_sha256': sha256(source),
        'report_sha256': digest(assets['report.json']), 'identity_sha256': digest(assets['identity.json']),
        'protocol_sha256': report['protocol_sha256'], 'output_hashes_verified': 4, 'terminal_model_records_verified': 30,
        'total_retained_optimizer_steps': 60000, 'training_loss_records_verified': 1200,
        'first_step_profiles_verified': 90, 'maximum_profile_seconds': maximum_seconds,
        'maximum_profile_allocated_bytes': maximum_memory, 'elapsed_training_seconds_by_architecture': dict(totals),
        'runtime_architecture_length_cases': 8, 'checkpoint_bytes_verified_locally': False,
        'heldout_quality_scored': False, 'local_target_views': 0, 'local_optimizer_steps': 0,
        'validation_used': False, 'final_test_used': False}
    return assets, result


def archive(root, source):
    assets, result = validate(root, source); folder = Path(root) / REPORT_REL; folder.mkdir(parents=True, exist_ok=True)
    outputs = {**assets, 'results.zip': Path(source).read_bytes(), 'archive_validation.json': encoded(result)}
    for name, raw in outputs.items():
        if (folder / name).exists() and (folder / name).read_bytes() != raw: raise ValueError('Existing training archive differs')
    for name, raw in outputs.items():
        if not (folder / name).exists(): (folder / name).write_bytes(raw)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('archive', type=Path)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2]); args = parser.parse_args()
    print(json.dumps(archive(args.root, args.archive), indent=2))
