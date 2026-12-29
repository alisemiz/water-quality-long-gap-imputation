"""Verify uploaded profile report lineage/structure without reading target values.

Recorded GPU assertions are checked for consistency, not independently replayed.
The nine GPU artifact files/draw tensor bytes are not included in report.json.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import statistics
import zipfile
from pathlib import Path

from station_holdout_development_v1 import atomic_json, digest_json, read_json, sha256

PROFILE_REL = 'configs/modeling/station_holdout_candidate_profile_v1.json'
REPORT_REL = 'data/interim/modeling/reports/station_holdout_candidate_profile_v1'


def validate(root, report_path):
    root, report_path = Path(root).resolve(), Path(report_path)
    report, protocol = read_json(report_path), read_json(root / PROFILE_REL)
    release = read_json(root / 'dist/station_holdout_profile_v1_release.json')
    package = root / release['package']
    if sha256(package) != release['package_sha256'] or sha256(root / PROFILE_REL) != release['protocol_sha256']:
        raise ValueError('Profile package/protocol differs from release')
    with zipfile.ZipFile(package) as archive:
        manifest_sha = hashlib.sha256(archive.read('payload_manifest.json')).hexdigest()
        payload = json.loads(archive.read('payload_manifest.json'))
        for relative, expected in payload['file_sha256'].items():
            if sha256(root / relative) != expected or hashlib.sha256(archive.read(relative)).hexdigest() != expected:
                raise ValueError('Profile payload changed: ' + relative)
    prep = read_json(root / 'data/interim/modeling/development_v1/preparation_report.json')
    fold = next(f for f in prep['folds'] if f['fold_id'] == protocol['profile_fold_id'])
    keys = ('fold_id', 'fit_station_ids', 'heldout_station_id', 'reporting_group', 'plan_sha256', 'split_manifest_sha256', 'mask_manifest_sha256')
    identity = {'protocol_sha256': sha256(root / PROFILE_REL), 'payload_manifest_sha256': manifest_sha,
                'environment': report['environment'], 'profile_fold_identity': {k: fold[k] for k in keys}}
    # The runner binds the pretty-printed Linux identity FILE bytes, not the
    # canonical JSON object digest. Reconstruct those exact LF bytes on Windows.
    identity_bytes = (json.dumps(identity, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    identity_sha = hashlib.sha256(identity_bytes).hexdigest()
    if identity_sha != report['identity_sha256']:
        raise ValueError('Reconstructed GPU run identity differs')
    expected = {'status': 'completed_station_holdout_candidate_profile_v1', 'profile_fold_id': fold['fold_id'],
        'fit_station_ids': fold['fit_station_ids'], 'heldout_station_id': fold['heldout_station_id'],
        'optimizer_steps': 0, 'old_checkpoint_loaded': False, 'heldout_targets_accessed': False,
        'validation_used': False, 'final_test_used': False, 'model_state_unchanged': True,
        'candidate_quality_evaluated': False, 'training_budget_frozen': False}
    for k, value in expected.items():
        if report.get(k) != value: raise ValueError('Profile gate failed: ' + k)
    environment = report['environment']
    if not (environment['python'].startswith('3.13.') and environment['numpy'] == '2.1.3' and
            environment['torch'].split('+')[0] == '2.11.0' and environment['cuda_available'] is True and
            environment['gpu_name'] == 'Tesla T4'):
        raise ValueError('Profile environment differs')
    check_names = ('epsilon_loss_bitwise_parity', 'epsilon_sampler_bitwise_parity', 'v_tensor_oracle_roundtrip',
                   'v_sampler_conversion_exact', 'v_backward_finite', 'incorrect_target_mask_rejected')
    if any(report['torch_contract_checks'].get(k) is not True for k in check_names):
        raise ValueError('Reported Torch contract check failed')
    frozen = read_json(root / 'data/interim/modeling/development_v1/identity.json')['frozen_file_sha256']
    for relative, expected_sha in frozen.items():
        if sha256(root / relative) != expected_sha: raise ValueError('Frozen file changed: ' + relative)
    # Mask metadata establishes shapes and target-cell counts, without CSV targets.
    lookup = {}
    masks = read_json(root / 'data/processed/masks_multistation_v1/manifest.json')
    for output in masks['station_outputs']:
        if output['station_role'] != 'train': continue
        path = root / output['path'].replace('\\', '/')
        with path.open(encoding='utf-8') as handle:
            for line in handle:
                record = json.loads(line)
                lookup[record['example_id']] = record
    records = report['records']
    if len(records) != 9 or len({(r['window_family'], r['model']) for r in records}) != 9:
        raise ValueError('Need all nine unique model/family profile records')
    table = []
    for batch in protocol['selected_fit_batches']:
        family = batch['window_family']
        ids = [e['example_id'] for e in batch['examples']]
        stations = [e['station_id'] for e in batch['examples']]
        meta = [lookup[eid] for eid in ids]
        shape = [2, 25, meta[0]['window_steps']]
        target_cells = sum(m['masked_steps_per_channel'] * len(m['parameter_codes']) for m in meta)
        for kind in ('epsilon', 'v', 'deterministic_tcn'):
            matches = [r for r in records if (r['window_family'], r['model']) == (family, kind)]
            if len(matches) != 1: raise ValueError('Missing profile model/family')
            item = matches[0]
            for key, expected_value in {'example_ids': ids, 'station_ids': stations, 'input_shape': shape,
                'target_cells': target_cells, 'parameter_count': 64421 if kind == 'deterministic_tcn' else 278853,
                'losses_across_objectives_comparable': False, 'gradients_finite': True, 'model_state_unchanged': True}.items():
                if item.get(key) != expected_value: raise ValueError('Profile record mismatch: ' + key)
            timings = item['backward_seconds']
            if len(timings) != 3 or not all(math.isfinite(v) and v > 0 for v in timings):
                raise ValueError('Invalid backward timings')
            if not math.isfinite(item['untrained_native_loss']): raise ValueError('Nonfinite native loss')
            for phase in ('backward', 'sample') if kind != 'deterministic_tcn' else ('backward',):
                allocated, reserved = item['peak_allocated_bytes_' + phase], item['peak_reserved_bytes_' + phase]
                if not 0 < allocated <= reserved: raise ValueError('Invalid allocator memory counters')
            if kind != 'deterministic_tcn':
                for key, expected_value in {'samples_finite': True, 'outside_target_zero': True,
                    'projection_is_untrained_timing_only': True, 'untrained_draws': 8,
                    'draw_shape': [2, 8, 5, shape[2]]}.items():
                    if item.get(key) != expected_value: raise ValueError('Sampler profile record mismatch: ' + key)
                if not math.isfinite(item['untrained_sample_seconds']) or item['untrained_sample_seconds'] <= 0:
                    raise ValueError('Invalid sampling duration')
                if not math.isclose(item['rough_100_draw_projection_seconds'], item['untrained_sample_seconds'] * 13):
                    raise ValueError('100-draw timing projection differs')
            table.append({'family': family, 'model': kind, 'median_backward_seconds': statistics.median(timings),
                'mean_backward_seconds': statistics.fmean(timings),
                'peak_backward_allocated_mib': item['peak_allocated_bytes_backward'] / 2**20,
                'sample_8_draw_seconds': item.get('untrained_sample_seconds')})
        paired = [r for r in records if r['window_family'] == family and r['model'] in ('epsilon', 'v')]
        if paired[0]['initial_state_sha256'] != paired[1]['initial_state_sha256']:
            raise ValueError('Epsilon/v initialization differs')
    for kind in ('epsilon', 'v', 'deterministic_tcn'):
        if len({r['initial_state_sha256'] for r in records if r['model'] == kind}) != 1:
            raise ValueError('Initialization changed by family')
    return identity, {'status': 'passed_profile_report_lineage_and_structure_v1',
        'report_sha256': sha256(report_path), 'reconstructed_identity_sha256': identity_sha,
        'protocol_sha256': sha256(root / PROFILE_REL), 'package_sha256': sha256(package),
        'profile_record_count': 9, 'reported_torch_contract_checks_passed': 6,
        'frozen_byte_checks_passed': len(frozen), 'records': table,
        'maximum_backward_allocated_mib': max(r['peak_allocated_bytes_backward'] for r in records) / 2**20,
        'maximum_reserved_mib_all_phases': max(r.get('peak_reserved_bytes_sample', r['peak_reserved_bytes_backward']) for r in records) / 2**20,
        'native_losses_compared_for_quality': False, 'independent_gpu_replay_performed': False,
        'individual_gpu_artifact_bytes_provided': False, 'optimizer_steps': 0,
        'heldout_targets_accessed': False, 'validation_used': False, 'final_test_used': False}


def ingest(root, source):
    identity, result = validate(root, source)
    output = Path(root) / REPORT_REL
    target = output / 'report.json'
    output.mkdir(parents=True, exist_ok=True)
    if target.exists() and sha256(target) != result['report_sha256']:
        raise ValueError('Another profile report is already archived here')
    target.write_bytes(Path(source).read_bytes())
    (output / 'identity.json').write_bytes((json.dumps(identity, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8'))
    atomic_json(output / 'validation.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    print(json.dumps(ingest(args.root, args.report), indent=2))
