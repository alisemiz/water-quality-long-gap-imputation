"""Verify and archive a completed portable delivery; never load Torch or run inference."""
import argparse
import hashlib
import io
import json
import math
import re
import stat
import zipfile
from pathlib import Path, PurePosixPath

from impute_window_v1 import MODELS, prepare_csv_window
from station_holdout_development_v1 import digest_json, read_json, sha256

REPORT_REL = 'data/interim/modeling/reports/project_delivery_export_v1'
PROTOCOL_REL = 'configs/modeling/project_delivery_export_protocol_v1.json'
PREFIX = 'CEVRE_PRO_DELIVERY/'
OUTER_NAMES = {'report.json', 'identity.json', 'protocol.json',
               'runtime_parity_checks.json', 'manifest_summary.json', 'CEVRE_PRO_DELIVERY.zip'}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def zipped_files(raw, *, max_files, max_bytes):
    """Read regular ZIP files only; enforce a bounded, unambiguous path set."""
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        infos = z.infolist()
        check(0 < len(infos) <= max_files, 'Archive member count differs')
        check(sum(a.file_size for a in infos) <= max_bytes, 'Archive expanded size exceeds scope')
        names = [a.filename for a in infos]
        check(len({n.casefold() for n in names}) == len(names), 'Duplicate archive member')
        for a in infos:
            n = a.filename
            p = PurePosixPath(n)
            check(n and not p.is_absolute() and '\\' not in n and ':' not in n
                  and all(v not in ('', '.', '..') for v in n.split('/')),
                  'Unsafe archive path')
            check(not a.is_dir() and not stat.S_ISLNK(a.external_attr >> 16),
                  'Archive must contain regular files only')
            check(not a.flag_bits & 1, 'Encrypted archive member')
        return {a.filename: z.read(a) for a in infos}


def validate_parity(proof, config, protocol, natural_meta):
    check(proof['status'] == 'passed_project_delivery_runtime_v1', 'Runtime parity not complete')
    check(proof['environment'] == protocol['environment'], 'Runtime environment differs')
    check(proof['real_train_target_views'] == 0 and proof['optimizer_steps'] == 0
          and proof['validation_used'] is False and proof['final_test_used'] is False
          and proof['real_natural_gap_quality_measured'] is False
          and proof['synthetic_natural_csv_adapter_checked'] is True, 'Runtime parity scope differs')
    metas = protocol['smoke_examples'] + [natural_meta]
    checks = proof['checks']
    check(len(checks) == 4 and len({r['example_id'] for r in checks}) == 4,
          'Four distinct runtime checks required')
    checkpoint_hashes = {k: config['checkpoints'][k]['sha256'] for k in MODELS}
    for saved, meta in zip(checks, metas):
        binding = {'metadata_sha256': digest_json(meta), 'config_sha256': digest_json(config),
                   'checkpoint_sha256': checkpoint_hashes, 'target_views_opened': 0}
        seed = int.from_bytes(hashlib.sha256(
            f'four_arch_final_sample_v1|2026121416|{meta["example_id"]}'.encode()).digest()[:8], 'big') % 2**63
        check(saved['status'] == 'passed_frozen_application_parity_v1'
              and saved['binding'] == binding and saved['example_id'] == meta['example_id']
              and saved['window_family'] == meta['window_family']
              and saved['query_cells'] == meta['masked_steps_per_channel'] * len(meta['parameter_codes'])
              and saved['sample_seed'] == seed, 'Runtime check identity differs')
        check(saved['target_views_opened'] == 0 and saved['optimizer_steps'] == 0
              and saved['validation_used'] is False and saved['final_test_used'] is False,
              'Runtime check opened a heldout/target scope')
        check(saved['relative_tolerance'] == 1e-7 and saved['absolute_tolerance'] == 1e-7,
              'Runtime tolerance differs')
        # These completed receipts record much tighter differences than the
        # published allclose tolerance. Raw output arrays were not exported.
        for key in ('max_quantile_difference', 'max_draw_difference'):
            difference = saved[key]
            check(type(difference) in (float, int) and math.isfinite(difference)
                  and 0 <= difference <= 1e-7, 'Runtime difference exceeds absolute tolerance')
        for key in ('reference_quantile_sha256', 'application_quantile_sha256',
                    'reference_draw_sha256', 'application_draw_sha256'):
            check(isinstance(saved[key], str) and re.fullmatch('[0-9a-f]{64}', saved[key]),
                  'Invalid runtime array digest')
        check(saved['max_draw_difference'] == 0
              and saved['reference_draw_sha256'] == saved['application_draw_sha256'],
              'Completed diffusion draws do not match')
        if saved['max_quantile_difference'] == 0:
            check(saved['reference_quantile_sha256'] == saved['application_quantile_sha256'],
                  'Equal quantile receipt hashes differ')
    return checks


def validate(root, source):
    root, source = Path(root).resolve(), Path(source).resolve()
    raw = source.read_bytes()
    files = zipped_files(raw, max_files=6, max_bytes=60_000_000)
    check(set(files) == OUTER_NAMES, 'Delivery result allowlist differs')
    report = json.loads(files['report.json'])
    check(report['status'] == 'completed_project_delivery_export_v1'
          and report['models_included'] == 4 and report['runtime_parity_checks'] == 4
          and report['model_optimizer_steps'] == 0 and report['validation_used'] is False
          and report['final_test_used'] is False and report['benchmark_decisions_changed'] is False
          and report['portable_model_bundle_completed'] is True, 'Delivery completion scope differs')
    output_hashes = {r['path']: r['sha256'] for r in report['output_artifacts']}
    check(len(report['output_artifacts']) == 5 and set(output_hashes) == OUTER_NAMES - {'report.json'},
          'Delivery output bindings differ')
    for name, expected in output_hashes.items():
        check(digest(files[name]) == expected, 'Delivery output hash differs: ' + name)

    protocol = read_json(root / PROTOCOL_REL)
    release = read_json(root / 'dist/project_delivery_export_v1_release.json')
    protocol_sha = sha256(root / PROTOCOL_REL)
    check(digest(files['protocol.json']) == protocol_sha == report['protocol_sha256']
          == release['protocol_sha256'], 'Published export protocol differs')
    check(sha256(root / release['package']) == release['package_sha256'], 'Published export package changed')
    with zipfile.ZipFile(root / release['package']) as z:
        check(z.read(PROTOCOL_REL) == files['protocol.json'], 'Export payload protocol differs')
        payload_sha = digest(z.read('payload_manifest.json'))
    identity = json.loads(files['identity.json'])
    check(identity == {'contract_id': 'project_delivery_export_run_v1',
                       'protocol_sha256': protocol_sha, 'payload_manifest_sha256': payload_sha,
                       'final_report_sha256': protocol['final_report_sha256']}
          and digest(files['identity.json']) == report['identity_sha256'], 'Export identity differs')
    final_dir = root / 'data/interim/modeling/reports/four_arch_final_evaluation_v1'
    check(report['final_evaluation_report_sha256'] == protocol['final_report_sha256']
          == sha256(final_dir / 'report.json'), 'Final result lineage differs')
    final = read_json(final_dir / 'report.json')
    trained = read_json(root / 'data/interim/modeling/reports/four_arch_full_training_v1/report.json')

    zipped = zipped_files(files['CEVRE_PRO_DELIVERY.zip'], max_files=45, max_bytes=60_000_000)
    check(all(n.startswith(PREFIX) for n in zipped), 'Delivery root folder differs')
    bundle = {n[len(PREFIX):]: value for n, value in zipped.items()}
    config = json.loads(bundle['config/model_bundle.json'])
    manifest = json.loads(bundle['bundle_manifest.json'])
    expected_files = (set(protocol['delivery_template_sha256'])
                      | {config['checkpoints'][k]['path'] for k in MODELS}
                      | {'runtime_parity_checks.json'})
    check(set(bundle) == expected_files | {'bundle_manifest.json'}
          and set(manifest['file_sha256']) == expected_files, 'Portable bundle allowlist differs')
    check(manifest['contract_id'] == 'cevre_pro_portable_delivery_v1'
          and manifest['status'] == 'complete_frozen_model_bundle'
          and manifest['models_included'] == list(MODELS)
          and manifest['protocol_sha256'] == protocol_sha
          and manifest['final_evaluation_report_sha256'] == protocol['final_report_sha256']
          and manifest['final_freeze_sha256'] == final['final_freeze_sha256']
          and manifest['new_model_or_weight_fit'] is False
          and manifest['new_final_test_inference'] is False
          and manifest['application_adapter_added_after_frozen_benchmark'] is True,
          'Portable model contract differs')
    for name, expected in manifest['file_sha256'].items():
        check(digest(bundle[name]) == expected, 'Portable file hash differs: ' + name)
    for name, expected in protocol['delivery_template_sha256'].items():
        check(digest(bundle[name]) == expected, 'Frozen template changed: ' + name)
    for artifact in final['output_artifacts']:
        check(digest(bundle['reports/' + artifact['path']]) == artifact['sha256'],
              'Frozen final evidence changed')
    check(config['post_test_model_or_weight_refitting'] is False
          and config['final_evaluation_report_sha256'] == protocol['final_report_sha256']
          and config['benchmark_final_freeze_sha256'] == final['final_freeze_sha256'],
          'Portable decisions differ')
    weights = {}
    for record in trained['records']:
        kind = record['model']
        check(kind in MODELS, 'Unknown trained model')
        entry = config['checkpoints'][kind]
        check(entry['path'] == 'models/' + kind + '.pt'
              and entry['sha256'] == record['checkpoint_sha256']
              == digest(bundle[entry['path']])
              and entry['model_state_sha256'] == record['model_state_sha256'],
              'Actual checkpoint bytes differ from completed training: ' + kind)
        weights[kind] = {'sha256': entry['sha256'], 'bytes': len(bundle[entry['path']])}
    check(set(weights) == set(MODELS), 'Four trained model files required')

    check(bundle['runtime_parity_checks.json'] == files['runtime_parity_checks.json']
          and digest(files['runtime_parity_checks.json']) == manifest['runtime_parity_sha256'],
          'Runtime proof binding differs')
    # Parse the frozen synthetic usage example without Torch or any real target.
    preview = root / 'dist/CEVRE_PRO_DELIVERY_v1'
    check(digest((preview / 'examples/natural_demo.csv').read_bytes())
          == digest(bundle['examples/natural_demo.csv']), 'Natural example source differs')
    natural_meta, _, _, _, _ = prepare_csv_window(
        preview / 'examples/natural_demo.csv', json.loads(bundle['examples/query.json']), config)
    checks = validate_parity(json.loads(files['runtime_parity_checks.json']), config, protocol, natural_meta)
    summary = json.loads(files['manifest_summary.json'])
    check(summary == {'model_file_count': 4, 'bundle_file_count': len(bundle),
                      'bundle_manifest_sha256': digest(bundle['bundle_manifest.json']),
                      'delivery_zip_sha256': digest(files['CEVRE_PRO_DELIVERY.zip']),
                      'delivery_zip_bytes': len(files['CEVRE_PRO_DELIVERY.zip'])},
          'Delivery summary differs')
    result = {'status': 'passed_complete_project_delivery_archive_v1',
              'source_zip_sha256': digest(raw), 'report_sha256': digest(files['report.json']),
              'protocol_sha256': protocol_sha, 'identity_sha256': digest(files['identity.json']),
              'delivery_zip_sha256': summary['delivery_zip_sha256'],
              'bundle_manifest_sha256': summary['bundle_manifest_sha256'],
              'outer_output_hashes_verified': 5, 'bundle_files_verified': len(bundle),
              'frozen_template_files_verified': len(protocol['delivery_template_sha256']),
              'four_checkpoint_bytes_verified_locally': weights,
              'colab_runtime_parity_records_verified': len(checks),
              'colab_max_quantile_difference': max(r['max_quantile_difference'] for r in checks),
              'colab_max_diffusion_draw_difference': max(r['max_draw_difference'] for r in checks),
              'colab_parity_query_cells': sum(r['query_cells'] for r in checks),
              'raw_parity_arrays_recomputed_locally': False,
              'checkpoint_tensors_deserialized_locally': False,
              'new_gpu_inference_executed_locally': False, 'optimizer_steps': 0,
              'new_final_loader_or_target_access': False, 'post_test_refitting': False,
              'portable_model_bundle_completed': True}
    return result, files, bundle


def install(root, source):
    result, files, bundle = validate(root, source)
    root = Path(root).resolve()
    # Byte-preserving installation only after the entire archive passes. Never
    # overwrite an existing, different delivery or historical report.
    writes = {root / REPORT_REL / n: raw for n, raw in files.items()}
    writes[root / 'dist/CEVRE_PRO_DELIVERY.zip'] = files['CEVRE_PRO_DELIVERY.zip']
    writes.update({root / 'dist/CEVRE_PRO_DELIVERY' / n: raw for n, raw in bundle.items()})
    validation_bytes = (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    writes[root / REPORT_REL / 'archive_validation.json'] = validation_bytes
    for path, raw in writes.items():
        check(root in path.resolve().parents and (not path.exists() or path.read_bytes() == raw),
              'Refusing to change existing delivery artifact: ' + str(path))
    for path, raw in writes.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + '.tmp')
            tmp.write_bytes(raw)
            tmp.replace(path)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--install', action='store_true')
    args = parser.parse_args()
    result = install(args.root, args.source) if args.install else validate(args.root, args.source)[0]
    print(json.dumps(result, ensure_ascii=False, indent=2))
