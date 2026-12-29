"""Build a separate, immutable recovery package; never rebuild the V2 release."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from station_holdout_development_v1 import read_json, sha256, atomic_json
from build_station_holdout_pilot_bundle_v1 import BOOTSTRAP
from validate_python_global_names_v1 import validate_file
from recover_centered_uncertainty_v2_1 import PROTOCOL_REL, PARENT_PROTOCOL_REL, preflight

BUNDLE_REL = 'dist/CEVRE_PRO_centered_uncertainty_recovery_v2_1.pyz'
RELEASE_REL = 'dist/centered_uncertainty_recovery_v2_1_release.json'
PARENT_RELEASE = 'dist/centered_uncertainty_screen_v2_release.json'
PARENT_MANIFEST = 'configs/modeling/centered_uncertainty_parent_payload_v2.json'
PARENT_PACKAGE_SHA = '05668cfb5beb947a58f17fa743827c80f1c88dc17d9b5fdc622182dc3b7b2659'
CODE = ('recover_centered_uncertainty_v2_1.py', 'build_centered_uncertainty_recovery_bundle_v2_1.py')


def bootstrap():
    s = BOOTSTRAP.replace('from train_station_holdout_pilot_v1 import run', 'from recover_centered_uncertainty_v2_1 import run')
    s = s.replace('CEVRE_PRO_pilot_v1_', 'CEVRE_PRO_centered_uncertainty_recovery_v2_1_')
    s = s.replace('pilot_bundle_v1', 'centered_uncertainty_recovery_bundle_v2_1')
    start = s.index("fields=('status'"); end = s.index('print(json.dumps', start)
    return s[:start] + "fields=('status','reused_forecast_groups','new_forecasts_generated','inner_target_views_during_recovery','outer_target_views','interval_parameters_refitted','point_forecast_changed','optimizer_steps','new_reverse_draws','validation_used','final_test_used','report','results_archive')\n" + s[end:]


def run(root):
    root = Path(root).resolve(); release = read_json(root / PARENT_RELEASE)
    if sha256(root / release['package']) != PARENT_PACKAGE_SHA or release['package_sha256'] != PARENT_PACKAGE_SHA:
        raise ValueError('Do not change or rebuild the frozen parent package')
    with zipfile.ZipFile(root / release['package']) as archive:
        raw = archive.read('payload_manifest.json'); manifest = json.loads(raw)
        for name, expected in manifest['file_sha256'].items():
            if sha256(root / name) != expected or hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError('Frozen parent dependency changed: ' + name)
    parent_copy = root / PARENT_MANIFEST
    if parent_copy.exists() and parent_copy.read_bytes() != raw:
        raise ValueError('Parent manifest copy changed')
    parent_copy.write_bytes(raw)
    files = set(manifest['file_sha256']) | {PARENT_MANIFEST, PARENT_RELEASE, *(f'src/modeling/{n}' for n in CODE)}
    for name in sorted(files):
        if name.endswith('.py'):
            validate_file(root / name)
    p = {'protocol_id': 'centered_uncertainty_recovery_v2_1', 'status': 'frozen_summary_recovery_only',
        'bug': 'V2 assigned independent_summary returns as summary,strata; actual return contract is strata,summary.',
        'repair': 'Correct tuple unpacking in a new summary function, score only previously saved15 forecast groups; no fitting/generation.',
        'parent_protocol_sha256': sha256(root / PARENT_PROTOCOL_REL), 'parent_package_sha256': PARENT_PACKAGE_SHA,
        'parent_payload_manifest': PARENT_MANIFEST, 'parent_payload_manifest_sha256': hashlib.sha256(raw).hexdigest(),
        'parent_run_name': 'centered_uncertainty_screen_v2_' + release['protocol_sha256'][:12],
        'payload_dependency_sha256': {name: sha256(root / name) for name in sorted(files)},
        'target_gate': 'Verify parent identity, protocol, prior audit receipt, interval freeze, 15 complete CSV hashes/canonical keys/finite quantiles/bindings before reopening exactly630 TRAIN targets. No inner target reads.',
        'prior_audit_limit': 'Prior inner audit receipt is byte-verified; recovery does not re-audit 5024 raw inner NPY files or model checkpoints. It consumes only frozen completed forecasts.',
        'source_write_permitted': False, 'refitting_permitted': False, 'new_forecasts_generated': 0,
        'inner_target_views_during_recovery': 0, 'outer_target_views': 630, 'optimizer_steps': 0, 'new_reverse_draws': 0,
        'combined_case_scores': 12960, 'combined_stratum_scores': 6480,
        'outer630_is_reused_exploratory_development': True, 'coverage_guarantee_claimed': False,
        'validation_used': False, 'final_test_access_permitted': False, 'final_model_selected': False}
    atomic_json(root / PROTOCOL_REL, p); preflight(root, root); files.add(PROTOCOL_REL)
    payload = {'contract_id': 'centered_uncertainty_recovery_bundle_v2_1', 'protocol_sha256': sha256(root / PROTOCOL_REL),
        'file_sha256': {name: sha256(root / name) for name in sorted(files)}}
    content = {name: (root / name).read_bytes() for name in sorted(files)}
    content['payload_manifest.json'] = (json.dumps(payload, ensure_ascii=False, indent=2) + '\n').encode()
    content['__main__.py'] = bootstrap().encode()
    package = root / BUNDLE_REL
    with zipfile.ZipFile(package, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in content.items():
            entry = zipfile.ZipInfo(name, date_time=(2026, 12, 13, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED; entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data)
    result = {'status': 'ready_centered_uncertainty_recovery_v2_1_colab_execution_pending', 'package': BUNDLE_REL,
        'package_sha256': sha256(package), 'package_bytes': package.stat().st_size, 'payload_file_count': len(files),
        'protocol': PROTOCOL_REL, 'protocol_sha256': sha256(root / PROTOCOL_REL),
        'parent_package_sha256': PARENT_PACKAGE_SHA, 'parent_package_unchanged': True,
        'reused_forecast_groups': 15, 'new_forecasts_generated': 0, 'interval_parameters_refitted': False,
        'inner_targets_reopened': False, 'optimizer_steps_executed_locally': 0, 'real_targets_opened_locally': 0,
        'validation_used': False, 'final_test_used': False}
    atomic_json(root / RELEASE_REL, result)
    print(json.dumps(result, indent=2)); return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    run(parser.parse_args().root)
