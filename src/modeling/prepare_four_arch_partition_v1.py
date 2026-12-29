"""Metadata-only overlap-component partition, before any new label access."""
import argparse
import hashlib
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path
from station_holdout_development_v1 import read_json, sha256, atomic_json, digest_json
from station_holdout_pilot_contract_v1 import metadata_train
from hybrid_inner_prediction_artifacts_v1 import station_metas
from multistation_dataset import CHANNEL_CODES, parse_utc

PARTITION_REL = 'data/interim/modeling/four_arch_development_v1/meta_partition.json'
SELECTION_REL = 'data/interim/modeling/reports/hybrid_nested_preparation_v1/selections'


def connected(metas):
    intervals = sorted([(parse_utc(m['window_start_utc']), parse_utc(m['window_start_utc']) + timedelta(minutes=15 * m['window_steps']), m)
        for m in metas], key=lambda r: (r[0], r[2]['example_id']))
    groups = []; end = None
    for start, stop, meta in intervals:
        if end is None or start >= end: groups.append([]); end = stop
        else: end = max(end, stop)
        groups[-1].append(meta)
    return [{'component_id': digest_json(sorted(m['example_id'] for m in group)), 'metas': sorted(group, key=lambda m: m['example_id'])} for group in groups]


def build(root):
    root = Path(root); base = metadata_train(root); groups = {}; hashes = {}
    for sid in sorted(base.stations):
        path = root / SELECTION_REL / (sid + '.json'); hashes[sid] = sha256(path)
        groups[sid] = connected(station_metas(base, read_json(path)))
    # Search is solely for metadata coverage, never numeric target performance.
    for seed in range(2026121401, 2026122401):
        selected = []; counts = Counter(); component_roles = []
        for sid, components in groups.items():
            ordered = sorted(components, key=lambda g: hashlib.sha256(f'{seed}|{sid}|{g["component_id"]}'.encode()).hexdigest())
            for i, component in enumerate(ordered):
                role = 'weight_selection' if i % 2 == 0 else 'interval_calibration'
                component_roles.append({'station_id': sid, 'component_id': component['component_id'], 'partition_role': role,
                    'example_ids': [m['example_id'] for m in component['metas']]})
                for m in component['metas']:
                    selected.append({'station_id': sid, 'example_id': m['example_id'], 'source_dataset_index': m['source_dataset_index'],
                        'component_id': component['component_id'], 'partition_role': role})
                    for code in m['parameter_codes']: counts[sid, m['window_family'], code, role] += 1
        expected = [(sid, f, c, r) for sid in groups for f in ('short', 'medium', 'long') for c in CHANNEL_CODES for r in ('weight_selection', 'interval_calibration')]
        if all(counts[key] > 0 for key in expected): break
    else: raise ValueError('No frozen-window-disjoint partition has all required station/family/channel support; do not silently reuse labels')
    selected.sort(key=lambda r: (r['station_id'], r['example_id']))
    result = {'contract_id': 'four_arch_metadata_partition_v1', 'status': 'frozen_before_four_arch_prediction_targets', 'seed': seed,
        'selection_sha256_by_station': hashes, 'example_count': len(selected), 'overlap_component_count': len(component_roles),
        'example_role_counts': dict(Counter(r['partition_role'] for r in selected)),
        'support': [{'station_id': sid, 'window_family': f, 'parameter_code': c, 'partition_role': role, 'example_channel_count': counts[sid, f, c, role]}
            for sid, f, c, role in expected],
        'components': sorted(component_roles, key=lambda r: (r['station_id'], r['component_id'])), 'examples': selected,
        'metadata_search_only': True, 'direct_target_and_full_context_windows_disjoint_across_roles': True,
        'full_meta_pipeline_independence_or_conformal_guarantee': False, 'numeric_target_views': 0, 'validation_used': False, 'final_test_used': False}
    if len(selected) != 628: raise ValueError('Inner628 partition changed')
    path = root / PARTITION_REL
    if path.exists() and read_json(path) != result: raise ValueError('Existing metadata partition differs')
    if not path.exists(): atomic_json(path, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2]); args = parser.parse_args()
    p = build(args.root); print({k: p[k] for k in ('seed', 'example_count', 'overlap_component_count', 'example_role_counts')})
