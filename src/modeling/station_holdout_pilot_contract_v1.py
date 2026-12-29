"""Metadata-only pilot artifacts and strict schedule/checkpoint identities."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from station_holdout_development_v1 import (
    PLAN_REL, DevelopmentView, FoldSpec, digest_json, read_json, sha256,
)

PROTOCOL_REL = 'configs/modeling/station_holdout_pilot_protocol_v1.json'
ARTIFACT_REL = 'data/interim/modeling/station_holdout_pilot_v1'
MODELS = ('epsilon', 'v', 'deterministic_tcn')
CHECKPOINT_CONTRACT = 'station_holdout_pilot_checkpoint_v1'


def metadata_train(root):
    """Match original loader ordering, parsing TRAIN mask metadata only."""
    root = Path(root)
    split = read_json(root / 'data/processed/multistation_v1/manifest.json')
    masks = read_json(root / 'data/processed/masks_multistation_v1/manifest.json')
    stations, examples = {}, []
    for entry in split['stations']:
        if entry['role'] != 'train': continue
        sid = entry['station_id']
        output = next(o for o in masks['station_outputs'] if o['station_id'] == sid)
        path = root / output['path'].replace('\\', '/')
        if sha256(path) != output['sha256']: raise ValueError('Train mask changed: ' + sid)
        stations[sid] = SimpleNamespace(source_csv_sha256=entry['output_sha256'])
        with path.open(encoding='utf-8') as handle:
            examples.extend((sid, json.loads(line)) for line in handle)
    if len(stations) != 5 or len(examples) != masks['example_count_by_split']['train']:
        raise ValueError('Metadata TRAIN universe differs')
    return SimpleNamespace(role='train', stations=stations, examples=examples, mask_manifest=masks)


def evaluation_selection(held, *, seed, masks_per_stratum=2):
    if held.role != 'development_heldout': raise PermissionError('Select heldout metadata, never fit targets')
    grouped = {}
    for index in range(len(held)):
        meta = held.metadata_at(index)
        key = (meta['window_family'], meta['pattern_id'], meta['masked_steps_per_channel'])
        grouped.setdefault(key, []).append((index, meta))
    selected, groups = [], []
    for key, pool in sorted(grouped.items()):
        def order(pair):
            return hashlib.sha256(f"pilot_eval_v1|{seed}|{held.fold.fold_id}|{pair[1]['example_id']}".encode()).hexdigest()
        chosen = sorted(pool, key=order)[:masks_per_stratum]
        groups.append({'window_family': key[0], 'pattern_id': key[1], 'masked_steps_per_channel': key[2],
                       'available_mask_count': len(pool), 'selected_mask_count': len(chosen)})
        for index, meta in chosen:
            selected.append({'view_index': index, **{k: meta[k] for k in ('source_dataset_index', 'example_id', 'station_id',
                'window_family', 'pattern_id', 'masked_steps_per_channel', 'parameter_codes', 'mask_start_utc', 'window_steps')}})
    return {'contract_id': 'station_holdout_pilot_evaluation_selection_v1', 'fold_id': held.fold.fold_id,
        'view_identity_sha256': held.identity_sha256, 'seed': seed, 'masks_per_stratum_cap': masks_per_stratum,
        'selection_uses': 'mask metadata only; no target values, predictions or model quality',
        'stratum_count': len(groups), 'example_count': len(selected), 'strata': groups,
        'examples': sorted(selected, key=lambda m: m['example_id']), 'heldout_targets_accessed': False,
        'confidence_intervals_planned': False, 'overlap_cluster_id_available': False}


def validate_schedule(fit, manifest, *, steps, batch_size, seed):
    expected = {'contract_id': 'station_holdout_fit_schedule_v1', 'view_identity_sha256': fit.identity_sha256,
        'fold_id': fit.fold.fold_id, 'role': 'development_fit', 'batch_size': batch_size, 'seed': seed}
    if fit.role != 'development_fit' or any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError('Fit schedule identity differs')
    batches = manifest.get('batches', [])
    if len(batches) != steps: raise ValueError('Optimizer budget differs from schedule')
    for position, batch in enumerate(batches):
        if batch['batch_index'] != position or len(batch['examples']) != batch_size:
            raise ValueError('Schedule batch differs')
        for item in batch['examples']:
            meta = fit.metadata_at(item['view_index'])
            if meta['window_family'] != batch['window_family'] or any(meta[k] != item[k] for k in ('source_dataset_index', 'example_id', 'station_id')):
                raise ValueError('Fit schedule crossed an example/station/family boundary')
    counts = {f: sum(b['window_family'] == f for b in batches) for f in ('short', 'medium', 'long')}
    if max(counts.values()) - min(counts.values()) > 1: raise ValueError('Unbalanced family schedule')
    return batches


def checkpoint_binding(protocol_sha, run_identity_sha, fold, model, schedule_sha, scaler_sha, total_steps):
    if model not in MODELS: raise ValueError('Unknown pilot model')
    return {'checkpoint_contract_id': CHECKPOINT_CONTRACT, 'protocol_sha256': protocol_sha,
        'run_identity_sha256': run_identity_sha, 'fold_identity': fold.identity(), 'model': model,
        'prediction_type': model if model != 'deterministic_tcn' else 'point',
        'schedule_sha256': schedule_sha, 'scaler_report_sha256': scaler_sha, 'total_steps': total_steps,
        'heldout_station_excluded_from_weight_lineage': True, 'warm_start_from_old_checkpoint': False}


def validate_checkpoint_metadata(checkpoint, expected):
    for key, value in expected.items():
        if checkpoint.get(key) != value: raise ValueError('Checkpoint identity differs: ' + key)
    step = checkpoint.get('step')
    if type(step) is not int or not 0 < step <= expected['total_steps']:
        raise ValueError('Checkpoint optimizer step out of range')
    counts = checkpoint.get('seen_station_counts', {})
    if set(counts) - set(expected['fold_identity']['fit_station_ids']) or expected['fold_identity']['heldout_station_id'] in counts:
        raise ValueError('Checkpoint saw a heldout/non-fit station')
    if sum(counts.values()) != 2 * step or any(type(v) is not int or v < 0 for v in counts.values()):
        raise ValueError('Checkpoint station exposure count differs')


def verified_checkpoint_marker(folder, expected):
    path = Path(folder) / 'latest.json'
    if not path.exists(): return None
    marker = read_json(path)
    if marker.get('binding_sha256') != digest_json(expected): raise ValueError('Checkpoint marker belongs to another run')
    name = marker.get('checkpoint_file', '')
    if Path(name).name != name or not name.endswith('.pt') or ':' in name or '\\' in name:
        raise ValueError('Checkpoint file must be local to this model directory')
    checkpoint = path.parent / name
    if sha256(checkpoint) != marker['checkpoint_sha256']: raise ValueError('Checkpoint bytes differ from committed marker')
    return marker
