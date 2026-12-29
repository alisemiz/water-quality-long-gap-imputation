"""Generic station-allowlisted scopes for two new, independently trained experts."""
from collections import Counter
from pathlib import Path
from station_holdout_development_v1 import read_json, sha256, digest_json, DevelopmentView, FoldSpec
from station_holdout_pilot_contract_v1 import metadata_train
from prepare_hybrid_nested_development_v1 import metadata_plan

PROTOCOL_REL = 'configs/modeling/four_arch_extension_training_protocol_v1.json'
MODELS = ('anchor_bigru', 'anchor_patch_transformer')


def scopes_for(base, root, payload, p):
    from hybrid_nested_data_v1 import nested_pools
    from prepare_hybrid_nested_development_v1 import source_identity
    plan = read_json(Path(payload) / 'configs/modeling/hybrid_station_disjoint_development_plan_v1.json')
    pools, _ = nested_pools(base, plan, source_identity(root)); scopes = {}
    for entry in p['scopes']:
        if entry['kind'] == 'fit3': view = pools[entry['scope_id']]
        elif entry['kind'] == 'fit4':
            spec = FoldSpec.from_plan(root, base, entry['scope_id'], plan_path=Path(payload) / 'configs/modeling/train_station_holdout_development_plan_v1.json')
            view = DevelopmentView(base, spec, 'fit')
        else: raise ValueError('Unexpected training scope kind')
        if view.identity() != entry['view_identity'] or view.identity_sha256 != entry['view_identity_sha256']:
            raise ValueError('Scope metadata lineage differs')
        if set(view.station_ids) != set(entry['fit_station_ids']) or set(view.station_ids) & set(entry['excluded_station_ids']):
            raise PermissionError('Training/excluded station overlap')
        scopes[entry['scope_id']] = view
    if len(scopes) != 15: raise ValueError('Exactly10 FIT3 and5 FIT4 scopes required')
    return scopes


def preflight(root, payload):
    root, payload = Path(root), Path(payload); p = read_json(payload / PROTOCOL_REL)
    if (p['protocol_id'] != 'four_arch_extension_training_v1' or p['status'] != 'frozen_training_only'
        or p['new_models'] != list(MODELS) or p['steps_per_model'] != 2000 or p['planned_models'] != 30
        or p['validation_used'] or p['final_test_access_permitted'] or p['heldout_inference_permitted']):
        raise ValueError('Four-architecture extension scope differs')
    for name, expected in p['payload_dependency_sha256'].items():
        if sha256(payload / name) != expected: raise ValueError('Payload changed: ' + name)
    for name, expected in p['frozen_dependency_sha256'].items():
        if sha256(root / name) != expected: raise ValueError('Frozen source changed: ' + name)
    base = metadata_train(root); scopes = scopes_for(base, root, payload, p)
    for number, entry in enumerate(p['scopes'], 1):
        print(f'Checking training scope {number}/15: {entry["scope_id"]}; excluded targets sealed.', flush=True)
        view = scopes[entry['scope_id']]
        if sha256(payload / entry['schedule']) != entry['schedule_sha256'] or sha256(payload / entry['scaler']) != entry['scaler_sha256']:
            raise ValueError('Frozen schedule/scaler bytes changed')
        batches = read_json(payload / entry['schedule'])['batches']
        if len(batches) != 2000: raise ValueError('Fixed schedule must have2000 batches')
        for pos, batch in enumerate(batches):
            if batch['batch_index'] != pos or len(batch['examples']) != 2: raise ValueError('Schedule shape differs')
            for item in batch['examples']:
                meta = view.metadata_at(item['view_index'])
                if meta['window_family'] != batch['window_family'] or any(meta[k] != item[k] for k in ('station_id', 'example_id', 'source_dataset_index')):
                    raise ValueError('Schedule station/source crossing')
    return p, scopes


class ScopedTargets:
    def __init__(self, base, reader): self.base, self.reader, self.allowed, self.calls = base, reader, frozenset(), 0
    def select(self, view):
        if view.role not in ('hybrid_fit3', 'development_fit'): raise PermissionError('Only explicit FIT scopes may train')
        self.allowed = frozenset(view.source_indices)
    def seal(self): self.allowed = frozenset()
    def __call__(self, index):
        if type(index) is not int or index not in self.allowed: raise PermissionError('Excluded station target request')
        self.calls += 1; return self.reader(index)


def checkpoint_binding(p, entry, model, protocol_sha, identity_sha):
    if model not in MODELS: raise ValueError('Unknown new expert')
    return {'contract_id': 'four_arch_expert_checkpoint_v1', 'protocol_sha256': protocol_sha, 'run_identity_sha256': identity_sha,
        'scope_id': entry['scope_id'], 'scope_kind': entry['kind'], 'view_identity_sha256': entry['view_identity_sha256'],
        'fit_station_ids': entry['fit_station_ids'], 'excluded_station_ids': entry['excluded_station_ids'], 'model': model,
        'total_steps': p['steps_per_model'], 'schedule_sha256': entry['schedule_sha256'], 'scaler_sha256': entry['scaler_sha256'],
        'initialization_seed': entry['initialization_seed'] + (0 if model == MODELS[0] else 1000),
        'public_prediction_coordinates': 'absolute_scaled', 'fresh_weights': True}


def validate_checkpoint(saved, binding, batches):
    if any(saved.get(k) != v for k, v in binding.items()): raise ValueError('New expert checkpoint binding changed')
    step = saved.get('step')
    if type(step) is not int or not 0 < step <= binding['total_steps']: raise ValueError('Invalid checkpoint step')
    counts = dict(Counter(e['station_id'] for b in batches[:step] for e in b['examples']))
    if saved.get('seen_station_counts') != counts or set(counts) - set(binding['fit_station_ids']) or sum(counts.values()) != 2 * step:
        raise ValueError('Checkpoint station exposure differs')
    if saved.get('excluded_target_views') != 0: raise ValueError('Checkpoint opened excluded targets')
