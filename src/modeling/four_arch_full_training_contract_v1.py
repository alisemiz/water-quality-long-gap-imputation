"""All-five TRAIN final-budget contract; no heldout loader or inference."""
import math
import random
from collections import Counter
from pathlib import Path
from station_holdout_development_v1 import read_json, sha256, digest_json
from station_holdout_pilot_contract_v1 import metadata_train
from multistation_dataset import CHANNEL_CODES

PROTOCOL_REL = 'configs/modeling/four_arch_full_training_protocol_v1.json'
ARTIFACT_REL = 'data/interim/modeling/four_arch_full_training_v1'
MODELS = ('anchor_tcn', 'anchor_v', 'anchor_bigru', 'anchor_patch_transformer')


def schedule(base, *, steps=20000, seed=2026121403):
    """Station -> pattern -> duration -> example sampling, one family per batch."""
    if base.role != 'train': raise PermissionError('Only TRAIN metadata may schedule training')
    groups = {}
    for i, (sid, m) in enumerate(base.examples):
        groups.setdefault(m['window_family'], {}).setdefault(sid, {}).setdefault(m['pattern_id'], {}).setdefault(m['masked_steps_per_channel'], []).append(i)
    if set(groups) != {'short', 'medium', 'long'} or len(base.stations) != 5: raise ValueError('TRAIN universe differs')
    rng = random.Random(seed); families = []
    while len(families) < steps:
        cycle = sorted(groups); rng.shuffle(cycle); families.extend(cycle)
    batches = []
    for position, family in enumerate(families[:steps]):
        items = []
        for _ in range(2):
            sid = rng.choice(sorted(groups[family])); patterns = groups[family][sid]
            pattern = rng.choice(sorted(patterns)); duration = rng.choice(sorted(patterns[pattern]))
            index = rng.choice(patterns[pattern][duration]); m = base.examples[index][1]
            items.append({'source_dataset_index': index, 'station_id': sid, 'example_id': m['example_id']})
        batches.append({'batch_index': position, 'window_family': family, 'examples': items})
    return {'contract_id': 'four_arch_all_train_schedule_v1', 'seed': seed, 'batch_size': 2, 'batches': batches}


def transfer_rules(parameters):
    """Predeclare arithmetic mean of five inner-fitted rules; no outer scores."""
    if parameters['component_order'] != list(MODELS) or parameters['outer_targets_used_for_fit']: raise ValueError('Wrong inner parameters')
    groups = []
    for family in ('short', 'medium', 'long'):
        for code in CHANNEL_CODES:
            rows = [g for g in parameters['groups'] if (g['pipeline'], g['window_family'], g['parameter_code']) == ('weighted_four', family, code)]
            if len(rows) != 5 or len({r['outer_id'] for r in rows}) != 5: raise ValueError('Missing fold rule')
            weights = {c: math.fsum(r['weights'][c] for r in rows)/5 for c in MODELS}
            if min(weights.values()) < .1 or not math.isclose(sum(weights.values()), 1.): raise ValueError('Lost a member')
            groups.append({'window_family': family, 'parameter_code': code, 'weights': weights,
                'delta50_iqr': math.fsum(r['delta50_iqr'] for r in rows)/5,
                'delta90_iqr': math.fsum(r['delta90_iqr'] for r in rows)/5,
                'source_outer_ids': sorted(r['outer_id'] for r in rows)})
    return {'contract_id': 'four_arch_full_train_fusion_transfer_v1', 'component_order': list(MODELS), 'groups': groups,
        'rule': 'Unweighted arithmetic mean of five inner-fitted weighted_four rules per family/channel, including signed normalized deltas. No outer-score weighting or winner selection.',
        'apply': 'Convex pool of physical marginal quantile functions, then existing nested interval adjustment with all-five TRAIN IQR; preserve q50.',
        'calibration_transfer': 'Exploratory: 2000-step FIT3 calibration transferred to fresh 20000-step all-five models. Coverage must be measured; no independence/conformal/population guarantee.',
        'joint_sample_or_probability_mixture': False, 'outer_target_dependent_refitting': False,
        'validation_used': False, 'final_test_used': False, 'final_test_access_permitted': False}


def preflight(root, payload):
    root, payload = Path(root), Path(payload); p = read_json(payload / PROTOCOL_REL)
    if (p['protocol_id'] != 'four_arch_full_training_v1' or p['status'] != 'frozen_training_only'
        or p['models'] != list(MODELS) or p['steps_per_model'] != 20000 or p['training']['batch_size'] != 2
        or p['validation_used'] or p['final_test_access_permitted'] or p['heldout_inference_permitted']): raise ValueError('Full-training scope differs')
    for name, expected in p['payload_dependency_sha256'].items():
        if sha256(payload / name) != expected: raise ValueError('Full-training payload changed: ' + name)
    for name, expected in p['frozen_dependency_sha256'].items():
        if sha256(root / name) != expected: raise ValueError('Frozen source changed: ' + name)
    base = metadata_train(root)
    if sorted(base.stations) != p['train_station_ids']: raise ValueError('Train station scope differs')
    batches = read_json(payload / p['schedule'])
    if batches != schedule(base, steps=p['steps_per_model'], seed=p['schedule_seed']): raise ValueError('Schedule differs from deterministic TRAIN-only reconstruction')
    rules = read_json(payload / p['fusion_transfer'])
    if rules != transfer_rules(read_json(payload / p['inner_parameters'])): raise ValueError('Transferred fusion rules changed')
    from multistation_scaling import MultistationScaler
    scaler = MultistationScaler.from_train_report(payload, p['scaler_candidate'])
    if scaler.train_report_sha256 != p['scaler_report_sha256'] or any(q.transform != 'identity' for q in scaler.parameters_by_channel.values()): raise ValueError('Scaler differs')
    return p, base, batches['batches']


def binding_for(p, kind, protocol_sha, identity_sha):
    if kind not in MODELS: raise ValueError('Unknown model')
    return {'contract_id': 'four_arch_full_train_checkpoint_v1', 'protocol_sha256': protocol_sha,
        'run_identity_sha256': identity_sha, 'model': kind, 'total_steps': p['steps_per_model'],
        'fit_station_ids': p['train_station_ids'], 'schedule_sha256': p['schedule_sha256'],
        'scaler_report_sha256': p['scaler_report_sha256'], 'fusion_transfer_sha256': p['fusion_transfer_sha256'],
        'initialization_seed': p['initialization_seeds'][kind], 'noise_seed': p['noise_seed'] if kind == 'anchor_v' else None,
        'fresh_weights': True, 'public_prediction_coordinates': 'absolute_scaled', 'validation_used': False, 'final_test_used': False}


def validate_checkpoint(saved, binding, batches):
    if any(saved.get(k) != v for k, v in binding.items()): raise ValueError('Full checkpoint binding differs')
    step = saved.get('step')
    if type(step) is not int or not 0 < step <= binding['total_steps'] or step % 250: raise ValueError('Invalid committed step')
    expected = dict(Counter(e['station_id'] for b in batches[:step] for e in b['examples']))
    if saved.get('seen_station_counts') != expected or set(expected) - set(binding['fit_station_ids']): raise ValueError('Wrong station exposure')
    if len(saved['loss_trace']) != step//50 or saved['pending_losses']: raise ValueError('Checkpoint loss history incomplete')
    if [r['step'] for r in saved['loss_trace']] != list(range(50, step+1, 50)): raise ValueError('Checkpoint history steps differ')
    if len(saved['first_step_measurements']) != 3: raise ValueError('Missing first-three-step profile')
    if not math.isfinite(saved['elapsed_training_seconds']) or saved['elapsed_training_seconds'] < 0: raise ValueError('Invalid timing')
    if any(not math.isfinite(r['mean_native_training_loss']) for r in saved['loss_trace']): raise ValueError('Nonfinite loss history')


class TrainTargets:
    def __init__(self, base, reader): self.base, self.reader, self.calls = base, reader, 0
    def __call__(self, index):
        if type(index) is not int or not 0 <= index < len(self.base.examples): raise PermissionError('Non-TRAIN target request')
        sid, meta = self.base.examples[index]
        if sid not in self.base.stations or meta.get('split') != 'train': raise PermissionError('Target role crossing')
        self.calls += 1; return self.reader(index)
