"""Prepare fold-only scalers and engineering schedules; never optimize a model."""
from __future__ import annotations
import argparse
import math
from pathlib import Path

from multistation_dataset import CHANNEL_CODES, MultistationMaskedDataset
from station_holdout_development_v1 import (
    PLAN_REL, DevelopmentView, FoldScaler, FoldSpec, atomic_json,
    balanced_fit_schedule, fit_scaler_candidates, read_json, schedule_manifest, sha256,
)

OUTPUT_REL = 'data/interim/modeling/development_v1'
CODE_FILES = (
    'src/modeling/prepare_station_holdout_development_v1.py',
    'src/modeling/station_holdout_development_v1.py',
    'src/modeling/multistation_dataset.py',
    'src/modeling/multistation_scaling.py',
    'src/modeling/fit_train_scaler_candidates.py',
)


def run(root):
    root = Path(root).resolve()
    output = root / OUTPUT_REL
    # Existing run bindings are used for byte checks only, never for its model weights.
    from trace_train_only_reverse_diffusion_v1 import PROTOCOL
    frozen = {**PROTOCOL['frozen_file_sha256'], **PROTOCOL['train_file_sha256']}
    for relative, expected in frozen.items():
        if sha256(root / relative) != expected: raise ValueError('Frozen dependency changed: ' + relative)
    identity = {'contract_id': 'station_holdout_preparation_v1', 'plan_sha256': sha256(root / PLAN_REL),
        'preparation_code_sha256': {p: sha256(root / p) for p in CODE_FILES},
        'frozen_file_sha256': frozen, 'engineering_schedule_seed': 20261207,
        'engineering_batch_count': 300, 'batch_size': 2}
    identity_path = output / 'identity.json'
    if identity_path.exists():
        if read_json(identity_path) != identity: raise ValueError('Preparation identity changed; use a new version')
    else: atomic_json(identity_path, identity)
    print('Loading hash-checked frozen TRAIN only...', flush=True)
    base = MultistationMaskedDataset(root, 'train')
    plan = read_json(root / PLAN_REL)
    folds = []
    for entry in plan['folds']:
        spec = FoldSpec.from_plan(root, base, entry['fold_id'])
        fit, held = DevelopmentView(base, spec, 'fit'), DevelopmentView(base, spec, 'heldout')
        folder = output / spec.fold_id
        scaler_path = folder / 'scaler_candidates.json'
        if scaler_path.exists():
            report = read_json(scaler_path)
        else:
            report = fit_scaler_candidates(fit, progress=lambda code: print(f'{spec.fold_id}: fit-only scaler {code}', flush=True))
            atomic_json(scaler_path, report)
        scaler_hash = sha256(scaler_path)
        scalers = {name: FoldScaler.from_report(scaler_path, fit, name, expected_sha256=scaler_hash)
                   for name, candidate in report['candidates'].items() if candidate['status'] == 'available'}
        schedule = balanced_fit_schedule(fit, batch_size=2, num_batches=300, seed=20261207)
        schedule_path = folder / 'engineering_schedule.json'
        atomic_json(schedule_path, {**schedule_manifest(fit, schedule, batch_size=2, seed=20261207),
            'purpose': 'plumbing/profile preparation; not an optimizer budget or trained experiment'})
        # Fixed metadata-only choice: one example per supported pattern/duration.
        representatives = {}
        for index in range(len(held)):
            meta = held.metadata_at(index)
            key = (meta['window_family'], meta['pattern_id'], meta['masked_steps_per_channel'])
            if key not in representatives or meta['example_id'] < representatives[key][1]:
                representatives[key] = (index, meta['example_id'])
        checked_cells, maximum_error = 0, 0.0
        for index, _ in representatives.values():
            inputs = held.model_inputs_at(index)
            # The raw loader uses NaN placeholders. Only the scaled condition
            # uses zeros; neither representation contains blackout values.
            if any(not math.isnan(v) for v, flag in zip(inputs.values_raw, inputs.input_mask) if not flag):
                raise ValueError('Hidden raw value entered the condition')
            for scaler in scalers.values():
                scaled = scaler.transform_visible_inputs(inputs)
                inverse = scaler.inverse_predictions(scaled.values_scaled, CHANNEL_CODES, include_mask=inputs.input_mask)
                for i, visible in enumerate(inputs.input_mask):
                    if visible:
                        error = abs(inverse[i] - inputs.values_raw[i])
                        maximum_error = max(maximum_error, error)
                        if not math.isclose(inverse[i], inputs.values_raw[i], rel_tol=1e-10, abs_tol=1e-10):
                            raise ValueError('Fold scaler inverse mismatch')
                    elif scaled.values_scaled[i] != 0 or inverse[i] != 0:
                        raise ValueError('Hidden scaled value entered the condition')
                checked_cells += len(inputs.values_raw)
        for action in (lambda: held[0], lambda: held.loss_targets_at(0), lambda: fit_scaler_candidates(held),
                       lambda: balanced_fit_schedule(held, batch_size=2, num_batches=1, seed=1)):
            try: action()
            except PermissionError: pass
            else: raise AssertionError('Heldout access gate did not reject')
        summary = {**spec.identity(), 'fit_example_count': len(fit), 'heldout_example_count': len(held),
            'fit_view_identity_sha256': fit.identity_sha256, 'heldout_view_identity_sha256': held.identity_sha256,
            'scaler_report': str(scaler_path.relative_to(output)).replace('\\', '/'), 'scaler_report_sha256': scaler_hash,
            'schedule': str(schedule_path.relative_to(output)).replace('\\', '/'), 'schedule_sha256': sha256(schedule_path),
            'engineering_family_batches': {f: sum(b.window_family == f for b in schedule) for f in ('short', 'medium', 'long')},
            'heldout_target_free_representative_count': len(representatives), 'scaled_input_cells_checked': checked_cells,
            'maximum_visible_inverse_absolute_error': maximum_error,
            'heldout_targets_accessed': False, 'heldout_gate_checks_passed': 4,
            'metric_normalizer_iqr_by_channel': report['metric_normalizer_iqr_by_channel'],
            'negative_eligible_fit_turbidity_count': report['negative_eligible_fit_turbidity_count'],
            'available_scalers': sorted(scalers)}
        atomic_json(folder / 'checks.json', summary)
        folds.append(summary)
        print(f'{spec.fold_id}: passed; {len(fit)} fit / {len(held)} heldout; targets sealed.', flush=True)
    for relative, expected in frozen.items():
        if sha256(root / relative) != expected: raise ValueError('Frozen dependency changed during preparation')
    result = {'status': 'prepared_station_holdout_inputs_v1_not_training_protocol',
        'identity_sha256': sha256(identity_path), 'fold_count': len(folds), 'folds': folds,
        'optimizer_steps': 0, 'model_training_performed': False, 'new_model_weights_created': False,
        'heldout_targets_accessed': False, 'validation_used': False, 'final_test_used': False,
        'frozen_dependency_byte_checks': len(frozen), 'frozen_dependencies_unchanged': True,
        'candidate_selection_performed': False, 'training_budget_frozen': False}
    atomic_json(output / 'preparation_report.json', result)
    print('Completed fit-only preparation for all five folds; optimizer steps 0.', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    run(parser.parse_args().root)
