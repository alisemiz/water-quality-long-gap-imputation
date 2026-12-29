"""Fit-only GPU engineering profile. No optimizer, scoring or checkpoint load."""
from __future__ import annotations
import argparse
import hashlib
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

from station_holdout_development_v1 import (
    PLAN_REL, DevelopmentView, FoldScaler, FoldSpec, atomic_json, digest_json, read_json, sha256,
)

PROTOCOL_REL = 'configs/modeling/station_holdout_candidate_profile_v1.json'


def tensor_digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def state_digest(model):
    return digest_json({k: tensor_digest(v) for k, v in model.state_dict().items()})


def torch_contract_checks(torch):
    """Small CPU oracle/parity test; no data targets used."""
    from multistation_conditional_diffusion import MaskConditionedResidualDilatedDiffusion
    from multistation_parameterized_diffusion_v1 import ParameterizedDiffusion
    from diffusion_parameterization_math_v1 import native_target
    kwargs = dict(base_channels=8, groups=2, dilations=(1,), diffusion_steps=4)
    torch.manual_seed(18)
    old = MaskConditionedResidualDilatedDiffusion(**kwargs)
    new = ParameterizedDiffusion(prediction_type='epsilon', **kwargs)
    new.load_state_dict(old.state_dict())
    condition = torch.zeros(2, 25, 12)
    condition[:, 10:15, 3:6] = 1
    mask = condition[:, 10:15]
    clean = torch.randn(2, 5, 12) * mask
    t = torch.tensor([0, 3])
    make_rng = lambda: torch.Generator().manual_seed(19)
    old_loss = old.training_loss(condition, clean, mask, timesteps=t, generator=make_rng())
    new_loss = new.training_loss(condition, clean, mask, timesteps=t, generator=make_rng())
    if not torch.equal(old_loss, new_loss): raise AssertionError('Epsilon loss parity failed')
    old.eval(); new.eval()
    if not torch.equal(old.sample(condition, num_samples=2, sample_chunk_size=2, generator=make_rng()),
                       new.sample(condition, num_samples=2, sample_chunk_size=2, generator=make_rng())):
        raise AssertionError('Epsilon sampler parity failed')
    v = ParameterizedDiffusion(prediction_type='v', **kwargs)
    state, noise = v.q_sample(clean, mask, t, generator=make_rng())
    a, b = v.coefficients(t, state.dtype)
    target = native_target(clean, noise, a, b, 'v')
    if not torch.allclose(v.reconstruct_x0(state, target, t), clean, rtol=1e-5, atol=1e-5):
        raise AssertionError('Tensor v oracle x0 reconstruction failed')
    native = v.predict_native(condition, state, t)
    if not torch.allclose(v(condition, state, t), b * state + a * native, rtol=0, atol=0):
        raise AssertionError('Sampler epsilon conversion differs')
    v.training_loss(condition, clean, mask, timesteps=t, generator=make_rng()).backward()
    if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in v.parameters()):
        raise AssertionError('Nonfinite/missing v gradient')
    try: v.training_loss(condition, clean, 1 - mask, timesteps=t)
    except ValueError: pass
    else: raise AssertionError('Wrong artificial/loss mask accepted')
    return {'epsilon_loss_bitwise_parity': True, 'epsilon_sampler_bitwise_parity': True,
            'v_tensor_oracle_roundtrip': True, 'v_sampler_conversion_exact': True,
            'v_backward_finite': True, 'incorrect_target_mask_rejected': True}


def run(root, payload_root, output_dir):
    root, payload_root = Path(root).resolve(), Path(payload_root).resolve()
    protocol_path = payload_root / PROTOCOL_REL
    protocol = read_json(protocol_path)
    if protocol['protocol_id'] != 'station_holdout_candidate_profile_v1' or protocol['optimizer_steps'] != 0:
        raise ValueError('Unexpected profile protocol')
    preparation_root = payload_root / 'data/interim/modeling/development_v1'
    identity_path = preparation_root / 'identity.json'
    if sha256(identity_path) != protocol['preparation_identity_sha256']:
        raise ValueError('Preparation identity differs')
    identity = read_json(identity_path)
    print('Checking immutable TRAIN inputs and profile payload...', flush=True)
    for relative, expected in identity['frozen_file_sha256'].items():
        if sha256(root / relative) != expected: raise ValueError('Frozen file changed: ' + relative)
    for relative, expected in protocol['payload_dependency_sha256'].items():
        if sha256(payload_root / relative) != expected: raise ValueError('Profile dependency changed: ' + relative)
    import numpy as np
    import torch
    environment = {'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__,
                   'cuda': torch.version.cuda, 'cuda_available': torch.cuda.is_available()}
    if platform.python_version_tuple()[:2] != ('3', '13') or np.__version__ != '2.1.3' or torch.__version__.split('+')[0] != '2.11.0':
        raise RuntimeError('Use the existing Colab 2026.10 environment (Python 3.13.x / NumPy 2.1.3 / Torch 2.11.0); do not pip-change CUDA/Torch')
    if not torch.cuda.is_available(): raise RuntimeError('Select the T4 GPU runtime before profiling')
    environment['gpu_name'] = torch.cuda.get_device_name(0)
    if 'T4' not in environment['gpu_name']: raise RuntimeError('This profile protocol requires Tesla T4')
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    checks = torch_contract_checks(torch)
    from multistation_dataset import MultistationMaskedDataset
    from multistation_parameterized_diffusion_v1 import ParameterizedDiffusion
    from multistation_control_tcn import MaskConditionedResidualDilatedTCN
    from multistation_torch_data import collate_masked_examples, masked_huber_loss
    from unittest.mock import patch
    print('Loading frozen TRAIN; all development-heldout targets remain sealed...', flush=True)
    base = MultistationMaskedDataset(root, 'train')
    spec = FoldSpec.from_plan(root, base, protocol['profile_fold_id'], plan_path=payload_root / PLAN_REL)
    fit = DevelopmentView(base, spec, 'fit')
    scaler_path = preparation_root / spec.fold_id / 'scaler_candidates.json'
    scaler = FoldScaler.from_report(scaler_path, fit, protocol['scaler_candidate'], expected_sha256=protocol['scaler_report_sha256'])
    selected = protocol['selected_fit_batches']
    if {b['window_family'] for b in selected} != {'short', 'medium', 'long'}:
        raise ValueError('Profile needs all three families')
    device = torch.device('cuda:0')
    original_loss_targets = base.loss_targets_at
    def guarded_loss_targets(index):
        if base.examples[index][0] not in spec.fit_station_ids:
            raise PermissionError('Profile attempted to read a heldout target')
        return original_loss_targets(index)
    output = Path(output_dir).resolve() / ('station_holdout_candidate_profile_v1_' + sha256(protocol_path)[:12])
    if root == output or root in output.parents or payload_root == output or payload_root in output.parents:
        raise ValueError('Profile output must be separate from source/payload')
    output.mkdir(parents=True, exist_ok=True)
    run_identity = {'protocol_sha256': sha256(protocol_path), 'payload_manifest_sha256': sha256(payload_root / 'payload_manifest.json'),
                    'environment': environment, 'profile_fold_identity': spec.identity()}
    run_identity_path = output / 'identity.json'
    if run_identity_path.exists() and read_json(run_identity_path) != run_identity:
        raise ValueError('Existing profile directory has another environment/identity')
    atomic_json(run_identity_path, run_identity)
    completed = output / 'report.json'
    if completed.exists():
        report = read_json(completed)
        if report.get('identity_sha256') != sha256(run_identity_path): raise ValueError('Completed profile identity differs')
        print('Existing completed profile reused; no rerun.', flush=True)
        return report
    records = []
    for batch_info in selected:
        # Construct only four-station FIT examples; heldout accessor is patched shut.
        with patch.object(base, 'loss_targets_at', side_effect=guarded_loss_targets):
            examples = []
            for item in batch_info['examples']:
                meta = fit.metadata_at(item['view_index'])
                if any(meta[k] != item[k] for k in ('station_id', 'example_id', 'source_dataset_index')):
                    raise ValueError('Profile sample identity differs')
                examples.append(fit[item['view_index']])
            batch = collate_masked_examples(examples, scaler, expected_window_family=batch_info['window_family'])
        condition = batch.model_inputs.to(device)
        clean = batch.loss_targets_scaled.to(device)
        mask = batch.loss_mask.to(device)
        if not torch.isfinite(condition).all() or not torch.equal(condition[:, 10:15], mask):
            raise AssertionError('Invalid model/loss contract')
        if not torch.all(condition[:, :5][condition[:, 5:10] == 0] == 0):
            raise AssertionError('Hidden value in conditioning')
        for model_id in ('epsilon', 'v', 'deterministic_tcn'):
            # Re-seeding gives epsilon/v byte-identical fresh initial weights.
            torch.manual_seed(protocol['initialization_seed'])
            if model_id == 'deterministic_tcn': model = MaskConditionedResidualDilatedTCN()
            else: model = ParameterizedDiffusion(prediction_type=model_id)
            model = model.to(device)
            initial_digest = state_digest(model)
            model.train()
            loss = None
            def backward_once():
                model.zero_grad(set_to_none=True)
                if model_id == 'deterministic_tcn':
                    value = masked_huber_loss(model(condition), clean, mask)
                else:
                    rng = torch.Generator(device=device).manual_seed(protocol['noise_seed'])
                    value = model.training_loss(condition, clean, mask, generator=rng)
                if not torch.isfinite(value): raise AssertionError('Nonfinite profile loss')
                value.backward()
                if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise AssertionError('Nonfinite/missing parameter gradient')
                return value
            backward_once()  # warm-up; still no optimizer object or step
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            elapsed = []
            for _ in range(protocol['timed_backward_repeats']):
                started = time.perf_counter()
                loss = backward_once()
                torch.cuda.synchronize()
                elapsed.append(time.perf_counter() - started)
            result = {'model': model_id, 'window_family': batch_info['window_family'],
                'example_ids': [m['example_id'] for m in batch.metadata], 'station_ids': [m['station_id'] for m in batch.metadata],
                'input_shape': list(condition.shape), 'target_cells': int(mask.sum().item()),
                'parameter_count': sum(p.numel() for p in model.parameters()), 'initial_state_sha256': initial_digest,
                'backward_seconds': elapsed, 'peak_allocated_bytes_backward': torch.cuda.max_memory_allocated(),
                'peak_reserved_bytes_backward': torch.cuda.max_memory_reserved(),
                'untrained_native_loss': float(loss.detach().cpu()), 'losses_across_objectives_comparable': False,
                'gradients_finite': True}
            model.zero_grad(set_to_none=True)
            del loss
            if model_id != 'deterministic_tcn':
                model.eval()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                started = time.perf_counter()
                # The sampler API sees conditioning only, never clean or loss_mask.
                draws = model.sample(condition, num_samples=protocol['profile_draws'],
                    sample_chunk_size=protocol['sample_chunk_size'],
                    generator=torch.Generator(device=device).manual_seed(protocol['sampling_seed']))
                torch.cuda.synchronize()
                elapsed_sample = time.perf_counter() - started
                if not torch.all(draws.masked_select(~mask.bool().unsqueeze(1).expand_as(draws)) == 0):
                    raise AssertionError('Sampler returned nonzero values outside artificial targets')
                result.update({'untrained_sample_seconds': elapsed_sample,
                    'untrained_draws': protocol['profile_draws'], 'draw_shape': list(draws.shape),
                    'draws_sha256': tensor_digest(draws), 'samples_finite': bool(torch.isfinite(draws).all()),
                    'outside_target_zero': True, 'peak_allocated_bytes_sample': torch.cuda.max_memory_allocated(),
                    'peak_reserved_bytes_sample': torch.cuda.max_memory_reserved(),
                    'rough_100_draw_projection_seconds': elapsed_sample * math.ceil(100 / protocol['sample_chunk_size']),
                    'projection_is_untrained_timing_only': True})
                del draws
            if state_digest(model) != initial_digest: raise AssertionError('Profile changed model state')
            result['model_state_unchanged'] = True
            records.append(result)
            atomic_json(output / f"{batch_info['window_family']}_{model_id}.json", result)
            print(f"Profile {batch_info['window_family']} / {model_id}: passed; optimizer steps 0.", flush=True)
            del model
            torch.cuda.empty_cache()
        del condition, clean, mask, batch, examples
    for family in ('short', 'medium', 'long'):
        paired = [r for r in records if r['window_family'] == family and r['model'] in ('epsilon', 'v')]
        if paired[0]['initial_state_sha256'] != paired[1]['initial_state_sha256']:
            raise AssertionError('Epsilon/v did not start with identical fresh weights')
    report = {'status': 'completed_station_holdout_candidate_profile_v1', 'identity_sha256': sha256(run_identity_path),
        'completed_at_utc': datetime.now(timezone.utc).isoformat(), 'environment': environment,
        'torch_contract_checks': checks, 'profile_fold_id': spec.fold_id, 'fit_station_ids': list(spec.fit_station_ids),
        'heldout_station_id': spec.heldout_station_id, 'records': records, 'optimizer_steps': 0,
        'old_checkpoint_loaded': False, 'heldout_targets_accessed': False, 'validation_used': False, 'final_test_used': False,
        'model_state_unchanged': True, 'candidate_quality_evaluated': False, 'training_budget_frozen': False,
        'report': str(completed)}
    atomic_json(completed, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--payload-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root, args.payload_root, args.output_dir)
    import json
    print(json.dumps({k: result[k] for k in ('status', 'optimizer_steps', 'heldout_targets_accessed', 'validation_used', 'final_test_used', 'report')}, indent=2))


if __name__ == '__main__': main()
