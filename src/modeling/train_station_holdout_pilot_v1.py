"""Resumable 5-fold x 3-model TRAIN-only pilot. No heldout inference/scoring."""
from __future__ import annotations
import argparse
import io
import json
import math
import platform
import statistics
import time
from collections import Counter
from pathlib import Path

from station_holdout_development_v1 import (
    PLAN_REL, DevelopmentView, FoldScaler, FoldSpec, atomic_json, digest_json, read_json, sha256,
)
from station_holdout_pilot_contract_v1 import (
    ARTIFACT_REL, MODELS, PROTOCOL_REL, checkpoint_binding, evaluation_selection,
    metadata_train, validate_checkpoint_metadata, validate_schedule, verified_checkpoint_marker,
)


def preflight(root, payload):
    root, payload = Path(root).resolve(), Path(payload).resolve()
    protocol = read_json(payload / PROTOCOL_REL)
    if protocol['protocol_id'] != 'station_holdout_pilot_v1' or protocol['status'] != 'frozen_for_pilot_training_only':
        raise ValueError('Pilot protocol is not frozen')
    if protocol['final_test_access_permitted'] or protocol['validation_used'] or protocol['training']['optimizer_steps_per_model_per_fold'] != 2000:
        raise ValueError('Pilot access/budget gate differs')
    if protocol['candidate_models'] != list(MODELS) or protocol['scaler_candidate'] != 'robust_iqr_global_pooled':
        raise ValueError('Pilot candidate/scaler list differs')
    training = protocol['training']
    if any(training[k] != v for k,v in {'batch_size':2,'checkpoint_interval':250,'log_interval':100,
        'dtype':'float32','amp':False,'tf32':False,'planned_total_retained_optimizer_steps':30000}.items()):
        raise ValueError('Frozen pilot execution settings differ')
    for relative, expected in protocol['frozen_dependency_sha256'].items():
        if sha256(root / relative) != expected: raise ValueError('Frozen source differs: ' + relative)
    for relative, expected in protocol['payload_dependency_sha256'].items():
        if sha256(payload / relative) != expected: raise ValueError('Pilot payload differs: ' + relative)
    base = metadata_train(root)
    fold_ids = [item['fold_id'] for item in protocol['folds']]
    planned = read_json(payload / PLAN_REL)
    if len(fold_ids) != 5 or set(fold_ids) != {f['fold_id'] for f in planned['folds']}:
        raise ValueError('Pilot must contain all five distinct TRAIN folds')
    for item in protocol['folds']:
        for key in ('fit_schedule', 'evaluation_selection', 'scaler_report'):
            if sha256(payload / item[key]) != item[key + '_sha256']:
                raise ValueError('Fold artifact reference hash differs: ' + key)
        spec = FoldSpec.from_plan(root, base, item['fold_id'], plan_path=payload / PLAN_REL)
        if spec.identity() != item['fold_identity']: raise ValueError('Fold binding differs')
        fit, held = DevelopmentView(base, spec, 'fit'), DevelopmentView(base, spec, 'heldout')
        schedule = read_json(payload / item['fit_schedule'])
        validate_schedule(fit, schedule, steps=2000, batch_size=2, seed=item['schedule_seed'])
        selected = evaluation_selection(held, seed=protocol['evaluation']['selection_seed'], masks_per_stratum=2)
        if selected != read_json(payload / item['evaluation_selection']): raise ValueError('Fixed evaluation subset differs')
        scaler_report = read_json(payload / item['scaler_report'])
        if scaler_report['fit_view_identity_sha256'] != fit.identity_sha256 or scaler_report['heldout_used_for_fit']:
            raise ValueError('Fold scaler provenance differs')
        if sha256(payload / item['scaler_report']) != item['scaler_report_sha256']:
            raise ValueError('Fold scaler bytes differ')
    return protocol


def checkpoint_codec_smoke(torch):
    """Check AdamW/tensor RNG serialization and exact next-step CPU resume."""
    torch.manual_seed(37)
    model = torch.nn.Linear(3, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, foreach=False)
    noise_device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    noise = torch.Generator(device=noise_device).manual_seed(73)
    torch.randn(5, generator=noise, device=noise_device)
    def step(m, o):
        o.zero_grad(set_to_none=True)
        loss = m(torch.ones(2, 3)).square().mean()
        loss.backward(); o.step()
    step(model, opt)
    buffer = io.BytesIO()
    torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'rng': torch.get_rng_state(),
                'noise_generator_state': noise.get_state()}, buffer)
    buffer.seek(0)
    saved = torch.load(buffer, map_location='cpu', weights_only=True)
    other = torch.nn.Linear(3, 2)
    other_opt = torch.optim.AdamW(other.parameters(), lr=.001, foreach=False)
    other.load_state_dict(saved['model']); other_opt.load_state_dict(saved['optimizer'])
    noise_copy = torch.Generator(device=noise_device)
    noise_copy.set_state(saved['noise_generator_state'])
    if not torch.equal(torch.randn(5,generator=noise,device=noise_device),torch.randn(5,generator=noise_copy,device=noise_device)):
        raise AssertionError('Noise generator checkpoint next-draw resume check failed')
    step(model, opt); step(other, other_opt)
    if not all(torch.equal(v, other.state_dict()[k]) for k, v in model.state_dict().items()):
        raise AssertionError('AdamW checkpoint next-step resume check failed')
    return True


def model_digest(model_or_state):
    from profile_station_holdout_candidates_v1 import tensor_digest
    state = model_or_state.state_dict() if hasattr(model_or_state, 'state_dict') else model_or_state
    return digest_json({key: tensor_digest(value) for key, value in state.items()})


def summarize_checkpoint(checkpoint, path, *, resumed_from):
    return {'fold_id': checkpoint['fold_identity']['fold_id'], 'model': checkpoint['model'],
        'status': 'completed_fixed_budget_fit_only', 'optimizer_steps': checkpoint['step'],
        'resumed_from_step': resumed_from, 'checkpoint': str(path), 'checkpoint_sha256': sha256(path),
        'initial_state_sha256': checkpoint['initial_state_sha256'], 'model_state_sha256': checkpoint['model_state_sha256'],
        'fit_station_ids_seen': sorted(checkpoint['seen_station_counts']), 'seen_station_counts': checkpoint['seen_station_counts'],
        'elapsed_training_seconds': checkpoint['elapsed_training_seconds'],
        'first_step_measurements': checkpoint['first_step_measurements'],
        'loss_trace': checkpoint['loss_trace'], 'heldout_targets_accessed': False}


def train_one(torch, *, fit, scaler, batches, fold_config, model_kind, protocol, protocol_sha, identity_sha, output):
    from multistation_control_tcn import MaskConditionedResidualDilatedTCN
    from multistation_parameterized_diffusion_v1 import ParameterizedDiffusion
    from multistation_torch_data import collate_masked_examples, masked_huber_loss
    training = protocol['training']
    total = training['optimizer_steps_per_model_per_fold']
    folder = output / fit.fold.fold_id / model_kind
    folder.mkdir(parents=True, exist_ok=True)
    binding = checkpoint_binding(protocol_sha, identity_sha, fit.fold, model_kind,
        fold_config['fit_schedule_sha256'], fold_config['scaler_report_sha256'], total)
    marker = verified_checkpoint_marker(folder, binding)
    saved = None
    if marker:
        path = folder / marker['checkpoint_file']
        saved = torch.load(path, map_location='cpu', weights_only=True)
        validate_checkpoint_metadata(saved, binding)
        if saved['step'] != marker['step'] or model_digest(saved['model_state_dict']) != saved['model_state_sha256']:
            raise ValueError('Checkpoint model/step does not match marker')
        expected_counts = Counter(e['station_id'] for b in batches[:saved['step']] for e in b['examples'])
        if dict(expected_counts) != saved['seen_station_counts']: raise ValueError('Checkpoint station counts differ from fixed schedule')
        if saved['step'] == total:
            print(f'{fit.fold.fold_id} / {model_kind}: completed checkpoint verified; reused.', flush=True)
            return summarize_checkpoint(saved, path, resumed_from=total)
    device = torch.device('cuda:0')
    torch.manual_seed(fold_config['initialization_seed'])
    torch.cuda.manual_seed_all(fold_config['initialization_seed'])
    backbone, diffusion = protocol['backbone'], protocol['diffusion']
    common = {'base_channels':backbone['base_channels'], 'groups':backbone['groups'], 'dilations':tuple(backbone['dilations'])}
    model = (MaskConditionedResidualDilatedTCN(**common) if model_kind == 'deterministic_tcn'
             else ParameterizedDiffusion(prediction_type=model_kind, **common, diffusion_steps=diffusion['steps'],
                 beta_start=diffusion['beta_start'], beta_end=diffusion['beta_end'],
                 timestep_embedding_dim=backbone['diffusion_timestep_embedding_dim'])).to(device)
    initial = model_digest(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training['learning_rate'],
        weight_decay=training['weight_decay'], betas=tuple(training['betas']), eps=training['epsilon'], foreach=False)
    noise = torch.Generator(device=device).manual_seed(fold_config['noise_seed']) if model_kind != 'deterministic_tcn' else None
    completed, elapsed_before, counts, loss_trace, first_steps = 0, 0.0, Counter(), [], []
    pending = []
    if saved:
        if saved['initial_state_sha256'] != initial: raise ValueError('Fresh initialization changed on resume')
        model.load_state_dict(saved['model_state_dict'])
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        torch.set_rng_state(saved['torch_rng_state'])
        torch.cuda.set_rng_state_all(saved['cuda_rng_state_all'])
        if noise is not None: noise.set_state(saved['noise_generator_state'])
        completed, elapsed_before = saved['step'], saved['elapsed_training_seconds']
        counts, loss_trace, first_steps = Counter(saved['seen_station_counts']), saved['loss_trace'], saved['first_step_measurements']
        pending = [tuple(record) for record in saved['pending_loss_records']]
        print(f'{fit.fold.fold_id} / {model_kind}: resuming from {completed}/{total}.', flush=True)
    resumed_from = completed
    del saved
    model.train()
    started = time.perf_counter()
    for position in range(completed, total):
        batch_record = batches[position]
        examples = []
        for item in batch_record['examples']:
            meta = fit.metadata_at(item['view_index'])
            if any(meta[k] != item[k] for k in ('station_id', 'example_id', 'source_dataset_index')):
                raise ValueError('Training schedule source changed')
            examples.append(fit[item['view_index']])
            counts[meta['station_id']] += 1
        batch = collate_masked_examples(examples, scaler, expected_window_family=batch_record['window_family'])
        condition, target, mask = batch.model_inputs.to(device), batch.loss_targets_scaled.to(device), batch.loss_mask.to(device)
        if not torch.equal(condition[:, 10:15], mask) or not torch.all(condition[:, :5][condition[:, 5:10] == 0] == 0):
            raise AssertionError('Training condition/target separation failed')
        measure = position < 3
        if measure:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            compute_started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = (masked_huber_loss(model(condition), target, mask) if model_kind == 'deterministic_tcn'
                else model.training_loss(condition, target, mask, generator=noise))
        if not torch.isfinite(loss): raise ValueError('Nonfinite pilot train loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), training['gradient_clip_global_norm'], error_if_nonfinite=True)
        optimizer.step()
        value = float(loss.detach().cpu())
        if torch.cuda.max_memory_allocated() > training['technical_stop_peak_allocated_bytes']:
            raise RuntimeError('Pilot exceeded allocator memory cap; stop and review')
        pending.append((batch_record['window_family'], value))
        if measure:
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()
            if peak > training['technical_stop_peak_allocated_bytes']:
                raise RuntimeError('Pilot exceeded preregistered allocator memory cap; stop and review, no automatic batch/budget change')
            first_steps.append({'step': position + 1, 'family': batch_record['window_family'],
                'optimizer_inclusive_compute_seconds': time.perf_counter() - compute_started,
                'peak_allocated_bytes': peak, 'optimizer_state_tensor_bytes': sum(v.numel() * v.element_size()
                    for state in optimizer.state.values() for v in state.values() if torch.is_tensor(v))})
        step = position + 1
        if step % training['log_interval'] == 0:
            trace = {'step': step, 'mean_native_training_loss': statistics.fmean(v for _, v in pending),
                'native_training_loss_by_family': {f: statistics.fmean(v for family, v in pending if family == f)
                    for f in ('short', 'medium', 'long') if any(family == f for family, _ in pending)},
                'losses_across_objectives_comparable': False}
            loss_trace.append(trace); pending.clear()
            print(f'{fit.fold.fold_id} / {model_kind}: {step}/{total}; fit loss {trace["mean_native_training_loss"]:.6f}; heldout targets sealed.', flush=True)
        del examples, batch, condition, target, mask, loss
        if step % training['checkpoint_interval'] == 0 or step == total:
            model_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            if not all(torch.isfinite(v).all() for v in model_state.values()): raise ValueError('Nonfinite checkpoint model state')
            checkpoint = {**binding, 'step': step, 'initial_state_sha256': initial,
                'model_state_dict': model_state, 'model_state_sha256': model_digest(model_state),
                'optimizer_state_dict': optimizer.state_dict(), 'torch_rng_state': torch.get_rng_state(),
                'cuda_rng_state_all': torch.cuda.get_rng_state_all(),
                'noise_generator_state': noise.get_state() if noise is not None else None,
                'seen_station_counts': dict(counts), 'loss_trace': loss_trace,
                'pending_loss_records': pending, 'first_step_measurements': first_steps,
                'elapsed_training_seconds': elapsed_before + time.perf_counter() - started}
            validate_checkpoint_metadata(checkpoint, binding)
            path = folder / f'checkpoint_{step:07d}.pt'
            temporary = path.with_suffix('.pt.tmp')
            torch.save(checkpoint, temporary); temporary.replace(path)
            atomic_json(folder / 'latest.json', {'binding_sha256': digest_json(binding), 'step': step,
                'checkpoint_file': path.name, 'checkpoint_sha256': sha256(path), 'model_state_sha256': checkpoint['model_state_sha256']})
            if step == total: summary = summarize_checkpoint(checkpoint, path, resumed_from=resumed_from)
            del checkpoint, model_state
    del model, optimizer, noise
    torch.cuda.empty_cache()
    return summary


def run(root, payload, output_dir, *, preflight_only=False):
    root, payload = Path(root).resolve(), Path(payload).resolve()
    print('Verifying frozen TRAIN, five disjoint fit schedules and locked evaluation selections...', flush=True)
    protocol = preflight(root, payload)
    if preflight_only:
        return {'status': 'passed_station_holdout_pilot_preflight_v1', 'fold_count': 5, 'model_count': 3,
            'planned_optimizer_steps': 30000, 'optimizer_steps_executed': 0, 'heldout_targets_accessed': False,
            'validation_used': False, 'final_test_used': False}
    import numpy as np
    import torch
    from multistation_dataset import MultistationMaskedDataset
    environment = {'python': platform.python_version(), 'numpy': np.__version__, 'torch': str(torch.__version__),
                   'cuda': torch.version.cuda, 'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    if not environment['python'].startswith('3.13.') or environment['numpy'] != '2.1.3' or environment['torch'].split('+')[0] != '2.11.0' or environment['gpu_name'] != 'Tesla T4':
        raise RuntimeError('Use existing Colab 2026.10 / Python 3.13.x / NumPy 2.1.3 / Torch 2.11.0 / Tesla T4; do not pip-change Torch/CUDA')
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    checkpoint_codec_smoke(torch)
    protocol_sha = sha256(payload / PROTOCOL_REL)
    output = Path(output_dir).resolve() / ('station_holdout_pilot_v1_' + protocol_sha[:12])
    if root == output or root in output.parents or payload == output or payload in output.parents:
        raise ValueError('Training output must be separate from frozen source and payload')
    identity = {'contract_id': 'station_holdout_pilot_run_v1', 'protocol_sha256': protocol_sha,
        'payload_manifest_sha256': sha256(payload / 'payload_manifest.json'), 'environment': environment,
        'profile_report_sha256': protocol['verified_profile_report_sha256']}
    path = output / 'identity.json'
    if path.exists() and read_json(path) != identity: raise ValueError('Run directory belongs to another protocol/environment')
    atomic_json(path, identity)
    identity_sha = sha256(path)
    print('Loading TRAIN once; no heldout inference or scoring in this command.', flush=True)
    base = MultistationMaskedDataset(root, 'train')
    results = []
    for entry in protocol['folds']:
        spec = FoldSpec.from_plan(root, base, entry['fold_id'], plan_path=payload / PLAN_REL)
        fit = DevelopmentView(base, spec, 'fit')
        scaler = FoldScaler.from_report(payload / entry['scaler_report'], fit, protocol['scaler_candidate'],
                                        expected_sha256=entry['scaler_report_sha256'])
        batches = validate_schedule(fit, read_json(payload / entry['fit_schedule']), steps=2000, batch_size=2, seed=entry['schedule_seed'])
        for kind in MODELS:
            result = train_one(torch, fit=fit, scaler=scaler, batches=batches, fold_config=entry, model_kind=kind,
                protocol=protocol, protocol_sha=protocol_sha, identity_sha=identity_sha, output=output)
            results.append(result)
            atomic_json(output / 'progress.json', {'protocol_sha256': protocol_sha, 'completed_models': results,
                'heldout_targets_accessed': False, 'validation_used': False, 'final_test_used': False})
        pair = [r for r in results if r['fold_id'] == spec.fold_id and r['model'] in ('epsilon', 'v')]
        if pair[0]['initial_state_sha256'] != pair[1]['initial_state_sha256']: raise AssertionError('Epsilon/v initial weights differ')
    report = {'status': 'completed_station_holdout_pilot_training_v1', 'identity_sha256': identity_sha,
        'protocol_sha256': protocol_sha, 'environment': environment, 'completed_model_count': len(results),
        'optimizer_steps_per_model_per_fold': 2000, 'total_retained_optimizer_steps': sum(r['optimizer_steps'] for r in results),
        'checkpoint_codec_smoke_passed': True, 'records': results, 'old_checkpoint_loaded': False,
        'heldout_targets_accessed': False, 'validation_used': False, 'final_test_used': False,
        'candidate_quality_evaluated': False, 'final_model_selected': False, 'report': str(output / 'report.json')}
    atomic_json(output / 'report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--payload-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.payload_root, args.output_dir, preflight_only=args.preflight_only), indent=2))


if __name__ == '__main__': main()
