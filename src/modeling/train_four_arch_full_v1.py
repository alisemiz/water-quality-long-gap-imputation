"""Fresh terminal-budget training of four anchored families on all five TRAIN stations."""
import platform
import statistics
import time
import zipfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from station_holdout_development_v1 import read_json, sha256, digest_json, atomic_json
from four_arch_full_training_contract_v1 import (PROTOCOL_REL, MODELS, preflight,
    binding_for, validate_checkpoint, TrainTargets)

OUTPUTS = ('identity.json', 'protocol.json', 'fusion_transfer.json', 'runtime_contracts.json', 'target_access_summary.json')


def make_model(kind, p):
    if kind in ('anchor_bigru', 'anchor_patch_transformer'):
        from four_arch_experts_v1 import make_expert
        return make_expert(kind, p['new_architecture_settings'])
    from interpolation_anchored_models_v1 import InterpolationAnchoredTCN, InterpolationAnchoredVDiffusion
    b = p['backbone']; common = dict(base_channels=b['base_channels'], groups=b['groups'], dilations=tuple(b['dilations']))
    if kind == 'anchor_tcn': return InterpolationAnchoredTCN(**common)
    if kind != 'anchor_v': raise ValueError('Unknown full model')
    d = p['diffusion']
    return InterpolationAnchoredVDiffusion(**common, diffusion_steps=d['steps'], beta_start=d['beta_start'],
        beta_end=d['beta_end'], timestep_embedding_dim=b['diffusion_timestep_embedding_dim'])


def runtime_checks(torch, p):
    from four_arch_experts_v1 import run_contract_checks
    from multistation_torch_data import masked_huber_loss
    result = run_contract_checks(torch, p['new_architecture_settings'], p['window_lengths'])
    records = []
    for kind in MODELS[:2]:
        for length in (37, *p['window_lengths']):
            torch.manual_seed(991); model = make_model(kind, p).to('cuda:0')
            condition = torch.zeros(2, 25, length, device='cuda:0'); condition[:, 5:10] = 1.; condition[:, :5] = .2
            start, end = length//3, 2*length//3
            condition[:, 5:10, start:end] = 0.; condition[:, :5, start:end] = 0.; condition[:, 10:15, start:end] = 1.
            mask = condition[:, 10:15]; target = .6*mask
            loss = model.training_loss(condition, target, mask) if kind == 'anchor_v' else masked_huber_loss(model(condition), target, mask)
            if not torch.isfinite(loss): raise AssertionError('Synthetic loss failed')
            loss.backward()
            if not all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters()): raise AssertionError('Synthetic gradients failed')
            poisoned = condition.clone(); poisoned[:, :5, start:end] = 99999.
            try:
                if kind == 'anchor_v': model.training_loss(poisoned, target, mask)
                else: model(poisoned)
            except ValueError: pass
            else: raise AssertionError('Hidden numeric value accepted')
            if kind == 'anchor_v' and length == 37:
                model.eval()
                draws = model.sample(condition, num_samples=2, sample_chunk_size=1)
                if draws.shape != (2, 2, 5, length) or not torch.isfinite(draws).all(): raise AssertionError('Reverse-sampler shape/finite check failed')
                del draws
            records.append({'model': kind, 'length': length, 'finite_backward_and_hidden_value_rejection': True})
            del model, condition, target, mask, loss, poisoned; torch.cuda.empty_cache()
    return {'status': 'passed_four_arch_full_runtime_v1', 'new_experts': result, 'tcn_diffusion': records,
        'synthetic_reverse_rollout_test': True, 'real_target_views': 0, 'real_optimizer_steps': 0}


def checkpoint_summary(saved, path, resumed):
    keys = ('model', 'step', 'fit_station_ids', 'initial_state_sha256', 'model_state_sha256', 'seen_station_counts',
        'loss_trace', 'first_step_measurements', 'elapsed_training_seconds')
    return {**{k: saved[k] for k in keys}, 'checkpoint': str(path), 'checkpoint_sha256': sha256(path), 'resumed_from_step': resumed}


def train_one(torch, base, scaler, batches, kind, p, protocol_sha, identity_sha, output):
    from multistation_torch_data import collate_masked_examples, masked_huber_loss
    from multistation_dataset import MaskedExample
    from train_interpolation_anchor_pilot_v1 import model_digest
    from station_holdout_pilot_contract_v1 import verified_checkpoint_marker
    binding = binding_for(p, kind, protocol_sha, identity_sha); folder = output/kind; folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(binding['initialization_seed']); torch.cuda.manual_seed_all(binding['initialization_seed'])
    model = make_model(kind, p).to('cuda:0'); initial = model_digest(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=p['training']['learning_rate'], weight_decay=p['training']['weight_decay'], foreach=False)
    noise = torch.Generator(device='cuda:0').manual_seed(p['noise_seed']) if kind == 'anchor_v' else None
    step = 0; elapsed = 0.; counts = Counter(); trace = []; pending = []; measurements = []
    marker = verified_checkpoint_marker(folder, binding)
    if marker:
        path = folder/marker['checkpoint_file']; saved = torch.load(path, map_location='cpu', weights_only=True)
        validate_checkpoint(saved, binding, batches)
        if (saved['step'] != marker['step'] or saved['initial_state_sha256'] != initial
            or model_digest(saved['model_state_dict']) != saved['model_state_sha256']
            or saved['model_state_sha256'] != marker['model_state_sha256']
            or not all(torch.isfinite(v).all() for v in saved['model_state_dict'].values())): raise ValueError('Resume state/seed differs')
        if saved['step'] == p['steps_per_model']:
            result = checkpoint_summary(saved, path, saved['step']); del model, optimizer, saved, noise; torch.cuda.empty_cache()
            print(f'{kind}: completed terminal checkpoint verified and reused.', flush=True); return result
        model.load_state_dict(saved['model_state_dict']); optimizer.load_state_dict(saved['optimizer_state_dict'])
        torch.set_rng_state(saved['torch_rng_state']); torch.cuda.set_rng_state_all(saved['cuda_rng_state_all'])
        if noise is not None: noise.set_state(saved['noise_generator_state'])
        step, elapsed = saved['step'], saved['elapsed_training_seconds']; counts = Counter(saved['seen_station_counts'])
        trace, pending, measurements = saved['loss_trace'], saved['pending_losses'], saved['first_step_measurements']; del saved
    resumed = step; started = time.perf_counter(); last_log = started; model.train()
    print(f'FULL TRAIN {kind}: {step}/{p["steps_per_model"]}; five TRAIN stations, heldouts sealed.', flush=True)
    for position in range(step, p['steps_per_model']):
        record = batches[position]; examples = []
        for item in record['examples']:
            index = item['source_dataset_index']; meta = base.examples[index][1]
            if any(meta[k] != item[k] for k in ('station_id', 'example_id')) or meta['window_family'] != record['window_family']: raise ValueError('Scheduled source differs')
            raw, mask = base.loss_targets_at(index)
            examples.append(MaskedExample(meta, base.model_inputs_at(index), raw, mask)); counts[meta['station_id']] += 1
        batch = collate_masked_examples(examples, scaler, expected_window_family=record['window_family'])
        condition, target, mask = batch.model_inputs.to('cuda:0'), batch.loss_targets_scaled.to('cuda:0'), batch.loss_mask.to('cuda:0')
        if not torch.equal(condition[:, 10:15], mask) or not torch.all(condition[:, :5][condition[:, 5:10] == 0] == 0): raise AssertionError('Hidden target in condition')
        if position < 3:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); measured_at = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = model.training_loss(condition, target, mask, generator=noise) if kind == 'anchor_v' else masked_huber_loss(model(condition), target, mask)
        if not torch.isfinite(loss): raise ValueError('Nonfinite train loss')
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True); optimizer.step()
        pending.append((record['window_family'], float(loss.detach().cpu()))); step = position+1
        if torch.cuda.max_memory_allocated() > p['training']['memory_cap_bytes']: raise RuntimeError('Memory cap exceeded; no automatic protocol changes')
        if position < 3:
            torch.cuda.synchronize(); seconds = time.perf_counter()-measured_at
            measurements.append({'step': step, 'family': record['window_family'], 'optimizer_inclusive_compute_seconds': seconds,
                'peak_allocated_bytes': torch.cuda.max_memory_allocated()})
            print(f'PROFILE {kind} step{step}: {seconds:.3f}s, {torch.cuda.max_memory_allocated()/1048576:.1f}MiB.', flush=True)
            if seconds > p['training']['first_step_seconds_cap']: raise RuntimeError('Compute budget cap exceeded; stop without changing budget')
        if step % 50 == 0:
            trace.append({'step': step, 'mean_native_training_loss': statistics.fmean(v for _, v in pending),
                'by_family': {f: statistics.fmean(v for fam, v in pending if fam == f) for f in ('short', 'medium', 'long') if any(fam == f for fam, _ in pending)},
                'losses_across_objectives_comparable': False}); pending.clear()
        now = time.perf_counter()
        if step % 50 == 0 or now-last_log >= 30:
            total_seconds = elapsed+now-started
            eta = (now-started)/(step-resumed)*(p['steps_per_model']-step)/60
            print(f'{kind}: {step}/{p["steps_per_model"]}; elapsed {total_seconds/60:.1f}min; model ETA {eta:.1f}min; heldouts sealed.', flush=True); last_log = now
        del batch, examples, condition, target, mask, loss
        if step % 250 == 0:
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            if not all(torch.isfinite(v).all() for v in state.values()): raise ValueError('Nonfinite checkpoint')
            saved = {**binding, 'step': step, 'initial_state_sha256': initial, 'model_state_dict': state,
                'model_state_sha256': model_digest(state), 'optimizer_state_dict': optimizer.state_dict(),
                'torch_rng_state': torch.get_rng_state(), 'cuda_rng_state_all': torch.cuda.get_rng_state_all(),
                'noise_generator_state': noise.get_state() if noise is not None else None, 'seen_station_counts': dict(counts),
                'loss_trace': trace, 'pending_losses': pending, 'first_step_measurements': measurements,
                'elapsed_training_seconds': elapsed+time.perf_counter()-started}
            validate_checkpoint(saved, binding, batches); path = folder/f'checkpoint_{step:07d}.pt'; temporary = path.with_suffix('.pt.tmp')
            torch.save(saved, temporary); temporary.replace(path)
            atomic_json(folder/'latest.json', {'binding_sha256': digest_json(binding), 'step': step, 'checkpoint_file': path.name,
                'checkpoint_sha256': sha256(path), 'model_state_sha256': saved['model_state_sha256']})
            if step == p['steps_per_model']: result = checkpoint_summary(saved, path, resumed)
            del saved, state
    del model, optimizer, noise; torch.cuda.empty_cache(); return result


def package_results(output, report):
    if [a['path'] for a in report['output_artifacts']] != list(OUTPUTS): raise ValueError('Full train output allowlist differs')
    temporary = output/'results.zip.tmp'
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in ('report.json', *OUTPUTS): z.write(output/name, arcname=name)
    temporary.replace(output/'results.zip')


def run(root, payload, output_dir, *, preflight_only=False):
    root, payload, runs = Path(root).resolve(), Path(payload).resolve(), Path(output_dir).resolve()
    print('Checking frozen five-station TRAIN, four-family rules and 20000-step shared schedule...', flush=True)
    p, meta, batches = preflight(root, payload)
    if preflight_only: return {'status': 'passed_four_arch_full_training_preflight_v1', 'planned_models': 4, 'optimizer_steps': 0, 'final_test_used': False}
    print('Importing existing Colab NumPy/Torch; no package changes.', flush=True)
    import numpy as np
    import torch
    environment = {'python': platform.python_version(), 'numpy': np.__version__, 'torch': str(torch.__version__),
        'cuda': torch.version.cuda, 'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    if (not environment['python'].startswith('3.13.') or environment['numpy'] != '2.1.3'
        or environment['torch'].split('+')[0] != '2.11.0' or environment['cuda'] != '13.0' or environment['gpu_name'] != 'Tesla T4'):
        raise RuntimeError('Use existing Python3.13.x/NumPy2.1.3/Torch2.11.0/CUDA13.0/TeslaT4; do not pip-change Torch/CUDA')
    torch.set_num_threads(2); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    protocol_sha = sha256(payload/PROTOCOL_REL); output = runs/('four_arch_full_training_v1_'+protocol_sha[:12])
    if root == output or root in output.parents or payload == output or payload in output.parents: raise ValueError('Output must be separate')
    identity = {'contract_id': 'four_arch_full_training_run_v1', 'protocol_sha256': protocol_sha,
        'payload_manifest_sha256': sha256(payload/'payload_manifest.json'), 'environment': environment}
    def immutable(path, value):
        if path.exists() and read_json(path) != value: raise ValueError('Committed training contract changed: '+str(path))
        if not path.exists(): atomic_json(path, value)
    immutable(output/'identity.json', identity); immutable(output/'protocol.json', p)
    immutable(output/'fusion_transfer.json', read_json(payload/p['fusion_transfer']))
    if (output/'report.json').exists():
        done = read_json(output/'report.json')
        if (done['status'] != 'completed_four_arch_full_training_v1' or done['identity_sha256'] != sha256(output/'identity.json')
            or len(done['records']) != 4 or any(sha256(output/a['path']) != a['sha256'] for a in done['output_artifacts'])
            or any(sha256(r['checkpoint']) != r['checkpoint_sha256'] for r in done['records'])): raise ValueError('Completed full-training artifacts changed')
        package_results(output, done); return done
    print('Mandatory synthetic GPU backward, hidden-value, sampler and resume checks before real targets...', flush=True)
    atomic_json(output/'runtime_contracts.json', runtime_checks(torch, p))
    from multistation_dataset import MultistationMaskedDataset
    from multistation_scaling import MultistationScaler
    print('GPU checks passed. Loading only frozen TRAIN source CSVs; validation/final-test remain sealed.', flush=True)
    base = MultistationMaskedDataset(root, 'train')
    if base.examples != meta.examples or sorted(base.stations) != p['train_station_ids']: raise ValueError('Loaded TRAIN metadata differs')
    scaler = MultistationScaler.from_train_report(payload, p['scaler_candidate']); gate = TrainTargets(base, base.loss_targets_at); records = []
    with patch.object(base, 'loss_targets_at', side_effect=gate), patch.object(MultistationMaskedDataset, '__getitem__', side_effect=PermissionError('Use explicit TRAIN target gate')):
        for kind in MODELS:
            records.append(train_one(torch, base, scaler, batches, kind, p, protocol_sha, sha256(output/'identity.json'), output))
            atomic_json(output/'progress.json', {'completed_models': len(records), 'records': records, 'validation_used': False, 'final_test_used': False})
            print(f'FULL TRAIN committed: {len(records)}/4 terminal models.', flush=True)
    if [r['model'] for r in records] != list(MODELS) or any(r['step'] != 20000 for r in records): raise ValueError('Incomplete full training')
    atomic_json(output/'target_access_summary.json', {'train_target_requests_this_process': gate.calls,
        'expected_retained_target_exposures': 160000, 'train_station_ids': p['train_station_ids'],
        'target_requests_include_recomputed_uncommitted_work': True, 'sampling_with_replacement': True,
        'all_49652_masks_exhaustively_visited_claimed': False, 'validation_used': False, 'final_test_used': False})
    report = {'status': 'completed_four_arch_full_training_v1', 'identity_sha256': sha256(output/'identity.json'),
        'protocol_sha256': protocol_sha, 'environment': environment, 'completed_model_count': 4, 'optimizer_steps_per_model': 20000,
        'total_retained_optimizer_steps': sum(r['step'] for r in records), 'records': records,
        'train_station_ids': p['train_station_ids'], 'scaler_report_sha256': p['scaler_report_sha256'],
        'fusion_transfer_sha256': p['fusion_transfer_sha256'], 'development_report_sha256': p['development_report_sha256'],
        'fresh_weights': True, 'terminal_checkpoints_only': True, 'final_full_training_completed': True,
        'heldout_inference_performed': False, 'validation_used': False, 'final_test_used': False,
        'final_test_access_permitted': False, 'final_freeze_manifest_created': False,
        'calibration_transfer_requires_evaluation': True, 'improved_accuracy_demonstrated': False,
        'output_artifacts': [{'path': n, 'sha256': sha256(output/n)} for n in OUTPUTS],
        'report': str(output/'report.json'), 'results_archive': str(output/'results.zip')}
    atomic_json(output/'report.json', report); package_results(output, report); return report
