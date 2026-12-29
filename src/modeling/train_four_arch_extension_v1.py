"""Train two new architectures on10 FIT3+5 FIT4 scopes; all holdouts sealed."""
import json
import platform
import statistics
import time
import zipfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from station_holdout_development_v1 import read_json, sha256, digest_json, atomic_json, FoldScaler
from four_arch_training_contract_v1 import PROTOCOL_REL, MODELS, preflight, scopes_for, ScopedTargets, checkpoint_binding, validate_checkpoint

OUTPUTS = ('identity.json', 'protocol.json', 'runtime_contracts.json', 'target_access_summary.json')


def package_results(output, report):
    output = Path(output); temporary = output / 'results.zip.tmp'
    if [a['path'] for a in report['output_artifacts']] != list(OUTPUTS): raise ValueError('Training output allowlist differs')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in ('report.json', *OUTPUTS): z.write(output / name, arcname=name)
    temporary.replace(output / 'results.zip')


def summary(saved, path, resumed):
    names = ('scope_id', 'scope_kind', 'model', 'step', 'initial_state_sha256', 'model_state_sha256',
        'seen_station_counts', 'excluded_target_views', 'loss_trace', 'first_step_measurements', 'elapsed_training_seconds')
    return {**{k: saved[k] for k in names}, 'checkpoint': str(path), 'checkpoint_sha256': sha256(path), 'resumed_from_step': resumed}


def train_one(torch, base, view, scaler, batches, entry, kind, p, protocol_sha, identity_sha, output):
    from four_arch_experts_v1 import make_expert
    from multistation_torch_data import collate_masked_examples, masked_huber_loss
    from multistation_dataset import MaskedExample
    from train_interpolation_anchor_pilot_v1 import model_digest
    from station_holdout_pilot_contract_v1 import verified_checkpoint_marker
    binding = checkpoint_binding(p, entry, kind, protocol_sha, identity_sha)
    folder = Path(output) / entry['scope_id'] / kind; folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(binding['initialization_seed']); torch.cuda.manual_seed_all(binding['initialization_seed'])
    model = make_expert(kind, p['new_architecture_settings']).to('cuda:0'); initial = model_digest(model)
    marker = verified_checkpoint_marker(folder, binding); saved = None
    if marker:
        path = folder / marker['checkpoint_file']; saved = torch.load(path, map_location='cpu', weights_only=True)
        validate_checkpoint(saved, binding, batches)
        if (saved['step'] != marker['step'] or saved['initial_state_sha256'] != initial
            or model_digest(saved['model_state_dict']) != saved['model_state_sha256']
            or not all(torch.isfinite(v).all() for v in saved['model_state_dict'].values())):
            raise ValueError('Checkpoint seed/state differs')
        if saved['step'] == p['steps_per_model']:
            result = summary(saved, path, saved['step']); del model, saved; torch.cuda.empty_cache()
            print(f'{entry["scope_id"]}/{kind}: terminal checkpoint reused.', flush=True); return result
    optimizer = torch.optim.AdamW(model.parameters(), lr=p['training']['learning_rate'],
        weight_decay=p['training']['weight_decay'], foreach=False)
    step = 0; elapsed = 0.; counts = Counter(); trace = []; pending = []; measured = []
    if saved:
        model.load_state_dict(saved['model_state_dict']); optimizer.load_state_dict(saved['optimizer_state_dict'])
        torch.set_rng_state(saved['torch_rng_state']); torch.cuda.set_rng_state_all(saved['cuda_rng_state_all'])
        step, elapsed = saved['step'], saved['elapsed_training_seconds']; counts = Counter(saved['seen_station_counts'])
        trace, pending, measured = saved['loss_trace'], saved['pending_losses'], saved['first_step_measurements']
    resumed = step; del saved; started = time.perf_counter(); last_log = started; model.train()
    print(f'TRAIN {entry["scope_id"]}/{kind}: starting {step}/2000; heldout targets sealed.', flush=True)
    for position in range(step, p['steps_per_model']):
        record = batches[position]; examples = []
        for item in record['examples']:
            meta = view.metadata_at(item['view_index'])
            if any(meta[k] != item[k] for k in ('station_id', 'example_id', 'source_dataset_index')): raise ValueError('Training source crossing')
            target, mask = base.loss_targets_at(item['source_dataset_index'])
            examples.append(MaskedExample(meta, view.model_inputs_at(item['view_index']), target, mask)); counts[meta['station_id']] += 1
        batch = collate_masked_examples(examples, scaler, expected_window_family=record['window_family'])
        condition = batch.model_inputs.to('cuda:0'); target = batch.loss_targets_scaled.to('cuda:0'); mask = batch.loss_mask.to('cuda:0')
        if not torch.equal(condition[:, 10:15], mask) or not torch.all(condition[:, :5][condition[:, 5:10] == 0] == 0):
            raise AssertionError('Hidden target entered input condition')
        if position < 3:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); compute_start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True); loss = masked_huber_loss(model(condition), target, mask)
        if not torch.isfinite(loss): raise ValueError('Nonfinite training loss')
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True); optimizer.step()
        pending.append((record['window_family'], float(loss.detach().cpu()))); step = position + 1
        if torch.cuda.max_memory_allocated() > p['training']['memory_cap_bytes']: raise RuntimeError('Fixed memory cap exceeded; stop without changing architecture')
        if position < 3:
            torch.cuda.synchronize(); seconds = time.perf_counter() - compute_start
            measured.append({'step': step, 'family': record['window_family'], 'optimizer_inclusive_compute_seconds': seconds,
                'peak_allocated_bytes': torch.cuda.max_memory_allocated()})
            print(f'PROFILE {kind} step{step}: {seconds:.3f}s, {torch.cuda.max_memory_allocated()/1048576:.1f}MiB.', flush=True)
            if seconds > p['training']['first_step_seconds_cap']: raise RuntimeError('Compute budget gate exceeded; no silent training changes')
        if step % 50 == 0:
            trace.append({'step': step, 'mean_training_huber': statistics.fmean(v for f, v in pending),
                'by_family': {f: statistics.fmean(v for family, v in pending if family == f) for f in ('short', 'medium', 'long') if any(family == f for family, v in pending)}})
            pending.clear()
        now = time.perf_counter()
        if step % 50 == 0 or now - last_log >= 30:
            print(f'{entry["scope_id"]}/{kind}: {step}/2000; elapsed {(elapsed+now-started)/60:.1f}min.', flush=True); last_log = now
        del batch, examples, condition, target, mask, loss
        if step % 250 == 0:
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            if not all(torch.isfinite(v).all() for v in state.values()): raise ValueError('Nonfinite model state')
            saved = {**binding, 'step': step, 'initial_state_sha256': initial, 'model_state_dict': state,
                'model_state_sha256': model_digest(state), 'optimizer_state_dict': optimizer.state_dict(),
                'torch_rng_state': torch.get_rng_state(), 'cuda_rng_state_all': torch.cuda.get_rng_state_all(),
                'seen_station_counts': dict(counts), 'excluded_target_views': 0, 'loss_trace': trace,
                'pending_losses': pending, 'first_step_measurements': measured, 'elapsed_training_seconds': elapsed + time.perf_counter() - started}
            validate_checkpoint(saved, binding, batches)
            path = folder / f'checkpoint_{step:07d}.pt'; temporary = path.with_suffix('.pt.tmp')
            torch.save(saved, temporary); temporary.replace(path)
            atomic_json(folder / 'latest.json', {'binding_sha256': digest_json(binding), 'step': step,
                'checkpoint_file': path.name, 'checkpoint_sha256': sha256(path), 'model_state_sha256': saved['model_state_sha256']})
            if step == p['steps_per_model']: result = summary(saved, path, resumed)
            del saved, state
    del model, optimizer; torch.cuda.empty_cache(); return result


def run(root, payload, output_dir, *, preflight_only=False):
    root, payload, runs = Path(root).resolve(), Path(payload).resolve(), Path(output_dir).resolve()
    print('Four-architecture extension: checking15 station-disjoint training scopes; no holdout inference.', flush=True)
    p, metadata_scopes = preflight(root, payload)
    if preflight_only: return {'status': 'passed_four_arch_extension_preflight_v1', 'scope_count': 15, 'planned_models': 30, 'optimizer_steps_executed': 0}
    import numpy as np
    import torch
    from four_arch_experts_v1 import run_contract_checks
    from multistation_dataset import MultistationMaskedDataset
    from hybrid_nested_data_v1 import Fit3Scaler
    environment = {'python': platform.python_version(), 'numpy': np.__version__, 'torch': str(torch.__version__),
        'cuda': torch.version.cuda, 'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    if (not environment['python'].startswith('3.13.') or environment['numpy'] != '2.1.3'
        or environment['torch'].split('+')[0] != '2.11.0' or environment['gpu_name'] != 'Tesla T4'):
        raise RuntimeError('Use existing Colab Python3.13.x/NumPy2.1.3/Torch2.11.0/TeslaT4; do not pip-change Torch/CUDA')
    torch.set_num_threads(2); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    protocol_sha = sha256(payload / PROTOCOL_REL); output = runs / ('four_arch_extension_training_v1_' + protocol_sha[:12])
    if root == output or root in output.parents or payload == output or payload in output.parents: raise ValueError('Output must be separate')
    identity = {'contract_id': 'four_arch_extension_training_run_v1', 'protocol_sha256': protocol_sha,
        'payload_manifest_sha256': sha256(payload / 'payload_manifest.json'), 'environment': environment}
    if (output / 'identity.json').exists() and read_json(output / 'identity.json') != identity: raise ValueError('Run identity differs')
    if not (output / 'identity.json').exists(): atomic_json(output / 'identity.json', identity)
    if not (output / 'protocol.json').exists(): (output / 'protocol.json').write_bytes((payload / PROTOCOL_REL).read_bytes())
    if (output / 'protocol.json').read_bytes() != (payload / PROTOCOL_REL).read_bytes(): raise ValueError('Output protocol copy changed')
    identity_sha = sha256(output / 'identity.json')
    if (output / 'report.json').exists():
        report = read_json(output / 'report.json')
        if report['status'] != 'completed_four_arch_extension_training_v1' or report['identity_sha256'] != identity_sha: raise ValueError('Completed report identity differs')
        if any(sha256(output / a['path']) != a['sha256'] for a in report['output_artifacts']): raise ValueError('Completed report artifact changed')
        if len(report['records']) != 30 or any(sha256(r['checkpoint']) != r['checkpoint_sha256'] for r in report['records']): raise ValueError('Completed checkpoints changed')
        package_results(output, report); return report
    print('Running mandatory GPU shape/backward/hidden-value/anchor checks for both new architectures...', flush=True)
    runtime = run_contract_checks(torch, p['new_architecture_settings'], p['window_lengths'])
    atomic_json(output / 'runtime_contracts.json', runtime)
    print('Runtime checks passed. Loading TRAIN; only selected FIT3/FIT4 targets may enter loss.', flush=True)
    base = MultistationMaskedDataset(root, 'train'); scopes = scopes_for(base, root, payload, p)
    gate = ScopedTargets(base, base.loss_targets_at); results = []
    with patch.object(base, 'loss_targets_at', side_effect=gate), patch.object(MultistationMaskedDataset, '__getitem__', side_effect=PermissionError('Use explicit FIT target gate')):
        for number, entry in enumerate(p['scopes'], 1):
            view = scopes[entry['scope_id']]; gate.select(view)
            print(f'SCOPE {number}/15: {entry["scope_id"]}; constructing role-bound scaler.', flush=True)
            if entry['kind'] == 'fit3': scaler = Fit3Scaler.from_report(payload / entry['scaler'], view, entry['scaler_sha256'])
            else: scaler = FoldScaler.from_report(payload / entry['scaler'], view, 'robust_iqr_global_pooled', expected_sha256=entry['scaler_sha256'])
            batches = read_json(payload / entry['schedule'])['batches']
            for kind in MODELS:
                results.append(train_one(torch, base, view, scaler, batches, entry, kind, p, protocol_sha, identity_sha, output))
                atomic_json(output / 'progress.json', {'completed_models': len(results), 'records': results, 'heldout_targets_accessed': False})
                print(f'COMPLETED {len(results)}/30 models; checkpoint committed to Drive.', flush=True)
            gate.seal()
    if {(r['scope_id'], r['model']) for r in results} != {(e['scope_id'], m) for e in p['scopes'] for m in MODELS}:
        raise ValueError('Incomplete model grid')
    atomic_json(output / 'target_access_summary.json', {'fit_target_requests_this_process': gate.calls,
        'selected_scope_source_index_sha256': {key: digest_json(list(view.source_indices)) for key, view in scopes.items()},
        'excluded_station_target_views': 0, 'heldout_inference_performed': False, 'validation_used': False, 'final_test_used': False})
    report = {'status': 'completed_four_arch_extension_training_v1', 'identity_sha256': identity_sha, 'protocol_sha256': protocol_sha,
        'environment': environment, 'completed_model_count': 30, 'fit3_model_count': 20, 'fit4_model_count': 10,
        'optimizer_steps_per_model': 2000, 'total_retained_optimizer_steps': sum(r['step'] for r in results), 'records': results,
        'four_distinct_families_planned': p['four_distinct_families'], 'new_architectures_trained': list(MODELS),
        'heldout_targets_accessed': False, 'heldout_inference_performed': False, 'hybrid_weights_fitted': False,
        'final_full_training_completed': False, 'validation_used': False, 'final_test_used': False,
        'output_artifacts': [{'path': name, 'sha256': sha256(output / name)} for name in OUTPUTS],
        'report': str(output / 'report.json'), 'results_archive': str(output / 'results.zip')}
    atomic_json(output / 'report.json', report); package_results(output, report); return report
