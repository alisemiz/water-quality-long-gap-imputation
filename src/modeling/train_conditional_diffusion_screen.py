"""Train the fixed-budget diffusion candidate and matched TCN on train only.

This runner never constructs validation or final-test datasets. It persists a
shared train-only index schedule and resumable checkpoints for both models.
Florida inference and scoring are deliberately separate later stages.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch


PROTOCOL_REL = Path("configs/modeling/generative_diffusion_protocol_v1.json")
PROFILE_ID = "train_only_conditional_diffusion_profile_v1"
RUN_ID = "conditional_diffusion_matched_train_screen_v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _atomic_checkpoint(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def _tensor_state_sha256(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _training_code_hashes(root: Path) -> dict[str, str]:
    paths = {
        "trainer": root / "src/modeling/train_conditional_diffusion_screen.py",
        "diffusion_model": root / "src/modeling/multistation_conditional_diffusion.py",
        "control_model": root / "src/modeling/multistation_control_tcn.py",
        "torch_data": root / "src/modeling/multistation_torch_data.py",
        "scaler": root / "src/modeling/multistation_scaling.py",
        "dataset": root / "src/modeling/multistation_dataset.py",
    }
    return {name: _sha256(path) for name, path in paths.items()}


def _configure_determinism() -> None:
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def _validate_profile(profile: dict, *, root: Path, protocol: dict) -> None:
    expected = {
        "diagnostic_id": PROFILE_ID,
        "status": "completed_train_only_conditional_diffusion_profile",
        "role_loaded": "train",
        "optimizer_steps": 0,
        "model_weights_updated": False,
        "validation_dataset_constructed": False,
        "final_test_dataset_constructed": False,
        "final_test_used": False,
    }
    mismatches = {key: (value, profile.get(key)) for key, value in expected.items() if profile.get(key) != value}
    if mismatches:
        raise ValueError(f"Train-only profile did not pass its role/update gate: {mismatches}")

    training = protocol["training"]
    sampling = protocol["sampling_and_quantiles"]
    objective = protocol["diffusion_objective"]
    if profile.get("batch_size") != int(training["batch_size"]):
        raise ValueError("Profile batch size differs from the current training protocol")
    if profile.get("training_optimizer_steps_proposed") != int(training["optimizer_steps"]):
        raise ValueError("Profile optimizer-step budget differs from the current training protocol")
    if profile.get("evaluation_draw_count_proposed") != int(sampling["samples_per_validation_example"]):
        raise ValueError("Profile sample count differs from the current protocol")
    if profile.get("evaluation_diffusion_steps_proposed") != int(objective["training_steps"]):
        raise ValueError("Profile diffusion-step count differs from the current protocol")
    if profile.get("diffusion_steps") != int(objective["training_steps"]):
        raise ValueError("Profile training diffusion-step count differs from the current protocol")
    if profile.get("beta_schedule") != str(objective["beta_schedule"]):
        raise ValueError("Profile beta schedule differs from the current protocol")
    if not math.isclose(float(profile.get("beta_start", math.nan)), float(objective["beta_start"])):
        raise ValueError("Profile beta_start differs from the current protocol")
    if not math.isclose(float(profile.get("beta_end", math.nan)), float(objective["beta_end"])):
        raise ValueError("Profile beta_end differs from the current protocol")
    if profile.get("device") != "cuda":
        raise ValueError("Profile did not run on CUDA")
    if profile.get("protocol_id") != protocol.get("protocol_id"):
        raise ValueError("Profile and training protocol IDs differ")
    if profile.get("diffusion_model_id") != protocol["candidate_model"].get("model_id"):
        raise ValueError("Profile diffusion model ID differs from the training protocol")
    if profile.get("matched_control_model_id") != protocol["matched_deterministic_control"].get("model_id"):
        raise ValueError("Profile control model ID differs from the training protocol")
    if profile.get("receptive_field_steps") != int(protocol["candidate_model"]["backbone"]["theoretical_receptive_field_steps"]):
        raise ValueError("Profile receptive field differs from the training protocol")

    expected_code_hashes = {
        "profile_script_sha256": root / "src/modeling/profile_train_only_conditional_diffusion.py",
        "diffusion_model_code_sha256": root / "src/modeling/multistation_conditional_diffusion.py",
        "control_model_code_sha256": root / "src/modeling/multistation_control_tcn.py",
    }
    for field, path in expected_code_hashes.items():
        if profile.get(field) != _sha256(path):
            raise ValueError(f"Profile {field} does not match the code in this project")

    family_safe = profile.get("safe_sample_chunk_sizes_by_family", {})
    chosen_chunk = profile.get("recommended_sample_chunk_size_by_memory")
    if chosen_chunk is None or any(chosen_chunk not in family_safe.get(family, []) for family in ("short", "medium", "long")):
        raise ValueError("No common memory-safe sample chunk size was established by the profile")
    if chosen_chunk != 8:
        raise ValueError("This reviewed run expects the profiled largest safe chunk size of 8")
    if profile.get("full_florida_evaluation_runtime_estimate_seconds_recommended_chunk") is None:
        raise ValueError("Profile is missing its full Florida runtime estimate")


def _model_and_optimizer(model_kind: str, model_protocol: dict, objective: dict, training: dict, device):
    from multistation_conditional_diffusion import MaskConditionedResidualDilatedDiffusion
    from multistation_control_tcn import MaskConditionedResidualDilatedTCN

    backbone = model_protocol["backbone"]
    common = {
        "base_channels": int(backbone["base_channels"]),
        "groups": int(backbone["normalization_groups"]),
        "dilations": tuple(int(value) for value in backbone["dilations"]),
    }
    if model_kind == "diffusion":
        model = MaskConditionedResidualDilatedDiffusion(
            **common,
            diffusion_steps=int(objective["training_steps"]),
            beta_start=float(objective["beta_start"]),
            beta_end=float(objective["beta_end"]),
            timestep_embedding_dim=int(model_protocol["diffusion_step_embedding_dim"]),
        )
    else:
        model = MaskConditionedResidualDilatedTCN(**common)
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    return model, optimizer


def _checkpoint_state(
    *, model_kind, model, optimizer, step, total_steps, run_id, schedule_sha256,
    protocol_sha256, profile_sha256, scaler_sha256, device, noise_generator,
    loss_trace, elapsed_seconds,
) -> dict:
    model_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    return {
        "checkpoint_contract_id": "conditional_diffusion_matched_train_checkpoint_v1",
        "run_id": run_id,
        "model_kind": model_kind,
        "step": int(step),
        "total_steps": int(total_steps),
        "schedule_sha256": schedule_sha256,
        "protocol_sha256": protocol_sha256,
        "profile_sha256": profile_sha256,
        "scaler_train_report_sha256": scaler_sha256,
        "model_state_dict": model_state,
        "model_state_sha256": _tensor_state_sha256(model_state),
        "optimizer_state_dict": optimizer.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        "noise_generator_state": noise_generator.get_state() if noise_generator is not None else None,
        "loss_trace": loss_trace,
        "elapsed_training_seconds": float(elapsed_seconds),
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _train_one(
    *, model_kind, candidate_id, train_dataset, schedule, schedule_sha256, scaler,
    protocol, profile_sha256, run_dir, run_manifest, device, resume,
) -> dict:
    from multistation_conditional_diffusion import DIFFUSION_MODEL_ID
    from multistation_control_tcn import CONTROL_MODEL_ID
    from multistation_torch_data import collate_masked_examples, masked_huber_loss

    training = protocol["training"]
    model_protocol = protocol["candidate_model"]
    objective = protocol["diffusion_objective"]
    total_steps = int(training["optimizer_steps"])
    checkpoint_interval = int(training["checkpoint_interval_steps"])
    trace_interval = int(training["loss_trace_interval_steps"])
    model_seed = int(training["training_seed"])
    noise_seed = int(training["diffusion_noise_seed"])
    torch.manual_seed(model_seed)
    torch.cuda.manual_seed_all(model_seed)
    model, optimizer = _model_and_optimizer(model_kind, model_protocol, objective, training, device)
    noise_generator = torch.Generator(device=device).manual_seed(noise_seed) if model_kind == "diffusion" else None
    checkpoint_path = run_dir / model_kind / "latest_checkpoint.pt"
    model_dir = run_dir / model_kind
    model_dir.mkdir(parents=True, exist_ok=True)
    loss_trace: list[dict] = []
    completed_step = 0
    elapsed_before_resume = 0.0

    if resume and checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        required = {
            "checkpoint_contract_id": "conditional_diffusion_matched_train_checkpoint_v1",
            "run_id": run_manifest["run_id"],
            "model_kind": model_kind,
            "total_steps": total_steps,
            "schedule_sha256": schedule_sha256,
            "protocol_sha256": run_manifest["protocol_sha256"],
            "profile_sha256": profile_sha256,
            "scaler_train_report_sha256": scaler.train_report_sha256,
        }
        mismatches = {key: (value, checkpoint.get(key)) for key, value in required.items() if checkpoint.get(key) != value}
        if mismatches:
            raise ValueError(f"Checkpoint identity mismatch for {model_kind}: {mismatches}")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        completed_step = int(checkpoint["step"])
        elapsed_before_resume = float(checkpoint.get("elapsed_training_seconds", 0.0))
        loss_trace = list(checkpoint.get("loss_trace", []))
        torch.set_rng_state(checkpoint["torch_rng_state"])
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
        if noise_generator is not None:
            noise_generator.set_state(checkpoint["noise_generator_state"])
        if not 0 <= completed_step <= total_steps:
            raise ValueError(f"Checkpoint step out of range for {model_kind}: {completed_step}")
        actual_checkpoint_sha = _sha256(checkpoint_path)
        actual_state_sha = _tensor_state_sha256(checkpoint["model_state_dict"])
        if actual_state_sha != checkpoint.get("model_state_sha256"):
            raise ValueError(f"Checkpoint model-state hash mismatch for {model_kind}")
        run_manifest["model_status"][model_kind] = "completed" if completed_step == total_steps else "running"
        run_manifest["completed_optimizer_steps"][model_kind] = completed_step
        run_manifest["checkpoint_sha256"][model_kind] = actual_checkpoint_sha
        run_manifest["model_state_sha256"][model_kind] = actual_state_sha
        run_manifest["training_wall_seconds_so_far"][model_kind] = elapsed_before_resume
        _atomic_json(run_dir / "run_manifest.json", run_manifest)
    elif resume and run_manifest["model_status"].get(model_kind) == "completed":
        raise ValueError(f"Run manifest says {model_kind} is complete but its checkpoint is missing")

    model.train()
    pending_losses: list[float] = []
    started = time.perf_counter()
    for step_number in range(completed_step + 1, total_steps + 1):
        scheduled = schedule[step_number - 1]
        examples = [train_dataset[index] for index in scheduled.example_indices]
        batch = collate_masked_examples(examples, scaler, expected_window_family=scheduled.window_family)
        condition = batch.model_inputs.to(device)
        targets = batch.loss_targets_scaled.to(device)
        loss_mask = batch.loss_mask.to(device)
        optimizer.zero_grad(set_to_none=True)
        if model_kind == "diffusion":
            loss = model.training_loss(
                condition,
                targets,
                loss_mask,
                generator=noise_generator,
            )
        else:
            predictions = model(condition)
            loss = masked_huber_loss(predictions, targets, loss_mask, delta=1.0)
        if not torch.isfinite(loss).item():
            raise ValueError(f"Nonfinite train loss for {model_kind} at optimizer step {step_number}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(training["gradient_clip_global_norm"]), error_if_nonfinite=True
        )
        optimizer.step()
        pending_losses.append(float(loss.detach().cpu().item()))

        if step_number % trace_interval == 0 or step_number == total_steps:
            trace = {
                "step": step_number,
                "mean_train_loss": statistics.fmean(pending_losses),
                "loss_type": "masked_epsilon_mse" if model_kind == "diffusion" else "balanced_masked_huber",
                "window_family_counts": {
                    family: sum(schedule[i].window_family == family for i in range(max(0, step_number - trace_interval), step_number))
                    for family in ("short", "medium", "long")
                },
            }
            loss_trace.append(trace)
            pending_losses.clear()
            print(f"{model_kind}: step {step_number}/{total_steps}, train loss={trace['mean_train_loss']:.6f}")

        del examples, batch, condition, targets, loss_mask, loss
        if step_number % checkpoint_interval == 0 or step_number == total_steps:
            elapsed = elapsed_before_resume + time.perf_counter() - started
            state = _checkpoint_state(
                model_kind=model_kind,
                model=model,
                optimizer=optimizer,
                step=step_number,
                total_steps=total_steps,
                run_id=run_manifest["run_id"],
                schedule_sha256=schedule_sha256,
                protocol_sha256=run_manifest["protocol_sha256"],
                profile_sha256=profile_sha256,
                scaler_sha256=scaler.train_report_sha256,
                device=device,
                noise_generator=noise_generator,
                loss_trace=loss_trace,
                elapsed_seconds=elapsed,
            )
            _atomic_checkpoint(checkpoint_path, state)
            run_manifest["model_status"][model_kind] = "completed" if step_number == total_steps else "running"
            run_manifest["completed_optimizer_steps"][model_kind] = step_number
            run_manifest["checkpoint_sha256"][model_kind] = _sha256(checkpoint_path)
            run_manifest["model_state_sha256"][model_kind] = state["model_state_sha256"]
            run_manifest["training_wall_seconds_so_far"][model_kind] = elapsed
            _atomic_json(run_dir / "run_manifest.json", run_manifest)

    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "model_kind": model_kind,
        "candidate_id": candidate_id,
        "model_id": DIFFUSION_MODEL_ID if model_kind == "diffusion" else CONTROL_MODEL_ID,
        "status": "completed_fixed_step_train_only",
        "optimizer_steps": total_steps,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "model_state_sha256": run_manifest["model_state_sha256"][model_kind],
        "training_wall_seconds": run_manifest["training_wall_seconds_so_far"][model_kind],
        "validation_loaded": False,
        "final_test_loaded": False,
    }


def _validate_prediction_pipeline_profile(
    profile: dict, *, memory_profile_path: Path, protocol_path: Path, root: Path, protocol: dict
) -> None:
    expected = {
        "diagnostic_id": "train_only_prediction_pipeline_profile_v1",
        "status": "completed_train_only_prediction_pipeline_profile",
        "role_loaded": "train",
        "optimizer_steps": 0,
        "model_weights_updated": False,
        "validation_dataset_constructed": False,
        "validation_targets_accessed": False,
        "final_test_dataset_constructed": False,
        "final_test_used": False,
        "memory_safe_for_all_families": True,
    }
    mismatches = {key: (value, profile.get(key)) for key, value in expected.items() if profile.get(key) != value}
    if mismatches:
        raise ValueError(f"Prediction pipeline profile did not pass its train-only gate: {mismatches}")
    if profile.get("protocol_sha256") != _sha256(protocol_path):
        raise ValueError("Prediction pipeline profile was produced with a different protocol file")
    if profile.get("memory_profile_sha256") != _sha256(memory_profile_path):
        raise ValueError("Prediction pipeline profile refers to a different memory profile")
    memory_profile = json.loads(memory_profile_path.read_text(encoding="utf-8"))
    if profile.get("device_name") != memory_profile.get("device_name"):
        raise ValueError("Prediction pipeline profile device differs from the memory profile device")
    if profile.get("protocol_id") != protocol.get("protocol_id"):
        raise ValueError("Prediction pipeline profile protocol ID differs")
    if profile.get("batch_size") != int(protocol["training"]["batch_size"]):
        raise ValueError("Prediction pipeline profile batch size differs from the training protocol")
    if profile.get("samples_per_example") != int(protocol["sampling_and_quantiles"]["samples_per_validation_example"]):
        raise ValueError("Prediction pipeline profile sample count differs")
    if profile.get("sample_chunk_size") != 8:
        raise ValueError("Prediction pipeline profile did not use the reviewed sample chunk size")
    if float(profile.get("projected_prediction_generation_runtime_seconds_total", 0)) <= 0:
        raise ValueError("Prediction pipeline profile has no positive full-role runtime projection")
    model_dir = root / "src/modeling"
    expected_hashes = {
        "profile_script_sha256": model_dir / "profile_train_only_prediction_pipeline.py",
        "prediction_generator_sha256": model_dir / "generate_conditional_diffusion_predictions.py",
        "diffusion_model_code_sha256": model_dir / "multistation_conditional_diffusion.py",
        "control_model_code_sha256": model_dir / "multistation_control_tcn.py",
        "torch_data_code_sha256": model_dir / "multistation_torch_data.py",
        "scaler_code_sha256": model_dir / "multistation_scaling.py",
        "dataset_code_sha256": model_dir / "multistation_dataset.py",
    }
    for field, path in expected_hashes.items():
        if profile.get(field) != _sha256(path):
            raise ValueError(f"Prediction pipeline profile {field} differs from current source")


def run(
    root: Path,
    output_dir: Path,
    profile_report_path: Path,
    pipeline_profile_path: Path,
    resume_run_dir: Path | None = None,
) -> dict:
    root = root.resolve()
    output_dir = output_dir.resolve()
    protocol_path = root / PROTOCOL_REL
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    profile = json.loads(profile_report_path.read_text(encoding="utf-8"))
    pipeline_profile = json.loads(pipeline_profile_path.read_text(encoding="utf-8"))
    _validate_profile(profile, root=root, protocol=protocol)
    _validate_prediction_pipeline_profile(
        pipeline_profile,
        memory_profile_path=profile_report_path,
        protocol_path=protocol_path,
        root=root,
        protocol=protocol,
    )
    if not torch.cuda.is_available():
        raise RuntimeError("This trainer requires the profiled CUDA runtime.")

    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    from multistation_dataset import MultistationMaskedDataset
    from multistation_scaling import MultistationScaler
    from multistation_torch_data import (
        build_balanced_index_schedule,
        load_index_schedule_manifest,
        write_index_schedule_manifest,
    )

    _configure_determinism()
    device = torch.device("cuda")
    training = protocol["training"]
    batch_size = int(training["batch_size"])
    total_steps = int(training["optimizer_steps"])
    scaler_id = str(protocol["primary_scaler"]["candidate_id"])
    scaler = MultistationScaler.from_train_report(root, scaler_id)
    train_dataset = MultistationMaskedDataset(root, "train")
    if train_dataset.role != "train":
        raise RuntimeError("Training is restricted to the train role")
    if profile.get("scaler_train_report_sha256") != scaler.train_report_sha256:
        raise ValueError("Memory profile scaler report hash differs from the current train-only scaler")
    if pipeline_profile.get("scaler_train_report_sha256") != scaler.train_report_sha256:
        raise ValueError("Prediction pipeline profile scaler report hash differs")
    if profile.get("train_example_count") != len(train_dataset) or pipeline_profile.get("train_example_count") != len(train_dataset):
        raise ValueError("Train-only profile example count differs from the current train data")
    current_train_stations = sorted(train_dataset.stations)
    if profile.get("station_ids") != current_train_stations or pipeline_profile.get("station_ids") != current_train_stations:
        raise ValueError("Train-only profile station list differs from the current train data")

    profile_sha256 = _sha256(profile_report_path)
    protocol_sha256 = _sha256(protocol_path)
    if resume_run_dir is None:
        run_id = f"{RUN_ID}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        run_dir = output_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        schedule_path = run_dir / "train_index_schedule.json"
        schedule = build_balanced_index_schedule(
            train_dataset,
            batch_size=batch_size,
            num_batches=total_steps,
            seed=int(training["sampler_seed"]),
        )
        schedule_manifest = write_index_schedule_manifest(
            schedule_path,
            train_dataset,
            schedule,
            batch_size=batch_size,
            seed=int(training["sampler_seed"]),
        )
        schedule_sha256 = _sha256(schedule_path)
        run_manifest = {
            "run_id": run_id,
            "status": "training_train_role_only",
            "project_root": str(root),
            "protocol_sha256": protocol_sha256,
            "training_code_sha256": _training_code_hashes(root),
            "profile_sha256": profile_sha256,
            "profile_report_path": str(profile_report_path.resolve()),
            "profile_protocol_sha256": profile.get("protocol_sha256"),
            "pipeline_profile_sha256": _sha256(pipeline_profile_path),
            "pipeline_profile_path": str(pipeline_profile_path.resolve()),
            "scaler_id": scaler_id,
            "scaler_train_report_sha256": scaler.train_report_sha256,
            "split_id": train_dataset.split_manifest["split_id"],
            "mask_plan_id": train_dataset.mask_manifest["mask_plan_id"],
            "role_loaded": "train",
            "train_example_count": len(train_dataset),
            "device": str(device),
            "device_name": torch.cuda.get_device_name(0),
            "batch_size": batch_size,
            "optimizer_steps_per_model": total_steps,
            "optimizer": training["optimizer"],
            "learning_rate": training["learning_rate"],
            "weight_decay": training["weight_decay"],
            "gradient_clip_global_norm": training["gradient_clip_global_norm"],
            "precision": training["precision"],
            "tf32": training["tf32"],
            "sampler_seed": training["sampler_seed"],
            "training_seed": training["training_seed"],
            "diffusion_noise_seed": training["diffusion_noise_seed"],
            "schedule_path": str(schedule_path),
            "schedule_sha256": schedule_sha256,
            "schedule_id": schedule_manifest["schedule_id"],
            "schedule_family_batch_counts": schedule_manifest["family_batch_counts"],
            "train_source_csv_sha256_by_station": schedule_manifest["source_csv_sha256_by_station"],
            "train_mask_jsonl_sha256_by_station": schedule_manifest["train_mask_jsonl_sha256_by_station"],
            "sampler_only_runtime_estimate_seconds": profile["full_florida_evaluation_runtime_estimate_seconds_recommended_chunk"],
            "projected_prediction_generation_runtime_seconds": pipeline_profile["projected_prediction_generation_runtime_seconds_total"],
            "model_status": {"diffusion": "pending", "control": "pending"},
            "completed_optimizer_steps": {"diffusion": 0, "control": 0},
            "checkpoint_sha256": {},
            "model_state_sha256": {},
            "training_wall_seconds_so_far": {},
            "validation_dataset_constructed": False,
            "validation_targets_loaded": False,
            "final_test_dataset_constructed": False,
            "final_test_used": False,
            "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        _atomic_json(run_dir / "run_manifest.json", run_manifest)
    else:
        run_dir = resume_run_dir.resolve()
        run_manifest_path = run_dir / "run_manifest.json"
        run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        for key, expected in (
            ("protocol_sha256", protocol_sha256),
            ("training_code_sha256", _training_code_hashes(root)),
            ("profile_sha256", profile_sha256),
            ("pipeline_profile_sha256", _sha256(pipeline_profile_path)),
            ("scaler_train_report_sha256", scaler.train_report_sha256),
            ("role_loaded", "train"),
            ("optimizer_steps_per_model", total_steps),
        ):
            if run_manifest.get(key) != expected:
                raise ValueError(f"Resume run manifest {key} mismatch")
        schedule_path = Path(run_manifest["schedule_path"])
        schedule, schedule_manifest = load_index_schedule_manifest(schedule_path, train_dataset)
        schedule_sha256 = _sha256(schedule_path)
        if schedule_sha256 != run_manifest.get("schedule_sha256"):
            raise ValueError("Saved train schedule SHA-256 differs from the run manifest")
        if schedule_manifest.get("seed") != int(training["sampler_seed"]):
            raise ValueError("Saved train schedule seed differs from the training protocol")
        if schedule_manifest.get("batch_size") != batch_size:
            raise ValueError("Saved train schedule batch size differs from the training protocol")

    if len(schedule) != total_steps:
        raise ValueError(f"Train schedule has {len(schedule)} batches; protocol requires {total_steps}")
    candidate_ids = {
        "diffusion": str(protocol["candidate_model"]["model_id"]),
        "control": str(protocol["matched_deterministic_control"]["model_id"]),
    }
    result: dict[str, dict] = {}
    for model_kind in ("diffusion", "control"):
        if run_manifest["model_status"].get(model_kind) == "completed":
            checkpoint_path = run_dir / model_kind / "latest_checkpoint.pt"
            if not checkpoint_path.exists() or _sha256(checkpoint_path) != run_manifest["checkpoint_sha256"].get(model_kind):
                raise ValueError(f"Completed {model_kind} checkpoint is missing or has changed")
            result[model_kind] = {
                "model_kind": model_kind,
                "candidate_id": candidate_ids[model_kind],
                "status": "completed_fixed_step_train_only",
                "optimizer_steps": total_steps,
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_sha256": _sha256(checkpoint_path),
                "model_state_sha256": run_manifest["model_state_sha256"][model_kind],
                "training_wall_seconds": run_manifest["training_wall_seconds_so_far"][model_kind],
                "validation_loaded": False,
                "final_test_loaded": False,
            }
            continue
        result[model_kind] = _train_one(
            model_kind=model_kind,
            candidate_id=candidate_ids[model_kind],
            train_dataset=train_dataset,
            schedule=schedule,
            schedule_sha256=schedule_sha256,
            scaler=scaler,
            protocol=protocol,
            profile_sha256=profile_sha256,
            run_dir=run_dir,
            run_manifest=run_manifest,
            device=device,
            resume=resume_run_dir is not None,
        )
    run_manifest["status"] = "completed_fixed_step_train_only"
    run_manifest["model_status"] = {"diffusion": "completed", "control": "completed"}
    run_manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _atomic_json(run_dir / "run_manifest.json", run_manifest)
    summary = {
        "status": run_manifest["status"],
        "run_dir": str(run_dir),
        "role_loaded": "train",
        "device_name": run_manifest["device_name"],
        "optimizer_steps_per_model": total_steps,
        "projected_prediction_generation_runtime_seconds": pipeline_profile["projected_prediction_generation_runtime_seconds_total"],
        "models": result,
        "validation_dataset_constructed": False,
        "validation_targets_loaded": False,
        "final_test_dataset_constructed": False,
        "final_test_used": False,
        "run_manifest": str(run_dir / "run_manifest.json"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/content/CEVRE_PRO_modeling_v1"))
    parser.add_argument("--output-dir", type=Path, default=Path("/content/drive/MyDrive/CEVRE_PRO_COLAB_RUNS"))
    parser.add_argument("--profile-report", type=Path, required=True)
    parser.add_argument("--pipeline-profile", type=Path, required=True)
    parser.add_argument("--resume-run-dir", type=Path)
    args = parser.parse_args()
    run(args.root, args.output_dir, args.profile_report, args.pipeline_profile, args.resume_run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
