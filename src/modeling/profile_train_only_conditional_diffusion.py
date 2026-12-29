"""Profile the conditional diffusion candidate on train-only V1 batches.

This command performs forward/backward memory and wall-time measurements plus
random-weight DDPM sampling-throughput measurements. It deliberately applies
zero optimizer updates and never constructs validation or final-test datasets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import torch


PROFILE_ID = "train_only_conditional_diffusion_profile_v1"
PROTOCOL_REL = Path("configs/modeling/generative_diffusion_protocol_v1.json")
MODEL_REL = Path("src/modeling/multistation_conditional_diffusion.py")
CONTROL_REL = Path("src/modeling/multistation_control_tcn.py")
SCRIPT_REL = Path("src/modeling/profile_train_only_conditional_diffusion.py")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _memory_peak(device: torch.device) -> tuple[int | None, int | None]:
    if device.type != "cuda":
        return None, None
    return int(torch.cuda.max_memory_allocated(device)), int(torch.cuda.max_memory_reserved(device))


def _reset_peak_memory(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _assert_finite_gradients(model: torch.nn.Module, label: str) -> None:
    missing = []
    nonfinite = []
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            missing.append(name)
        elif not torch.isfinite(parameter.grad).all().item():
            nonfinite.append(name)
    if missing or nonfinite:
        raise ValueError(f"{label} has missing/nonfinite gradients: missing={missing}, nonfinite={nonfinite}")


def _profile_training_path(
    *,
    model: torch.nn.Module,
    conditioning: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
    device: torch.device,
    seed: int,
    model_name: str,
    family: str,
    repeats: int = 3,
) -> dict:
    times: list[float] = []
    losses: list[float] = []
    peak_allocated: int | None = None
    peak_reserved: int | None = None

    for repeat in range(repeats):
        model.zero_grad(set_to_none=True)
        generator = torch.Generator(device=device)
        generator.manual_seed(seed + repeat)
        if device.type == "cuda":
            torch.manual_seed(seed + repeat)
            torch.cuda.manual_seed_all(seed + repeat)
        _reset_peak_memory(device)
        start = time.perf_counter()
        if model_name == "diffusion":
            batch_timesteps = torch.full(
                (conditioning.shape[0],),
                (seed + repeat) % model.diffusion_steps,
                dtype=torch.long,
                device=device,
            )
            loss = model.training_loss(
                conditioning,
                targets,
                loss_mask,
                timesteps=batch_timesteps,
                generator=generator,
            )
        else:
            from multistation_torch_data import masked_huber_loss

            predictions = model(conditioning)
            loss = masked_huber_loss(predictions, targets, loss_mask, delta=1.0)
        if not torch.isfinite(loss).item():
            raise ValueError(f"Nonfinite {model_name} profile loss for family {family}")
        loss.backward()
        _assert_finite_gradients(model, f"{model_name}/{family}")
        _synchronize(device)
        times.append(time.perf_counter() - start)
        losses.append(float(loss.detach().cpu().item()))
        allocated, reserved = _memory_peak(device)
        if allocated is not None:
            peak_allocated = max(peak_allocated or 0, allocated)
        if reserved is not None:
            peak_reserved = max(peak_reserved or 0, reserved)

    model.zero_grad(set_to_none=True)
    return {
        "forward_backward_seconds_by_repeat": times,
        "median_forward_backward_seconds": float(median(times)),
        "mean_forward_backward_seconds": float(sum(times) / len(times)),
        "profile_loss_values_not_performance_metrics": losses,
        "peak_cuda_memory_allocated_bytes": peak_allocated,
        "peak_cuda_memory_reserved_bytes": peak_reserved,
        "optimizer_steps": 0,
        "model_weights_updated": False,
    }


def _profile_sampling(
    *,
    model: torch.nn.Module,
    conditioning: torch.Tensor,
    device: torch.device,
    seed: int,
    family: str,
    profile_draws: int,
    chunk_candidates: tuple[int, ...],
) -> list[dict]:
    model.eval()
    results: list[dict] = []
    for chunk_size in chunk_candidates:
        if chunk_size > profile_draws:
            continue
        generator = torch.Generator(device=device)
        generator.manual_seed(seed + chunk_size)
        _reset_peak_memory(device)
        start = time.perf_counter()
        try:
            samples = model.sample(
                conditioning,
                num_samples=profile_draws,
                sample_chunk_size=chunk_size,
                generator=generator,
            )
            _synchronize(device)
            elapsed = time.perf_counter() - start
            if samples.shape != (
                conditioning.shape[0],
                profile_draws,
                5,
                conditioning.shape[2],
            ):
                raise ValueError(f"Unexpected generated-sample shape: {tuple(samples.shape)}")
            if not torch.isfinite(samples).all().item():
                raise ValueError(f"Nonfinite samples from chunk size {chunk_size} for family {family}")
            allocated, reserved = _memory_peak(device)
            sampling_chunks = math.ceil(profile_draws / chunk_size)
            results.append(
                {
                    "status": "passed",
                    "sample_chunk_size": chunk_size,
                    "profile_draw_count": profile_draws,
                    "sampling_chunk_count": sampling_chunks,
                    "elapsed_seconds": elapsed,
                    "seconds_per_sampling_chunk": elapsed / sampling_chunks,
                    "peak_cuda_memory_allocated_bytes": allocated,
                    "peak_cuda_memory_reserved_bytes": reserved,
                    "output_shape": list(samples.shape),
                }
            )
            del samples
        except torch.cuda.OutOfMemoryError:
            allocated, reserved = _memory_peak(device)
            results.append(
                {
                    "status": "out_of_memory",
                    "sample_chunk_size": chunk_size,
                    "profile_draw_count": profile_draws,
                    "sampling_chunk_count": math.ceil(profile_draws / chunk_size),
                    "elapsed_seconds": None,
                    "seconds_per_sampling_chunk": None,
                    "peak_cuda_memory_allocated_bytes": allocated,
                    "peak_cuda_memory_reserved_bytes": reserved,
                    "output_shape": None,
                }
            )
            if "samples" in locals():
                del samples
            torch.cuda.empty_cache()
    model.train()
    return results


def run(
    root: Path,
    output_dir: Path,
    *,
    batch_size: int | None = None,
    seed: int | None = None,
    profile_draws: int | None = None,
) -> dict:
    root = root.resolve()
    output_dir = output_dir.resolve()
    modeling_dir = root / "src" / "modeling"
    if not modeling_dir.is_dir():
        raise FileNotFoundError(f"Staged modeling code was not found: {modeling_dir}")
    sys.path.insert(0, str(modeling_dir))

    protocol_path = root / PROTOCOL_REL
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != "multistation_conditional_tcn_diffusion_v1":
        raise ValueError("Unexpected conditional-diffusion protocol ID")
    if protocol.get("training_started") is not False or protocol.get("california_final_test_used") is not False:
        raise ValueError("Protocol state is incompatible with a train-only preflight profile")
    profile_protocol = protocol["train_only_profile_gate"]
    training_protocol = protocol["training"]
    control_protocol = protocol["matched_deterministic_control"]
    model_protocol = protocol["candidate_model"]
    objective_protocol = protocol["diffusion_objective"]
    sampling_protocol = protocol["sampling_and_quantiles"]

    configured_batch_size = int(training_protocol["batch_size"])
    batch_size = configured_batch_size if batch_size is None else int(batch_size)
    if batch_size != configured_batch_size or batch_size != int(control_protocol["batch_size"]):
        raise ValueError("Profile batch size must match both frozen proposal entries")
    configured_seed = int(training_protocol["sampler_seed"])
    seed = configured_seed if seed is None else int(seed)
    if seed != configured_seed:
        raise ValueError("Profile seed must match the protocol sampler seed")
    configured_draws = int(profile_protocol["timing_draw_count_per_chunk_trial"])
    profile_draws = configured_draws if profile_draws is None else int(profile_draws)
    if profile_draws != configured_draws:
        raise ValueError("Profile draw count must match the protocol")
    candidate_chunks = tuple(int(value) for value in profile_protocol["sample_chunk_candidates"])
    if tuple(int(value) for value in sampling_protocol["sample_chunk_size_candidates"]) != candidate_chunks:
        raise ValueError("Sample-chunk candidates differ between sampling and profile protocol")

    from multistation_conditional_diffusion import (
        DIFFUSION_MODEL_ID,
        MaskConditionedResidualDilatedDiffusion,
    )
    from multistation_control_tcn import (
        CONTROL_MODEL_ID,
        MaskConditionedResidualDilatedTCN,
    )
    from multistation_dataset import CHANNEL_CODES, MultistationMaskedDataset
    from multistation_scaling import MultistationScaler
    from multistation_torch_data import (
        build_balanced_index_schedule,
        collate_masked_examples,
        write_index_schedule_manifest,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("This profile requires a CUDA GPU; select a GPU runtime in Colab.")
    device = torch.device("cuda")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Deliberately construct the train role only. No validation/final-test
    # dataset object or target view is created in this profiling process.
    dataset = MultistationMaskedDataset(root, "train")
    if dataset.role != "train":
        raise RuntimeError("The profile loaded a role other than train")
    scaler_id = str(protocol["primary_scaler"]["candidate_id"])
    scaler = MultistationScaler.from_train_report(root, scaler_id)
    schedule = build_balanced_index_schedule(
        dataset,
        batch_size=batch_size,
        num_batches=3,
        seed=seed,
    )
    if {batch.window_family for batch in schedule} != {"short", "medium", "long"}:
        raise ValueError("Train-only profile schedule must contain all three V1 families")

    output_dir.mkdir(parents=True, exist_ok=True)
    schedule_path = output_dir / f"conditional_diffusion_profile_schedule_{seed}_v1.json"
    schedule_manifest = write_index_schedule_manifest(
        schedule_path,
        dataset,
        schedule,
        batch_size=batch_size,
        seed=seed,
    )

    device_props = torch.cuda.get_device_properties(0)
    total_memory_bytes = int(device_props.total_memory)
    memory_headroom_fraction = float(profile_protocol["sample_chunk_memory_headroom_fraction"])
    diffusion_steps = int(objective_protocol["training_steps"])
    model_kwargs = {
        "base_channels": int(model_protocol["backbone"]["base_channels"]),
        "groups": int(model_protocol["backbone"]["normalization_groups"]),
        "dilations": tuple(int(value) for value in model_protocol["backbone"]["dilations"]),
        "diffusion_steps": diffusion_steps,
        "beta_start": float(objective_protocol["beta_start"]),
        "beta_end": float(objective_protocol["beta_end"]),
        "timestep_embedding_dim": int(model_protocol["diffusion_step_embedding_dim"]),
    }
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    diffusion_model = MaskConditionedResidualDilatedDiffusion(**model_kwargs).to(device)
    control_model = MaskConditionedResidualDilatedTCN(
        base_channels=int(model_protocol["backbone"]["base_channels"]),
        groups=int(model_protocol["backbone"]["normalization_groups"]),
        dilations=tuple(int(value) for value in model_protocol["backbone"]["dilations"]),
    ).to(device)
    if diffusion_model.receptive_field_steps != int(model_protocol["backbone"]["theoretical_receptive_field_steps"]):
        raise ValueError("Diffusion TCN receptive field differs from the protocol")
    if diffusion_model.receptive_field_steps < int(model_protocol["backbone"]["largest_v1_window_steps"]):
        raise ValueError("Diffusion TCN receptive field does not cover the longest V1 window")
    diffusion_model.train()
    control_model.train()

    family_results: list[dict] = []
    training_times: dict[str, dict[str, float]] = {"diffusion": {}, "control": {}}
    sampling_times: dict[str, dict[int, float]] = {}
    safe_chunk_by_family: dict[str, list[int]] = {}
    family_counts = {
        str(key): int(value)
        for key, value in profile_protocol["validation_example_counts_for_runtime_projection_only"].items()
        if key in {"short", "medium", "long"}
    }
    evaluation_batch_size = int(profile_protocol["runtime_projection_eval_batch_size"])
    num_validation_samples = int(sampling_protocol["samples_per_validation_example"])

    for batch_index, scheduled_batch in enumerate(schedule):
        examples = [dataset[index] for index in scheduled_batch.example_indices]
        batch = collate_masked_examples(
            examples,
            scaler,
            expected_window_family=scheduled_batch.window_family,
        )
        condition_cpu = batch.model_inputs
        targets_cpu = batch.loss_targets_scaled
        loss_mask_cpu = batch.loss_mask
        expected_condition_shape = (batch_size, len(CHANNEL_CODES) * 5, int(examples[0].model_inputs.shape[0]))
        expected_target_shape = (batch_size, len(CHANNEL_CODES), int(examples[0].model_inputs.shape[0]))
        if tuple(condition_cpu.shape) != expected_condition_shape:
            raise ValueError(f"Unexpected conditioning tensor shape: {tuple(condition_cpu.shape)}")
        if tuple(targets_cpu.shape) != expected_target_shape or tuple(loss_mask_cpu.shape) != expected_target_shape:
            raise ValueError("Unexpected train target/loss-mask tensor shape")

        condition = condition_cpu.to(device)
        targets = targets_cpu.to(device)
        loss_mask = loss_mask_cpu.to(device)
        family = scheduled_batch.window_family
        time_steps = int(condition.shape[2])

        # A one-forward warmup avoids including first-use CUDA kernel overhead
        # in the repeated forward/backward timing. No optimizer is constructed.
        with torch.no_grad():
            warm_t = torch.zeros(batch_size, dtype=torch.long, device=device)
            warm_xt, _ = diffusion_model.q_sample(targets, loss_mask, warm_t)
            _ = diffusion_model(condition, warm_xt, warm_t)
            _ = control_model(condition)
        _synchronize(device)

        diffusion_profile = _profile_training_path(
            model=diffusion_model,
            conditioning=condition,
            targets=targets,
            loss_mask=loss_mask,
            device=device,
            seed=seed + 1000 * (batch_index + 1),
            model_name="diffusion",
            family=family,
        )
        control_profile = _profile_training_path(
            model=control_model,
            conditioning=condition,
            targets=targets,
            loss_mask=loss_mask,
            device=device,
            seed=seed + 2000 * (batch_index + 1),
            model_name="control",
            family=family,
        )
        training_times["diffusion"][family] = float(diffusion_profile["median_forward_backward_seconds"])
        training_times["control"][family] = float(control_profile["median_forward_backward_seconds"])

        sampling_profile = _profile_sampling(
            model=diffusion_model,
            conditioning=condition,
            device=device,
            seed=seed + 3000 * (batch_index + 1),
            family=family,
            profile_draws=profile_draws,
            chunk_candidates=candidate_chunks,
        )
        family_safe_chunks = []
        per_chunk_time: dict[int, float] = {}
        for item in sampling_profile:
            chunk = int(item["sample_chunk_size"])
            if item["status"] != "passed":
                continue
            reserved = item["peak_cuda_memory_reserved_bytes"]
            if reserved is not None and reserved <= int(total_memory_bytes * memory_headroom_fraction):
                family_safe_chunks.append(chunk)
            per_chunk_time[chunk] = float(item["seconds_per_sampling_chunk"])
        sampling_times[family] = per_chunk_time
        safe_chunk_by_family[family] = family_safe_chunks

        family_results.append(
            {
                "window_family": family,
                "window_steps": time_steps,
                "example_ids": [str(example.metadata["example_id"]) for example in examples],
                "conditioning_shape": list(condition.shape),
                "target_shape": list(targets.shape),
                "loss_target_cell_count": int(loss_mask.sum().item()),
                "diffusion_forward_backward": diffusion_profile,
                "matched_control_forward_backward": control_profile,
                "sampling_profile": sampling_profile,
            }
        )
        del condition, targets, loss_mask, batch, examples

    common_safe_chunks = sorted(set.intersection(*(set(items) for items in safe_chunk_by_family.values())))
    recommended_chunk = max(common_safe_chunks) if common_safe_chunks else None
    runtime_by_chunk: dict[str, float] = {}
    for chunk in candidate_chunks:
        if not all(chunk in sampling_times[family] for family in ("short", "medium", "long")):
            continue
        total_seconds = 0.0
        for family in ("short", "medium", "long"):
            eval_batches = math.ceil(family_counts[family] / evaluation_batch_size)
            sample_chunks = math.ceil(num_validation_samples / chunk)
            total_seconds += eval_batches * sample_chunks * sampling_times[family][chunk]
        runtime_by_chunk[str(chunk)] = float(total_seconds)

    training_steps = int(training_protocol["optimizer_steps"])
    training_runtime_estimates: dict[str, dict[str, float]] = {}
    for model_name in ("diffusion", "control"):
        family_seconds = {
            family: float(training_times[model_name][family])
            * math.ceil(training_steps / 3)
            for family in ("short", "medium", "long")
        }
        training_runtime_estimates[model_name] = {
            "seconds_by_family_lower_bound": family_seconds,
            "total_seconds_lower_bound": float(sum(family_seconds.values())),
            "note": "Estimated from forward/backward only; excludes optimizer, data collation, checkpoint, and Drive I/O overhead."
        }

    recommended_runtime = (
        runtime_by_chunk[str(recommended_chunk)]
        if recommended_chunk is not None and str(recommended_chunk) in runtime_by_chunk
        else None
    )
    profile_status = "completed_train_only_conditional_diffusion_profile"
    feasibility = "memory_profiled_review_runtime_estimate"
    if recommended_chunk is None:
        feasibility = "no_sample_chunk_meets_memory_headroom"
    output = {
        "diagnostic_id": PROFILE_ID,
        "status": profile_status,
        "feasibility_status": feasibility,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256(protocol_path),
        "profile_script_sha256": _sha256(root / SCRIPT_REL),
        "diffusion_model_code_sha256": _sha256(root / MODEL_REL),
        "control_model_code_sha256": _sha256(root / CONTROL_REL),
        "role_loaded": dataset.role,
        "station_ids": sorted(dataset.stations),
        "train_example_count": len(dataset.examples),
        "scaler_id_for_profile_only": scaler_id,
        "scaler_train_report_sha256": scaler.train_report_sha256,
        "device": str(device),
        "device_name": str(device_props.name),
        "total_cuda_memory_bytes": total_memory_bytes,
        "torch_version": str(torch.__version__),
        "numpy_version": __import__("numpy").__version__,
        "python_version": sys.version.split()[0],
        "diffusion_model_id": DIFFUSION_MODEL_ID,
        "matched_control_model_id": CONTROL_MODEL_ID,
        "receptive_field_steps": diffusion_model.receptive_field_steps,
        "diffusion_steps": diffusion_steps,
        "beta_schedule": str(objective_protocol["beta_schedule"]),
        "beta_start": float(objective_protocol["beta_start"]),
        "beta_end": float(objective_protocol["beta_end"]),
        "batch_size": batch_size,
        "training_optimizer_steps_proposed": training_steps,
        "optimizer_steps": 0,
        "model_weights_updated": False,
        "profile_draw_count_per_chunk_trial": profile_draws,
        "evaluation_draw_count_proposed": num_validation_samples,
        "evaluation_diffusion_steps_proposed": diffusion_steps,
        "evaluation_batch_size_for_projection": evaluation_batch_size,
        "safe_sample_chunk_size_candidates": list(candidate_chunks),
        "sample_chunk_memory_headroom_fraction": memory_headroom_fraction,
        "recommended_sample_chunk_size_by_memory": recommended_chunk,
        "safe_sample_chunk_sizes_by_family": safe_chunk_by_family,
        "family_results": family_results,
        "training_runtime_estimates_lower_bound": training_runtime_estimates,
        "full_florida_evaluation_runtime_estimates_seconds_by_chunk": runtime_by_chunk,
        "full_florida_evaluation_runtime_estimate_seconds_recommended_chunk": recommended_runtime,
        "validation_example_counts_used_as_metadata_only": family_counts,
        "validation_dataset_constructed": False,
        "validation_targets_loaded": False,
        "final_test_dataset_constructed": False,
        "final_test_used": False,
        "index_schedule_path": str(schedule_path),
        "index_schedule_id": schedule_manifest["schedule_id"],
        "family_batch_counts": schedule_manifest["family_batch_counts"],
        "notes": [
            "Only the train role was instantiated; no validation or final-test dataset was constructed.",
            "Forward/backward checks used train-only masked targets; zero optimizer updates were applied.",
            "Inference timing used train conditioning inputs only; generated sample values were not scored against targets.",
            "Runtime estimates use prior validation example counts as metadata only and assume the profiled batch size and sample chunk throughput.",
            "The existing deterministic TCN profile is not substituted for this diffusion-specific measurement.",
            "No Florida validation score is produced by this profile.",
        ],
    }

    output_path = output_dir / f"conditional_diffusion_train_only_profile_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    temporary_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(output_path)
    summary = {
        "status": profile_status,
        "feasibility_status": feasibility,
        "device_name": str(device_props.name),
        "batch_size": batch_size,
        "optimizer_steps": 0,
        "model_weights_updated": False,
        "receptive_field_steps": diffusion_model.receptive_field_steps,
        "safe_sample_chunk_sizes_by_family": safe_chunk_by_family,
        "recommended_sample_chunk_size_by_memory": recommended_chunk,
        "training_runtime_estimates_lower_bound_seconds": {
            key: value["total_seconds_lower_bound"]
            for key, value in training_runtime_estimates.items()
        },
        "full_florida_evaluation_runtime_estimates_seconds_by_chunk": runtime_by_chunk,
        "full_florida_evaluation_runtime_estimate_seconds_recommended_chunk": recommended_runtime,
        "validation_dataset_constructed": False,
        "final_test_dataset_constructed": False,
        "output": str(output_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/content/CEVRE_PRO_modeling_v1"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/content/drive/MyDrive/CEVRE_PRO_COLAB_RUNS"),
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--profile-draws", type=int, default=None)
    args = parser.parse_args()
    run(
        args.root,
        args.output_dir,
        batch_size=args.batch_size,
        seed=args.seed,
        profile_draws=args.profile_draws,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

