"""Train the deterministic control under three paired train-only scalers.

The script trains only on the frozen train role. It loads Florida validation
after all candidate optimizers finish, scores every validation mask family in
physical units, and never constructs the final-test dataset.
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
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch


CANDIDATE_IDS = (
    "zscore_global_pooled",
    "robust_iqr_global_pooled",
    "signed_log1p_turbidity_robust_iqr",
)
MODEL_SEED = 20261116
SAMPLER_SEED = 20261116
DEFAULT_STEPS_PER_CANDIDATE = 2000
DEFAULT_BATCH_SIZE = 2
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_GRAD_CLIP_NORM = 1.0
DEFAULT_HUBER_DELTA = 1.0
EVALUATION_BOOTSTRAP_SEED = 20261030


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(path)


def _mask_jsonl_hashes(dataset) -> dict[str, str]:
    result = {
        item["station_id"]: item["sha256"]
        for item in dataset.mask_manifest.get("station_outputs", [])
        if item.get("station_role") == dataset.role and item.get("station_id") in dataset.stations
    }
    if set(result) != set(dataset.stations):
        raise ValueError(f"Role-specific mask hashes do not match loaded {dataset.role} stations")
    return dict(sorted(result.items()))


def _atomic_checkpoint(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    torch.save(state, temporary_path)
    temporary_path.replace(path)


def _state_dict_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _bootstrap_interval(
    cluster_rows: list[dict],
    metric: str,
    rng: random.Random,
    *,
    replicates: int = 2000,
    confidence_level: float = 0.95,
) -> list[float]:
    """Percentile interval from resampling independent temporal clusters."""

    if not cluster_rows or replicates <= 0 or not 0.0 < confidence_level < 1.0:
        raise ValueError("Invalid cluster bootstrap inputs")
    count = len(cluster_rows)
    estimates = sorted(
        statistics.fmean(rng.choice(cluster_rows)[metric] for _ in range(count))
        for _ in range(replicates)
    )
    alpha = (1.0 - confidence_level) / 2.0
    lower = math.floor(alpha * len(estimates))
    upper = math.ceil((1.0 - alpha) * len(estimates)) - 1
    return [estimates[lower], estimates[upper]]


def _train_candidate(
    *,
    train_dataset,
    schedule,
    scaler,
    candidate_id: str,
    candidate_dir: Path,
    device: torch.device,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    grad_clip_norm: float,
    huber_delta: float,
    model_seed: int,
    print_every: int,
) -> dict:
    from multistation_control_tcn import CONTROL_MODEL_ID, MaskConditionedResidualDilatedTCN
    from multistation_torch_data import collate_masked_examples, masked_huber_loss

    torch.manual_seed(model_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(model_seed)
    model = MaskConditionedResidualDilatedTCN().to(device)
    initial_weights_sha256 = _state_dict_sha256(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    model.train()
    loss_window: list[float] = []
    loss_trace: list[dict[str, float | int]] = []
    started = time.perf_counter()

    for step_index, scheduled_batch in enumerate(schedule, start=1):
        examples = [train_dataset[index] for index in scheduled_batch.example_indices]
        batch = collate_masked_examples(
            examples,
            scaler,
            expected_window_family=scheduled_batch.window_family,
        )
        model_inputs = batch.model_inputs.to(device)
        targets = batch.loss_targets_scaled.to(device)
        loss_mask = batch.loss_mask.to(device)

        optimizer.zero_grad(set_to_none=True)
        predictions = model(model_inputs)
        loss = masked_huber_loss(predictions, targets, loss_mask, delta=huber_delta)
        if not torch.isfinite(loss).item():
            raise ValueError(f"Nonfinite train loss for {candidate_id} at step {step_index}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm, error_if_nonfinite=True)
        optimizer.step()
        loss_window.append(float(loss.detach().cpu().item()))

        if step_index % print_every == 0 or step_index == len(schedule):
            average_loss = statistics.fmean(loss_window)
            loss_trace.append({"step": step_index, "mean_train_huber_loss_scaled": average_loss})
            print(f"{candidate_id}: step {step_index}/{len(schedule)}, mean scaled Huber={average_loss:.6f}")
            loss_window.clear()

        del examples, batch, model_inputs, targets, loss_mask, predictions, loss

    elapsed_seconds = time.perf_counter() - started
    checkpoint_path = candidate_dir / "control_tcn_terminal_checkpoint.pt"
    cpu_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    checkpoint = {
        "checkpoint_contract_id": "multistation_control_tcn_checkpoint_v1",
        "candidate_id": candidate_id,
        "model_id": CONTROL_MODEL_ID,
        "model_seed": model_seed,
        "initial_weights_sha256": initial_weights_sha256,
        "scaler_train_report_sha256": scaler.train_report_sha256,
        "model_state_dict": cpu_state,
        "model_config": {
            "input_planes": 25,
            "output_channels": 5,
            "base_channels": model.base_channels,
            "groups": model.groups,
            "dilations": list(model.dilations),
            "receptive_field_steps": model.receptive_field_steps,
        },
    }
    _atomic_checkpoint(checkpoint_path, checkpoint)
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "candidate_id": candidate_id,
        "initial_weights_sha256": initial_weights_sha256,
        "status": "trained_fixed_step_screen",
        "optimizer_steps": len(schedule),
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "gradient_clip_global_norm": grad_clip_norm,
        "huber_delta_scaled_units": huber_delta,
        "training_wall_seconds": elapsed_seconds,
        "train_loss_trace": loss_trace,
        "checkpoint_path": str(checkpoint_path),
    }


def _validation_metrics(
    *,
    root: Path,
    validation_dataset,
    scaler,
    checkpoint_path: Path,
    device: torch.device,
    eval_batch_size: int,
    train_iqr_by_channel: dict[str, float],
) -> dict:
    from multistation_control_tcn import MaskConditionedResidualDilatedTCN
    from multistation_torch_data import collate_model_inputs

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = MaskConditionedResidualDilatedTCN(**{
        "base_channels": int(checkpoint["model_config"]["base_channels"]),
        "groups": int(checkpoint["model_config"]["groups"]),
        "dilations": tuple(int(value) for value in checkpoint["model_config"]["dilations"]),
    })
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    # group -> overlap cluster -> per-example physical-unit metrics
    by_group_cluster: dict[tuple[str, str, int, str], dict[str, list[dict[str, float | int]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    intervals_by_group: dict[tuple[str, str, int, str], set[tuple[str, str]]] = defaultdict(set)
    indices_by_family: dict[str, list[int]] = {"short": [], "medium": [], "long": []}
    for index, (_, record) in enumerate(validation_dataset.examples):
        family = str(record["window_family"])
        if family not in indices_by_family:
            raise ValueError(f"Unexpected validation window family: {family}")
        indices_by_family[family].append(index)

    start = time.perf_counter()
    with torch.no_grad():
        for family in ("short", "medium", "long"):
            indices = sorted(
                indices_by_family[family],
                key=lambda index: (
                    str(validation_dataset.examples[index][1]["pattern_id"]),
                    int(validation_dataset.examples[index][1]["masked_steps_per_channel"]),
                    str(validation_dataset.examples[index][1]["example_id"]),
                ),
            )
            for offset in range(0, len(indices), eval_batch_size):
                current_indices = indices[offset : offset + eval_batch_size]
                metadata_rows = [validation_dataset.examples[index][1] for index in current_indices]
                model_input_rows = [validation_dataset.model_inputs_at(index) for index in current_indices]
                # Neither the input builder nor collator reads blackout target values.
                model_inputs = collate_model_inputs(model_input_rows, scaler)
                predictions_scaled = model(model_inputs.to(device)).detach().cpu()

                for local_index, example_index in enumerate(current_indices):
                    metadata = metadata_rows[local_index]
                    # Open the target view only after this example's model prediction exists.
                    loss_targets_raw, loss_mask = validation_dataset.loss_targets_at(example_index)
                    duration_minutes = int(metadata["mask_duration_minutes"])
                    duration_steps = int(metadata["masked_steps_per_channel"])
                    if duration_minutes != duration_steps * 15:
                        raise ValueError(
                            f"Validation mask duration mismatch for {metadata['example_id']}: "
                            f"{duration_minutes} minutes != {duration_steps} 15-minute steps"
                        )
                    prediction_flat = (
                        predictions_scaled[local_index]
                        .transpose(0, 1)
                        .contiguous()
                        .view(-1)
                        .tolist()
                    )
                    prediction_raw = scaler.inverse_predictions(
                        prediction_flat,
                        model_input_rows[local_index].channel_codes,
                        include_mask=loss_mask,
                    )
                    errors_by_channel: dict[str, list[float]] = defaultdict(list)
                    for flat_index, is_target in enumerate(loss_mask):
                        if not is_target:
                            continue
                        channel_code = model_input_rows[local_index].channel_codes[
                            flat_index % len(model_input_rows[local_index].channel_codes)
                        ]
                        target = float(loss_targets_raw[flat_index])
                        prediction = float(prediction_raw[flat_index])
                        if not math.isfinite(target) or not math.isfinite(prediction):
                            raise ValueError(f"Nonfinite validation value at {metadata['example_id']} {channel_code}")
                        errors_by_channel[channel_code].append(prediction - target)

                    cluster_id = str(metadata["overlap_cluster_id"])
                    for channel_code, errors in errors_by_channel.items():
                        group_key = (
                            family,
                            str(metadata["pattern_id"]),
                            duration_minutes,
                            channel_code,
                        )
                        absolute_errors = sorted(abs(error) for error in errors)
                        by_group_cluster[group_key][cluster_id].append(
                            {
                                "mae": statistics.fmean(abs(error) for error in errors),
                                "rmse": math.sqrt(statistics.fmean(error * error for error in errors)),
                                "bias": statistics.fmean(errors),
                                "median_absolute_error": statistics.median(absolute_errors),
                                "p95_absolute_error": absolute_errors[math.ceil(0.95 * len(absolute_errors)) - 1],
                                "target_cells": len(errors),
                            }
                        )
                        intervals_by_group[group_key].add(
                            (
                                str(metadata["mask_start_utc"]),
                                str(metadata["mask_end_exclusive_utc"]),
                            )
                        )
                del metadata_rows, model_input_rows, model_inputs, predictions_scaled

    stratum_results = []
    score_by_key: dict[tuple[str, str, str, int], float] = {}
    bootstrap_rng_by_family = {
        family: random.Random(EVALUATION_BOOTSTRAP_SEED)
        for family in ("short", "medium", "long")
    }
    minimum_clusters = int(
        validation_dataset.mask_config["evaluation"][
            "minimum_independent_temporal_clusters_for_confidence_interval"
        ]
    )
    for group_key in sorted(by_group_cluster):
        family, pattern_id, duration_minutes, channel_code = group_key
        cluster_rows = []
        example_count = 0
        target_cell_count = 0
        for cluster_id, examples in sorted(by_group_cluster[group_key].items()):
            cluster_rows.append(
                {
                    "cluster_id": cluster_id,
                    "mae": statistics.fmean(float(example["mae"]) for example in examples),
                    "rmse": statistics.fmean(float(example["rmse"]) for example in examples),
                    "bias": statistics.fmean(float(example["bias"]) for example in examples),
                    "median_absolute_error": statistics.fmean(
                        float(example["median_absolute_error"]) for example in examples
                    ),
                    "p95_absolute_error": statistics.fmean(
                        float(example["p95_absolute_error"]) for example in examples
                    ),
                    "example_count": len(examples),
                    "target_cells": sum(int(example["target_cells"]) for example in examples),
                }
            )
            example_count += len(examples)
            target_cell_count += sum(int(example["target_cells"]) for example in examples)
        cluster_macro_mae = statistics.fmean(row["mae"] for row in cluster_rows)
        cluster_macro_rmse = statistics.fmean(row["rmse"] for row in cluster_rows)
        cluster_macro_bias = statistics.fmean(row["bias"] for row in cluster_rows)
        cluster_macro_median_absolute_error = statistics.fmean(
            row["median_absolute_error"] for row in cluster_rows
        )
        cluster_macro_p95_absolute_error = statistics.fmean(row["p95_absolute_error"] for row in cluster_rows)
        normalized_mae = cluster_macro_mae / train_iqr_by_channel[channel_code]
        score_by_key[(channel_code, family, pattern_id, duration_minutes)] = normalized_mae
        stratum = {
            "window_family": family,
            "pattern_id": pattern_id,
            "mask_duration_minutes": duration_minutes,
            "masked_steps_per_channel": duration_minutes // 15,
            "parameter_code": channel_code,
            "example_count": example_count,
            "unique_blackout_intervals": len(intervals_by_group[group_key]),
            "overlap_cluster_count": len(cluster_rows),
            "scored_target_cells": target_cell_count,
            "cluster_macro_mae_physical_units": cluster_macro_mae,
            "cluster_macro_rmse_physical_units": cluster_macro_rmse,
            "cluster_macro_bias_physical_units": cluster_macro_bias,
            "cluster_macro_median_absolute_error_physical_units": cluster_macro_median_absolute_error,
            "cluster_macro_p95_absolute_error_physical_units": cluster_macro_p95_absolute_error,
            "train_iqr_normalized_mae": normalized_mae,
            "cluster_metrics": cluster_rows,
        }
        if len(cluster_rows) >= minimum_clusters:
            rng = bootstrap_rng_by_family[family]
            stratum["cluster_macro_mae_bootstrap_95pct_ci_physical_units"] = _bootstrap_interval(
                cluster_rows, "mae", rng
            )
            stratum["cluster_macro_rmse_bootstrap_95pct_ci_physical_units"] = _bootstrap_interval(
                cluster_rows, "rmse", rng
            )
            stratum["cluster_macro_bias_bootstrap_95pct_ci_physical_units"] = _bootstrap_interval(
                cluster_rows, "bias", rng
            )
            stratum["train_iqr_normalized_mae_bootstrap_95pct_ci"] = [
                value / train_iqr_by_channel[channel_code]
                for value in stratum["cluster_macro_mae_bootstrap_95pct_ci_physical_units"]
            ]
            stratum["confidence_interval_status"] = "reported_overlap_cluster_bootstrap"
        else:
            stratum["confidence_interval_status"] = "omitted_below_minimum_cluster_count"
        stratum_results.append(stratum)

    per_channel = {}
    per_channel_family = {}
    for channel_code in train_iqr_by_channel:
        family_scores = {}
        for family in ("short", "medium", "long"):
            pattern_scores = []
            patterns = sorted(
                {
                    pattern_id
                    for code, row_family, pattern_id, _ in score_by_key
                    if code == channel_code and row_family == family
                }
            )
            for pattern_id in patterns:
                duration_scores = [
                    score
                    for (code, row_family, row_pattern, _), score in score_by_key.items()
                    if code == channel_code and row_family == family and row_pattern == pattern_id
                ]
                if duration_scores:
                    pattern_scores.append(statistics.fmean(duration_scores))
            if pattern_scores:
                family_scores[family] = statistics.fmean(pattern_scores)
        if not family_scores:
            raise ValueError(f"No validation strata were scored for channel {channel_code}")
        per_channel_family[channel_code] = family_scores
        per_channel[channel_code] = statistics.fmean(family_scores.values())

    overall_macro_nmae = statistics.fmean(per_channel.values())
    per_family = {
        family: statistics.fmean(
            family_scores[family]
            for family_scores in per_channel_family.values()
            if family in family_scores
        )
        for family in ("short", "medium", "long")
    }
    return {
        "status": "scored_full_validation",
        "validation_station_ids": sorted(validation_dataset.stations),
        "validation_example_count": len(validation_dataset.examples),
        "evaluation_wall_seconds": time.perf_counter() - start,
        "primary_metric": "macro train-IQR-normalized cluster-macro MAE; duration -> pattern -> family -> channel",
        "bootstrap": {
            "method": "overlap_cluster_resampling",
            "replicates": 2000,
            "seed": EVALUATION_BOOTSTRAP_SEED,
            "confidence_level": 0.95,
            "minimum_clusters": minimum_clusters,
        },
        "overall_macro_nmae": overall_macro_nmae,
        "macro_nmae_by_channel": per_channel,
        "macro_nmae_by_family": per_family,
        "strata": stratum_results,
    }


def run(
    root: Path,
    output_dir: Path,
    *,
    steps_per_candidate: int = DEFAULT_STEPS_PER_CANDIDATE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    eval_batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    grad_clip_norm: float = DEFAULT_GRAD_CLIP_NORM,
    huber_delta: float = DEFAULT_HUBER_DELTA,
    seed: int = MODEL_SEED,
    print_every: int = 100,
) -> dict:
    root = root.resolve()
    output_dir = output_dir.resolve()
    drive_root = Path("/content/drive/MyDrive")
    if drive_root == output_dir or drive_root in output_dir.parents:
        if not drive_root.is_dir():
            raise RuntimeError(
                "Google Drive is not mounted at /content/drive/MyDrive; "
                "mount Drive before starting so checkpoints persist."
            )
    if output_dir.is_dir():
        for prior_run_dir in sorted(output_dir.glob("scaler_ablation_screen_*")):
            prior_config_path = prior_run_dir / "run_config.json"
            prior_config = {}
            if prior_config_path.is_file():
                try:
                    prior_config = json.loads(prior_config_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"Found an unreadable prior screen run record; inspect it before proceeding: {prior_config_path}"
                    ) from exc
            validation_outputs_exist = any(prior_run_dir.glob("*/validation_metrics.json"))
            if (
                prior_config.get("validation_loaded") is True
                or validation_outputs_exist
                or (prior_run_dir / "scaler_ablation_screen_summary.json").is_file()
            ):
                raise RuntimeError(
                    "A prior scaler screen has already accessed Florida validation. "
                    f"Do not repeat validation under this protocol; inspect {prior_run_dir} first."
                )
    modeling_dir = root / "src" / "modeling"
    if not modeling_dir.is_dir():
        raise FileNotFoundError(f"Staged modeling code was not found: {modeling_dir}")
    sys.path.insert(0, str(modeling_dir))

    from multistation_control_tcn import CONTROL_MODEL_ID
    from multistation_dataset import (
        CHANNEL_CODES,
        MultistationMaskedDataset,
        sha256,
    )
    from multistation_scaling import MultistationScaler
    from multistation_torch_data import (
        build_balanced_index_schedule,
        write_index_schedule_manifest,
    )

    if steps_per_candidate <= 0 or batch_size <= 0 or eval_batch_size <= 0 or print_every <= 0:
        raise ValueError("steps, batch sizes, and print interval must be positive")
    if learning_rate <= 0 or weight_decay < 0 or grad_clip_norm <= 0 or huber_delta <= 0:
        raise ValueError("Invalid optimizer/loss hyperparameters")
    if not torch.cuda.is_available():
        raise RuntimeError("This Colab screening run requires a CUDA GPU; select a GPU runtime before starting.")

    protocol_path = root / "configs" / "modeling" / "scaler_ablation_protocol_v1.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("status") != "screening_protocol_frozen_v1":
        raise ValueError("The scaler screening protocol is not frozen; refusing to start training.")
    training_protocol = protocol["training_run_proposal"]
    control_protocol = protocol["control_model_proposal"]
    run_controls = protocol["candidate_run_controls"]
    sampler_protocol = protocol["sampler_proposal"]
    interval_protocol = training_protocol["confidence_intervals"]
    if int(run_controls["sampler_seed"]) != int(sampler_protocol["seed"]):
        raise ValueError("Frozen protocol has inconsistent sampler seeds")
    expected_settings = {
        "candidate_ids": list(CANDIDATE_IDS),
        "model_id": str(control_protocol["model_id"]),
        "steps_per_candidate": int(training_protocol["optimizer_steps_per_candidate"]),
        "batch_size": int(sampler_protocol["batch_size"]),
        "eval_batch_size": int(run_controls["evaluation_batch_size"]),
        "learning_rate": float(training_protocol["learning_rate"]),
        "weight_decay": float(training_protocol["weight_decay"]),
        "gradient_clip_global_norm": float(training_protocol["gradient_clip_global_norm"]),
        "huber_delta_scaled_units": float(protocol["loss_proposal"]["huber_delta_in_scaled_units"]),
        "model_seed": int(run_controls["training_seed"]),
        "sampler_seed": int(run_controls["sampler_seed"]),
        "print_every": int(run_controls["loss_trace_interval_steps"]),
        "precision": str(training_protocol["precision"]),
        "tf32": bool(training_protocol["tf32"]),
        "cuda_required": bool(training_protocol["cuda_required"]),
        "base_channels": int(control_protocol["base_channels"]),
        "groups": int(control_protocol["normalization_groups"]),
        "dilations": tuple(int(value) for value in control_protocol["dilations"]),
        "optimizer": str(training_protocol["optimizer"]),
        "candidate_count": int(run_controls["candidate_count"]),
        "same_initial_weights": bool(run_controls["same_initial_weights_across_candidates"]),
        "same_schedule": bool(run_controls["same_sample_index_schedule_across_candidates"]),
        "same_step_budget": bool(run_controls["same_optimizer_and_step_budget_across_candidates"]),
        "hyperparameter_search": bool(run_controls["hyperparameter_search_during_screen"]),
        "primary_metric": str(protocol["validation_selection_proposal"]["primary_metric"]),
        "repeated_validation_screen_allowed": bool(training_protocol["repeated_validation_screen_allowed"]),
        "bootstrap_method": str(interval_protocol["method"]),
        "bootstrap_replicates": int(interval_protocol["replicates"]),
        "bootstrap_seed": int(interval_protocol["seed"]),
        "bootstrap_confidence_level": float(interval_protocol["confidence_level"]),
        "minimum_clusters_from_frozen_mask_config": bool(
            interval_protocol["minimum_clusters_from_frozen_mask_config"]
        ),
    }
    actual_settings = {
        "candidate_ids": list(CANDIDATE_IDS),
        "model_id": CONTROL_MODEL_ID,
        "steps_per_candidate": steps_per_candidate,
        "batch_size": batch_size,
        "eval_batch_size": eval_batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "gradient_clip_global_norm": grad_clip_norm,
        "huber_delta_scaled_units": huber_delta,
        "model_seed": seed,
        "sampler_seed": SAMPLER_SEED,
        "print_every": print_every,
        "precision": "float32",
        "tf32": False,
        "cuda_required": True,
        "base_channels": 32,
        "groups": 8,
        "dilations": (1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
        "optimizer": "AdamW",
        "candidate_count": 3,
        "same_initial_weights": True,
        "same_schedule": True,
        "same_step_budget": True,
        "hyperparameter_search": False,
        "primary_metric": "macro train-IQR-normalized cluster-macro MAE; duration -> pattern -> family -> channel",
        "repeated_validation_screen_allowed": False,
        "bootstrap_method": "overlap_cluster_resampling",
        "bootstrap_replicates": 2000,
        "bootstrap_seed": EVALUATION_BOOTSTRAP_SEED,
        "bootstrap_confidence_level": 0.95,
        "minimum_clusters_from_frozen_mask_config": True,
    }
    mismatches = {
        key: {"protocol": expected_settings[key], "runner": actual_settings[key]}
        for key in expected_settings
        if expected_settings[key] != actual_settings[key]
    }
    if mismatches:
        raise ValueError(f"Runner settings do not match the frozen scaler-screen protocol: {mismatches}")

    # The train dataset is loaded first. Validation is not loaded until every
    # candidate has completed its fixed optimizer-step budget.
    train_dataset = MultistationMaskedDataset(root, "train")
    scaler_report_path = root / "data" / "interim" / "modeling" / "multistation_train_scaler_candidates_v1.json"
    scaler_report = json.loads(scaler_report_path.read_text(encoding="utf-8"))
    train_iqr_by_channel = {
        code: float(scaler_report["pooled_train_statistics"][code]["iqr"])
        for code in CHANNEL_CODES
    }
    if any(not math.isfinite(value) or value <= 0 for value in train_iqr_by_channel.values()):
        raise ValueError("Train-only channel IQRs must be finite and positive")

    available = scaler_report.get("candidates", {})
    for candidate_id in CANDIDATE_IDS:
        if available.get(candidate_id, {}).get("status") != "available":
            raise ValueError(f"Required scaler candidate is unavailable: {candidate_id}")

    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run_dir = output_dir / f"scaler_ablation_screen_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    schedule = build_balanced_index_schedule(
        train_dataset,
        batch_size=batch_size,
        num_batches=steps_per_candidate,
        seed=SAMPLER_SEED,
    )
    schedule_path = run_dir / f"train_index_schedule_seed_{SAMPLER_SEED}.json"
    schedule_manifest = write_index_schedule_manifest(
        schedule_path,
        train_dataset,
        schedule,
        batch_size=batch_size,
        seed=SAMPLER_SEED,
    )
    schedule_sha256 = sha256(schedule_path)

    device = torch.device("cuda")
    device_name = torch.cuda.get_device_name(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    run_config = {
        "run_id": run_id,
        "status": "training_train_role_only",
        "candidate_ids": list(CANDIDATE_IDS),
        "candidate_training_status": {candidate_id: "pending" for candidate_id in CANDIDATE_IDS},
        "candidate_validation_status": {candidate_id: "pending" for candidate_id in CANDIDATE_IDS},
        "model_id": CONTROL_MODEL_ID,
        "model_seed": seed,
        "sampler_seed": SAMPLER_SEED,
        "steps_per_candidate": steps_per_candidate,
        "batch_size": batch_size,
        "eval_batch_size": eval_batch_size,
        "optimizer": actual_settings["optimizer"],
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "gradient_clip_global_norm": grad_clip_norm,
        "precision": "float32",
        "tf32": False,
        "cuda_required": True,
        "huber_delta_scaled_units": huber_delta,
        "validation_evaluation": "one full evaluation after all candidate training completes",
        "same_schedule_for_candidates": True,
        "same_initial_weights_for_candidates": True,
        "screening_protocol_sha256": sha256(protocol_path),
        "schedule_sha256": schedule_sha256,
        "scaler_report_sha256": sha256(scaler_report_path),
        "train_split_id": train_dataset.split_manifest["split_id"],
        "mask_plan_id": train_dataset.mask_manifest["mask_plan_id"],
        "split_manifest_sha256": sha256(root / "data/processed/multistation_v1/manifest.json"),
        "mask_manifest_sha256": sha256(root / "data/processed/masks_multistation_v1/manifest.json"),
        "train_source_csv_sha256_by_station": {
            station_id: station.source_csv_sha256
            for station_id, station in sorted(train_dataset.stations.items())
        },
        "train_mask_jsonl_sha256_by_station": _mask_jsonl_hashes(train_dataset),
        "modeling_code_sha256": {
            "trainer": sha256(Path(__file__).resolve()),
            "control_tcn": sha256(modeling_dir / "multistation_control_tcn.py"),
            "scaler": sha256(modeling_dir / "multistation_scaling.py"),
            "torch_data": sha256(modeling_dir / "multistation_torch_data.py"),
        },
        "primary_selection_metric": "macro train-IQR-normalized cluster-macro MAE; duration -> pattern -> family -> channel",
        "confidence_intervals": {
            "method": interval_protocol["method"],
            "replicates": int(interval_protocol["replicates"]),
            "seed": int(interval_protocol["seed"]),
            "confidence_level": float(interval_protocol["confidence_level"]),
            "minimum_independent_clusters": int(
                train_dataset.mask_config["evaluation"][
                    "minimum_independent_temporal_clusters_for_confidence_interval"
                ]
            ),
        },
        "device": str(device),
        "device_name": device_name,
        "optimizer_updates_role": "train",
        "validation_loaded": False,
        "final_test_loaded": False,
    }
    _atomic_json(run_dir / "run_config.json", run_config)
    _atomic_json(run_dir / "train_schedule_summary.json", {
        "schedule_sha256": schedule_sha256,
        "batch_count": schedule_manifest["batch_count"],
        "batch_size": batch_size,
        "family_batch_counts": schedule_manifest["family_batch_counts"],
        "schedule_path": str(schedule_path),
    })

    training_results = {}
    for candidate_id in CANDIDATE_IDS:
        print(f"Starting {candidate_id} ({steps_per_candidate} optimizer steps)")
        run_config["candidate_training_status"][candidate_id] = "running"
        _atomic_json(run_dir / "run_config.json", run_config)
        scaler = MultistationScaler.from_train_report(root, candidate_id)
        candidate_dir = run_dir / candidate_id
        candidate_dir.mkdir(parents=True, exist_ok=False)
        training_results[candidate_id] = _train_candidate(
            train_dataset=train_dataset,
            schedule=schedule,
            scaler=scaler,
            candidate_id=candidate_id,
            candidate_dir=candidate_dir,
            device=device,
            batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            grad_clip_norm=grad_clip_norm,
            huber_delta=huber_delta,
            model_seed=seed,
            print_every=print_every,
        )
        training_results[candidate_id]["checkpoint_sha256"] = sha256(
            Path(training_results[candidate_id]["checkpoint_path"])
        )
        _atomic_json(candidate_dir / "training_summary.json", training_results[candidate_id])
        run_config["candidate_training_status"][candidate_id] = "completed"
        _atomic_json(run_dir / "run_config.json", run_config)
        print(f"Finished {candidate_id}; checkpoint saved")

    # Only now load Florida validation. Its targets are used solely for scoring.
    initial_weight_hashes = {
        training_results[candidate_id]["initial_weights_sha256"]
        for candidate_id in CANDIDATE_IDS
    }
    if len(initial_weight_hashes) != 1:
        raise ValueError(f"Candidates did not start from identical weights: {sorted(initial_weight_hashes)}")
    shared_initial_weights_sha256 = next(iter(initial_weight_hashes))
    run_config["shared_initial_weights_sha256"] = shared_initial_weights_sha256
    run_config["status"] = "all_candidates_trained_validation_pending"
    _atomic_json(run_dir / "run_config.json", run_config)
    validation_dataset = MultistationMaskedDataset(root, "validation")
    run_config["status"] = "scoring_validation_after_training"
    run_config["validation_loaded"] = True
    run_config["validation_station_ids"] = sorted(validation_dataset.stations)
    run_config["validation_example_count"] = len(validation_dataset.examples)
    _atomic_json(run_dir / "run_config.json", run_config)
    validation_results = {}
    for candidate_id in CANDIDATE_IDS:
        print(f"Scoring {candidate_id} on Florida validation")
        scaler = MultistationScaler.from_train_report(root, candidate_id)
        checkpoint_path = Path(training_results[candidate_id]["checkpoint_path"])
        validation_results[candidate_id] = _validation_metrics(
            root=root,
            validation_dataset=validation_dataset,
            scaler=scaler,
            checkpoint_path=checkpoint_path,
            device=device,
            eval_batch_size=eval_batch_size,
            train_iqr_by_channel=train_iqr_by_channel,
        )
        validation_results[candidate_id]["checkpoint_sha256"] = training_results[candidate_id]["checkpoint_sha256"]
        _atomic_json(run_dir / candidate_id / "validation_metrics.json", validation_results[candidate_id])
        run_config["candidate_validation_status"][candidate_id] = "completed"
        _atomic_json(run_dir / "run_config.json", run_config)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ranking = sorted(
        CANDIDATE_IDS,
        key=lambda candidate_id: validation_results[candidate_id]["overall_macro_nmae"],
    )
    output = {
        "experiment_id": "multistation_control_tcn_scaler_screen_v1",
        "status": "completed_fixed_step_scaler_screen",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_dir": str(run_dir),
        "data_roles": {
            "optimizer_updates": "train",
            "candidate_selection": "validation",
            "final_test": "not_loaded",
        },
        "training_results": training_results,
        "shared_initial_weights_sha256": shared_initial_weights_sha256,
        "validation_results": validation_results,
        "candidate_ranking_lower_is_better": ranking,
        "candidate_selection_is_final": False,
        "training_started": True,
        "final_test_used": False,
        "notes": [
            "All candidate optimizers used the same saved train index schedule and same model initialization seed.",
            "All three candidates used an identical fixed optimizer-step budget; validation was loaded only after training completed.",
            "The ranking is a screening result on one held-out Florida station; it does not establish new-station population uncertainty.",
            "The selected scaler is not frozen automatically. Review per-channel/family/stratum metrics and cluster counts before deciding.",
            "California final-test data were not loaded or scored.",
        ],
    }
    run_config["status"] = "completed_fixed_step_scaler_screen"
    run_config["candidate_ranking_lower_is_better"] = ranking
    _atomic_json(run_dir / "run_config.json", run_config)
    _atomic_json(run_dir / "scaler_ablation_screen_summary.json", output)
    print(
        json.dumps(
            {
                "status": output["status"],
                "device_name": device_name,
                "steps_per_candidate": steps_per_candidate,
                "candidate_ranking_lower_is_better": ranking,
                "overall_macro_nmae": {
                    candidate_id: validation_results[candidate_id]["overall_macro_nmae"]
                    for candidate_id in CANDIDATE_IDS
                },
                "final_test_used": False,
                "summary": str(run_dir / "scaler_ablation_screen_summary.json"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/content/CEVRE_PRO_modeling_v1"))
    parser.add_argument("--output-dir", type=Path, default=Path("/content/drive/MyDrive/CEVRE_PRO_COLAB_RUNS"))
    parser.add_argument("--steps-per-candidate", type=int, default=DEFAULT_STEPS_PER_CANDIDATE)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--eval-batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--grad-clip-norm", type=float, default=DEFAULT_GRAD_CLIP_NORM)
    parser.add_argument("--huber-delta", type=float, default=DEFAULT_HUBER_DELTA)
    parser.add_argument("--seed", type=int, default=MODEL_SEED)
    parser.add_argument("--print-every", type=int, default=100)
    args = parser.parse_args()
    run(
        args.root.resolve(),
        args.output_dir.resolve(),
        steps_per_candidate=args.steps_per_candidate,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        huber_delta=args.huber_delta,
        seed=args.seed,
        print_every=args.print_every,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
