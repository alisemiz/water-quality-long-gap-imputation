"""Generate resumable, target-free Florida predictions for a completed run.

The script creates the validation dataset only after both fixed-step train
runs are complete. It uses ``model_inputs_at`` and never calls
``loss_targets_at``; scoring is a separate process after every shard exists.
Each batch is an immutable CSV shard so a disconnected Colab runtime can resume.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch


PREDICTION_COLUMNS = [
    "station_id", "example_id", "timestamp_utc", "parameter_code",
    "diffusion_q05", "diffusion_q25", "diffusion_q50", "diffusion_q75", "diffusion_q95",
    "control_q50",
]
FAMILY_ORDER = {"short": 0, "medium": 1, "long": 2}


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


def _batch_seed(base_seed: int, batch_key: str) -> int:
    digest = hashlib.sha256(f"{base_seed}|{batch_key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _ordered_batches(dataset, batch_size: int):
    from multistation_dataset import CHANNEL_CODES

    rows = [
        (index, station_id, record)
        for index, (station_id, record) in enumerate(dataset.examples)
    ]
    rows.sort(
        key=lambda item: (
            FAMILY_ORDER.get(str(item[2]["window_family"]), 99),
            item[1],
            str(item[2]["example_id"]),
        )
    )
    if any(str(record["window_family"]) not in FAMILY_ORDER for _, _, record in rows):
        raise ValueError("Validation contains an unknown window family")
    batches = []
    for family in ("short", "medium", "long"):
        family_rows = [row for row in rows if str(row[2]["window_family"]) == family]
        for start in range(0, len(family_rows), batch_size):
            batch = family_rows[start : start + batch_size]
            if len({int(record["window_steps"]) for _, _, record in batch}) != 1:
                raise ValueError(f"Validation {family} batch mixes window lengths")
            batches.append(batch)
    return batches


def _inverse_channel(values: np.ndarray, parameter) -> np.ndarray:
    transformed = values.astype(np.float64, copy=False) * float(parameter.scale) + float(parameter.center)
    if parameter.transform == "identity":
        raw = transformed
    elif parameter.transform == "log1p":
        raw = np.expm1(transformed)
    elif parameter.transform == "signed_log1p":
        raw = np.sign(transformed) * np.expm1(np.abs(transformed))
    else:
        raise ValueError(f"Unsupported scaler transform: {parameter.transform}")
    if not np.isfinite(raw).all():
        raise ValueError("Inverse scaling produced a nonfinite value; no clipping was applied")
    return raw


def _write_prediction_shard(
    *, path: Path, batch, scaled_samples: np.ndarray, control_scaled: np.ndarray,
    scaler, quantile_levels: list[float],
) -> int:
    from multistation_dataset import CHANNEL_CODES, parse_utc

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    row_count = 0
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTION_COLUMNS)
        writer.writeheader()
        for batch_index, (_, station_id, record) in enumerate(batch):
            if str(record["window_family"]) not in FAMILY_ORDER:
                raise ValueError("Prediction batch contains an unknown family")
            window_start = parse_utc(str(record["window_start_utc"]))
            mask_start = parse_utc(str(record["mask_start_utc"]))
            offset_seconds = (mask_start - window_start).total_seconds()
            if offset_seconds < 0 or offset_seconds % 900:
                raise ValueError(f"Mask is off-grid for {record['example_id']}")
            mask_offset = int(offset_seconds // 900)
            block_steps = int(record["masked_steps_per_channel"])
            if mask_offset + block_steps > int(record["window_steps"]):
                raise ValueError(f"Mask lies outside its window for {record['example_id']}")

            selected_codes = set(str(code) for code in record["parameter_codes"])
            quantiles_by_code = {}
            point_by_code = {}
            for channel_index, code in enumerate(CHANNEL_CODES):
                if code not in selected_codes:
                    continue
                parameter = scaler.parameters_by_channel[code]
                draws_scaled = scaled_samples[batch_index, :, channel_index, mask_offset : mask_offset + block_steps]
                draws_raw = _inverse_channel(draws_scaled, parameter)
                quantiles = np.quantile(draws_raw, quantile_levels, axis=0, method="linear")
                point_raw = _inverse_channel(
                    control_scaled[batch_index, channel_index, mask_offset : mask_offset + block_steps],
                    parameter,
                )
                if not np.isfinite(quantiles).all() or not np.isfinite(point_raw).all():
                    raise ValueError(f"Nonfinite prediction for {record['example_id']} {code}")
                if np.any(np.diff(quantiles, axis=0) < 0):
                    raise ValueError(f"Nonmonotone quantiles for {record['example_id']} {code}")
                quantiles_by_code[code] = quantiles
                point_by_code[code] = point_raw

            if set(quantiles_by_code) != selected_codes:
                raise ValueError(f"Unknown target channel in {record['example_id']}: {selected_codes}")
            for local_step in range(block_steps):
                timestamp = (mask_start + timedelta(minutes=15 * local_step)).isoformat(timespec="seconds")
                timestamp = timestamp.replace("+00:00", "Z")
                for code in CHANNEL_CODES:
                    if code not in selected_codes:
                        continue
                    quantiles = quantiles_by_code[code]
                    point_raw = point_by_code[code]
                    row = {
                        "station_id": station_id,
                        "example_id": record["example_id"],
                        "timestamp_utc": timestamp,
                        "parameter_code": code,
                        "diffusion_q05": repr(float(quantiles[0, local_step])),
                        "diffusion_q25": repr(float(quantiles[1, local_step])),
                        "diffusion_q50": repr(float(quantiles[2, local_step])),
                        "diffusion_q75": repr(float(quantiles[3, local_step])),
                        "diffusion_q95": repr(float(quantiles[4, local_step])),
                        "control_q50": repr(float(point_raw[local_step])),
                    }
                    writer.writerow(row)
                    row_count += 1
    temporary.replace(path)
    return row_count


def _load_model_weights(*, run_dir: Path, model_kind: str, protocol: dict, device):
    from multistation_conditional_diffusion import MaskConditionedResidualDilatedDiffusion
    from multistation_control_tcn import MaskConditionedResidualDilatedTCN

    model_protocol = protocol["candidate_model"]
    backbone = model_protocol["backbone"]
    common = {
        "base_channels": int(backbone["base_channels"]),
        "groups": int(backbone["normalization_groups"]),
        "dilations": tuple(int(item) for item in backbone["dilations"]),
    }
    if model_kind == "diffusion":
        model = MaskConditionedResidualDilatedDiffusion(
            **common,
            diffusion_steps=int(protocol["diffusion_objective"]["training_steps"]),
            beta_start=float(protocol["diffusion_objective"]["beta_start"]),
            beta_end=float(protocol["diffusion_objective"]["beta_end"]),
            timestep_embedding_dim=int(model_protocol["diffusion_step_embedding_dim"]),
        )
    else:
        model = MaskConditionedResidualDilatedTCN(**common)
    checkpoint_path = run_dir / model_kind / "latest_checkpoint.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("model_kind") != model_kind or checkpoint.get("step") != int(protocol["training"]["optimizer_steps"]):
        raise ValueError(f"{model_kind} checkpoint is not the fixed-budget terminal state")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, checkpoint_path


def run(training_run_dir: Path) -> dict:
    training_run_dir = training_run_dir.resolve()
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    from multistation_dataset import CHANNEL_CODES, MultistationMaskedDataset
    from multistation_scaling import MultistationScaler
    from multistation_torch_data import collate_model_inputs
    from train_conditional_diffusion_screen import _sha256

    run_manifest_path = training_run_dir / "run_manifest.json"
    train_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    if train_manifest.get("status") != "completed_fixed_step_train_only":
        raise PermissionError("Both fixed-step train-only candidates must finish before Florida is loaded")
    if train_manifest.get("model_status") != {"diffusion": "completed", "control": "completed"}:
        raise PermissionError("Both terminal checkpoints must be complete before validation inference")
    if train_manifest.get("final_test_used") or train_manifest.get("final_test_dataset_constructed"):
        raise PermissionError("Training run manifest indicates final-test access")

    root = Path(train_manifest.get("project_root", "/content/CEVRE_PRO_modeling_v1")).resolve()
    protocol_path = root / "configs/modeling/generative_diffusion_protocol_v1.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if _sha256(protocol_path) != train_manifest.get("protocol_sha256"):
        raise ValueError("Protocol changed after fixed-step training; refusing validation inference")
    training_code_paths = {
        "trainer": root / "src/modeling/train_conditional_diffusion_screen.py",
        "diffusion_model": root / "src/modeling/multistation_conditional_diffusion.py",
        "control_model": root / "src/modeling/multistation_control_tcn.py",
        "torch_data": root / "src/modeling/multistation_torch_data.py",
        "scaler": root / "src/modeling/multistation_scaling.py",
        "dataset": root / "src/modeling/multistation_dataset.py",
    }
    for name, path in training_code_paths.items():
        if train_manifest.get("training_code_sha256", {}).get(name) != _sha256(path):
            raise ValueError(f"Training source changed after the run for {name}")

    scaler = MultistationScaler.from_train_report(root, str(protocol["primary_scaler"]["candidate_id"]))
    if scaler.train_report_sha256 != train_manifest.get("scaler_train_report_sha256"):
        raise ValueError("Train-only scaler report changed after model training")
    for model_kind in ("diffusion", "control"):
        checkpoint_path = training_run_dir / model_kind / "latest_checkpoint.pt"
        if not checkpoint_path.exists() or _sha256(checkpoint_path) != train_manifest["checkpoint_sha256"].get(model_kind):
            raise ValueError(f"Terminal {model_kind} checkpoint hash mismatch")

    profile_path = Path(train_manifest["profile_report_path"])
    if _sha256(profile_path) != train_manifest.get("profile_sha256"):
        raise ValueError("The train-only profile report changed after training")
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    pipeline_profile_path = Path(train_manifest["pipeline_profile_path"])
    if _sha256(pipeline_profile_path) != train_manifest.get("pipeline_profile_sha256"):
        raise ValueError("The end-to-end train-only profile changed after training")
    pipeline_profile = json.loads(pipeline_profile_path.read_text(encoding="utf-8"))
    if (
        pipeline_profile.get("status") != "completed_train_only_prediction_pipeline_profile"
        or pipeline_profile.get("validation_dataset_constructed")
        or pipeline_profile.get("validation_targets_accessed")
        or pipeline_profile.get("final_test_dataset_constructed")
    ):
        raise PermissionError("End-to-end profile does not satisfy the train-only access contract")
    batch_size = int(profile["evaluation_batch_size_for_projection"])
    sample_chunk = int(profile["recommended_sample_chunk_size_by_memory"])
    num_samples = int(protocol["sampling_and_quantiles"]["samples_per_validation_example"])
    if sample_chunk != 8 or num_samples != 100:
        raise ValueError("Validation inference settings differ from the reviewed profile")
    if any(sample_chunk not in profile["safe_sample_chunk_sizes_by_family"][family] for family in FAMILY_ORDER):
        raise ValueError("Chosen sample chunk is not safe for every family")

    if not torch.cuda.is_available():
        raise RuntimeError("Validation prediction generation requires the profiled CUDA runtime")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    diffusion, diffusion_checkpoint = _load_model_weights(
        run_dir=training_run_dir, model_kind="diffusion", protocol=protocol, device=device
    )
    control, control_checkpoint = _load_model_weights(
        run_dir=training_run_dir, model_kind="control", protocol=protocol, device=device
    )

    # This is the only stage that constructs Florida validation. It uses the
    # target-free view throughout; target cells are read only by the later scorer.
    dataset = MultistationMaskedDataset(root, "validation")
    if dataset.role != "validation":
        raise RuntimeError("Prediction generation loaded a role other than validation")
    batches = _ordered_batches(dataset, batch_size)
    inference_dir = training_run_dir / "validation_inference"
    shard_dir = inference_dir / "prediction_shards"
    marker_dir = inference_dir / "completed_batches"
    shard_dir.mkdir(parents=True, exist_ok=True)
    marker_dir.mkdir(parents=True, exist_ok=True)

    identity = {
        "prediction_contract_id": "conditional_diffusion_matched_quantile_rows_v1",
        "status": "inference_in_progress_target_free",
        "training_run_id": train_manifest["run_id"],
        "training_run_manifest_sha256": _sha256(run_manifest_path),
        "protocol_sha256": _sha256(protocol_path),
        "prediction_generator_sha256": _sha256(Path(__file__).resolve()),
        "dataset_code_sha256": _sha256(root / "src/modeling/multistation_dataset.py"),
        "pipeline_profile_sha256": _sha256(pipeline_profile_path),
        "diffusion_checkpoint_sha256": _sha256(diffusion_checkpoint),
        "control_checkpoint_sha256": _sha256(control_checkpoint),
        "scaler_id": scaler.candidate_id,
        "scaler_train_report_sha256": scaler.train_report_sha256,
        "role": "validation",
        "split_id": dataset.split_manifest["split_id"],
        "mask_plan_id": dataset.mask_manifest["mask_plan_id"],
        "split_manifest_sha256": _sha256(root / "data/processed/multistation_v1/manifest.json"),
        "mask_manifest_sha256": _sha256(root / "data/processed/masks_multistation_v1/manifest.json"),
        "source_csv_sha256_by_station": {
            sid: station.source_csv_sha256 for sid, station in sorted(dataset.stations.items())
        },
        "mask_jsonl_sha256_by_station": {
            item["station_id"]: item["sha256"]
            for item in dataset.mask_manifest["station_outputs"]
            if item["station_role"] == "validation"
        },
        "validation_example_count": len(dataset.examples),
        "inference_batch_count": len(batches),
        "batch_size": batch_size,
        "diffusion_steps": int(protocol["diffusion_objective"]["training_steps"]),
        "samples_per_example": num_samples,
        "sample_chunk_size": sample_chunk,
        "prediction_quantiles": protocol["sampling_and_quantiles"]["prediction_quantiles"],
        "sample_seed": int(protocol["sampling_and_quantiles"]["sample_seed"]),
        "validation_targets_accessed": False,
        "final_test_dataset_constructed": False,
        "final_test_used": False,
    }
    inference_manifest_path = inference_dir / "inference_manifest.json"
    if inference_manifest_path.exists():
        existing = json.loads(inference_manifest_path.read_text(encoding="utf-8"))
        for key, value in identity.items():
            if key == "status":
                continue
            if existing.get(key) != value:
                raise ValueError(f"Inference resume identity mismatch for {key}")
    else:
        _atomic_json(inference_manifest_path, identity)

    completed_rows = 0
    for batch_id, batch in enumerate(batches):
        example_ids = [str(record["example_id"]) for _, _, record in batch]
        batch_key = f"{batch[0][2]['window_family']}|" + "|".join(example_ids)
        shard_path = shard_dir / f"batch_{batch_id:06d}.csv"
        marker_path = marker_dir / f"batch_{batch_id:06d}.json"
        if marker_path.exists():
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            expected_marker = {
                "batch_id": batch_id,
                "batch_key": batch_key,
                "example_ids": example_ids,
                "shard_path": str(shard_path),
            }
            if any(marker.get(key) != value for key, value in expected_marker.items()):
                raise ValueError(f"Completed batch marker identity mismatch at batch {batch_id}")
            if not shard_path.exists() or _sha256(shard_path) != marker.get("shard_sha256"):
                raise ValueError(f"Completed prediction shard hash mismatch at batch {batch_id}")
            completed_rows += int(marker["prediction_row_count"])
            continue

        if shard_path.exists():
            # A shard without its completion marker means the runtime stopped
            # between the two atomic writes. Regenerate just this deterministic batch.
            shard_path.unlink()
        indices = [index for index, _, _ in batch]
        visible = [dataset.model_inputs_at(index) for index in indices]
        condition = collate_model_inputs(visible, scaler).to(device)
        generator = torch.Generator(device=device).manual_seed(
            _batch_seed(int(protocol["sampling_and_quantiles"]["sample_seed"]), batch_key)
        )
        with torch.inference_mode():
            control_values = control(condition)
            samples = diffusion.sample(
                condition,
                num_samples=num_samples,
                sample_chunk_size=sample_chunk,
                generator=generator,
            )
        samples_np = samples.detach().cpu().numpy()
        control_np = control_values.detach().cpu().numpy()
        row_count = _write_prediction_shard(
            path=shard_path,
            batch=batch,
            scaled_samples=samples_np,
            control_scaled=control_np,
            scaler=scaler,
            quantile_levels=[float(level) for level in protocol["sampling_and_quantiles"]["prediction_quantiles"]],
        )
        marker = {
            "batch_id": batch_id,
            "batch_key": batch_key,
            "window_family": str(batch[0][2]["window_family"]),
            "example_ids": example_ids,
            "shard_path": str(shard_path),
            "shard_sha256": _sha256(shard_path),
            "prediction_row_count": row_count,
            "sample_count": num_samples,
            "sample_chunk_size": sample_chunk,
            "seed": _batch_seed(int(protocol["sampling_and_quantiles"]["sample_seed"]), batch_key),
            "validation_targets_accessed": False,
        }
        _atomic_json(marker_path, marker)
        completed_rows += row_count
        if batch_id % 100 == 0 or batch_id + 1 == len(batches):
            print(f"Target-free Florida inference: batch {batch_id + 1}/{len(batches)}")
        del visible, condition, control_values, samples, samples_np, control_np

    markers = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(marker_dir.glob("batch_*.json"))]
    if len(markers) != len(batches):
        raise ValueError("Not all expected target-free prediction batches have completion markers")
    identity.update(
        {
            "status": "completed_target_free_predictions",
            "prediction_row_count": completed_rows,
            "completed_batch_count": len(markers),
            "prediction_shards": [
                {"path": marker["shard_path"], "sha256": marker["shard_sha256"], "rows": marker["prediction_row_count"]}
                for marker in markers
            ],
            "completed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    )
    _atomic_json(inference_manifest_path, identity)
    summary = {
        "status": identity["status"],
        "training_run_id": train_manifest["run_id"],
        "validation_example_count": len(dataset.examples),
        "prediction_row_count": completed_rows,
        "completed_batch_count": len(markers),
        "sample_count": num_samples,
        "sample_chunk_size": sample_chunk,
        "validation_targets_accessed": False,
        "final_test_used": False,
        "inference_manifest": str(inference_manifest_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-run-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.training_run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
