"""Profile the complete prediction-generation path using train inputs only.

The benchmark includes target-free input collation, control forward inference,
100-draw diffusion sampling, inverse scaling, quantile calculation and one
prediction-shard write per batch. Historical Florida row counts are used only
as projection metadata. No optimizer update, validation target or final-test
dataset is accessed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch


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


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run(root: Path, output_dir: Path, memory_profile_path: Path, *, repeats: int = 2) -> dict:
    root = root.resolve()
    output_dir = output_dir.resolve()
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))

    import numpy as np
    from generate_conditional_diffusion_predictions import _write_prediction_shard
    from multistation_conditional_diffusion import MaskConditionedResidualDilatedDiffusion
    from multistation_control_tcn import MaskConditionedResidualDilatedTCN
    from multistation_dataset import MultistationMaskedDataset
    from multistation_scaling import MultistationScaler
    from multistation_torch_data import collate_model_inputs

    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    memory_profile = json.loads(memory_profile_path.read_text(encoding="utf-8"))
    if (
        memory_profile.get("status") != "completed_train_only_conditional_diffusion_profile"
        or memory_profile.get("role_loaded") != "train"
        or memory_profile.get("optimizer_steps") != 0
        or memory_profile.get("validation_dataset_constructed")
        or memory_profile.get("final_test_dataset_constructed")
    ):
        raise ValueError("The required memory profile did not pass its train-only, zero-update gate")
    protocol_path = root / "configs/modeling/generative_diffusion_protocol_v1.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    training = protocol["training"]
    objective = protocol["diffusion_objective"]
    model_protocol = protocol["candidate_model"]
    sampling = protocol["sampling_and_quantiles"]
    batch_size = int(memory_profile["evaluation_batch_size_for_projection"])
    sample_chunk = int(memory_profile["recommended_sample_chunk_size_by_memory"])
    sample_count = int(sampling["samples_per_validation_example"])
    if memory_profile.get("protocol_id") != protocol.get("protocol_id"):
        raise ValueError("Memory profile protocol ID differs from this project")
    if memory_profile.get("batch_size") != batch_size:
        raise ValueError("Memory profile batch size differs from this protocol")
    if memory_profile.get("training_optimizer_steps_proposed") != int(training["optimizer_steps"]):
        raise ValueError("Memory profile optimizer-step budget differs from this protocol")
    if memory_profile.get("evaluation_draw_count_proposed") != sample_count:
        raise ValueError("Memory profile draw count differs from this protocol")
    if memory_profile.get("evaluation_diffusion_steps_proposed") != int(objective["training_steps"]):
        raise ValueError("Memory profile diffusion-step count differs from this protocol")
    if sample_chunk != 8 or sample_count != 100:
        raise ValueError("The end-to-end profile expects the reviewed chunk=8 and 100-draw settings")
    if any(sample_chunk not in memory_profile["safe_sample_chunk_sizes_by_family"][family] for family in ("short", "medium", "long")):
        raise ValueError("Selected sample chunk is not safe for every family")

    if not torch.cuda.is_available():
        raise RuntimeError("This profile requires the profiled CUDA runtime")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    dataset = MultistationMaskedDataset(root, "train")
    if dataset.role != "train":
        raise RuntimeError("End-to-end prediction profile may load only train")
    scaler = MultistationScaler.from_train_report(root, str(protocol["primary_scaler"]["candidate_id"]))

    backbone = model_protocol["backbone"]
    common = {
        "base_channels": int(backbone["base_channels"]),
        "groups": int(backbone["normalization_groups"]),
        "dilations": tuple(int(value) for value in backbone["dilations"]),
    }
    torch.manual_seed(int(training["training_seed"]))
    torch.cuda.manual_seed_all(int(training["training_seed"]))
    diffusion = MaskConditionedResidualDilatedDiffusion(
        **common,
        diffusion_steps=int(objective["training_steps"]),
        beta_start=float(objective["beta_start"]),
        beta_end=float(objective["beta_end"]),
        timestep_embedding_dim=int(model_protocol["diffusion_step_embedding_dim"]),
    ).to(device).eval()
    control = MaskConditionedResidualDilatedTCN(**common).to(device).eval()

    chosen_by_family = {}
    for family in ("short", "medium", "long"):
        indices = [
            index for index, (_station_id, record) in enumerate(dataset.examples)
            if record["window_family"] == family
        ][:batch_size]
        if len(indices) != batch_size:
            raise ValueError(f"Not enough train-only examples to profile {family}")
        chosen_by_family[family] = indices

    runtime_profile: dict[str, dict] = {}
    temporary_files: list[Path] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        for family, indices in chosen_by_family.items():
            batch = [
                (index, dataset.examples[index][0], dataset.examples[index][1])
                for index in indices
            ]
            visible = [dataset.model_inputs_at(index) for index in indices]
            condition = collate_model_inputs(visible, scaler).to(device)
            # Warm the same model kernels but do not include startup latency.
            warmup_generator = torch.Generator(device=device).manual_seed(901 + len(indices))
            with torch.inference_mode():
                _ = control(condition)
                _ = diffusion.sample(condition, num_samples=8, sample_chunk_size=sample_chunk, generator=warmup_generator)
            _sync(device)
            del warmup_generator

            elapsed_runs = []
            peak_allocated = 0
            peak_reserved = 0
            rows_per_batch = None
            for repeat in range(repeats):
                torch.cuda.reset_peak_memory_stats(device)
                start = time.perf_counter()
                # Rebuild target-free conditioning inside the timed region.
                visible = [dataset.model_inputs_at(index) for index in indices]
                condition = collate_model_inputs(visible, scaler).to(device)
                generator = torch.Generator(device=device).manual_seed(20261123 + repeat)
                with torch.inference_mode():
                    control_scaled = control(condition)
                    samples = diffusion.sample(
                        condition,
                        num_samples=sample_count,
                        sample_chunk_size=sample_chunk,
                        generator=generator,
                    )
                samples_np = samples.detach().cpu().numpy()
                control_np = control_scaled.detach().cpu().numpy()
                temp_path = output_dir / f".prediction_pipeline_profile_{family}_{repeat}.csv"
                marker_path = output_dir / f".prediction_pipeline_profile_{family}_{repeat}.json"
                temporary_files.append(temp_path)
                temporary_files.append(marker_path)
                rows_per_batch = _write_prediction_shard(
                    path=temp_path,
                    batch=batch,
                    scaled_samples=samples_np,
                    control_scaled=control_np,
                    scaler=scaler,
                    quantile_levels=[float(value) for value in sampling["prediction_quantiles"]],
                )
                shard_sha256 = _sha256(temp_path)
                example_ids = [str(record["example_id"]) for _, _, record in batch]
                _atomic_json(
                    marker_path,
                    {
                        "batch_id": repeat,
                        "batch_key": f"{family}|" + "|".join(example_ids),
                        "example_ids": example_ids,
                        "shard_sha256": shard_sha256,
                        "prediction_row_count": rows_per_batch,
                        "sample_count": sample_count,
                        "sample_chunk_size": sample_chunk,
                    },
                )
                _sync(device)
                elapsed_runs.append(time.perf_counter() - start)
                peak_allocated = max(peak_allocated, int(torch.cuda.max_memory_allocated(device)))
                peak_reserved = max(peak_reserved, int(torch.cuda.max_memory_reserved(device)))
                del visible, condition, generator, control_scaled, samples, samples_np, control_np
                temp_path.unlink(missing_ok=True)
            runtime_profile[family] = {
                "window_steps": int(dataset.examples[indices[0]][1]["window_steps"]),
                "batch_size": batch_size,
                "repeats_seconds": elapsed_runs,
                "median_end_to_end_batch_seconds": float(statistics.median(elapsed_runs)),
                "prediction_rows_written_per_batch": int(rows_per_batch or 0),
                "peak_cuda_memory_allocated_bytes": peak_allocated,
                "peak_cuda_memory_reserved_bytes": peak_reserved,
                "included_operations": [
                    "train-only model-input construction",
                    "train-only input scaling and collation",
                    "matched control forward inference",
                    "100-draw diffusion sampling at 50 reverse steps",
                    "inverse scaling and five-quantile computation",
                    "one CSV prediction-shard write and SHA-256 calculation per evaluation batch",
                    "one atomic completion-marker JSON write per evaluation batch",
                ],
            }
    finally:
        for path in temporary_files:
            path.unlink(missing_ok=True)
            path.with_name(path.name + ".tmp").unlink(missing_ok=True)

    validation_counts = memory_profile["validation_example_counts_used_as_metadata_only"]
    estimate_by_family = {
        family: math.ceil(int(validation_counts[family]) / batch_size)
        * runtime_profile[family]["median_end_to_end_batch_seconds"]
        for family in ("short", "medium", "long")
    }
    estimate_total = float(sum(estimate_by_family.values()))
    total_cuda_memory = int(torch.cuda.get_device_properties(0).total_memory)
    memory_headroom_fraction = float(memory_profile["sample_chunk_memory_headroom_fraction"])
    memory_safe = all(
        result["peak_cuda_memory_reserved_bytes"] <= total_cuda_memory * memory_headroom_fraction
        for result in runtime_profile.values()
    )
    report = {
        "diagnostic_id": "train_only_prediction_pipeline_profile_v1",
        "status": "completed_train_only_prediction_pipeline_profile",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256(protocol_path),
        "memory_profile_sha256": _sha256(memory_profile_path),
        "prediction_generator_sha256": _sha256(Path(__file__).resolve().parent / "generate_conditional_diffusion_predictions.py"),
        "profile_script_sha256": _sha256(Path(__file__).resolve()),
        "diffusion_model_code_sha256": _sha256(Path(__file__).resolve().parent / "multistation_conditional_diffusion.py"),
        "control_model_code_sha256": _sha256(Path(__file__).resolve().parent / "multistation_control_tcn.py"),
        "torch_data_code_sha256": _sha256(Path(__file__).resolve().parent / "multistation_torch_data.py"),
        "scaler_code_sha256": _sha256(Path(__file__).resolve().parent / "multistation_scaling.py"),
        "dataset_code_sha256": _sha256(Path(__file__).resolve().parent / "multistation_dataset.py"),
        "role_loaded": dataset.role,
        "train_example_count": len(dataset.examples),
        "station_ids": sorted(dataset.stations),
        "scaler_id": scaler.candidate_id,
        "scaler_train_report_sha256": scaler.train_report_sha256,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0),
        "total_cuda_memory_bytes": total_cuda_memory,
        "memory_headroom_fraction": memory_headroom_fraction,
        "memory_safe_for_all_families": memory_safe,
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "python_version": __import__("sys").version.split()[0],
        "batch_size": batch_size,
        "diffusion_steps": int(objective["training_steps"]),
        "samples_per_example": sample_count,
        "sample_chunk_size": sample_chunk,
        "optimizer_steps": 0,
        "model_weights_updated": False,
        "family_results": runtime_profile,
        "validation_example_counts_used_as_metadata_only": validation_counts,
        "projected_prediction_generation_runtime_seconds_by_family": estimate_by_family,
        "projected_prediction_generation_runtime_seconds_total": estimate_total,
        "feasibility_status": "memory_safe_runtime_projected" if memory_safe else "full_draw_memory_exceeds_headroom",
        "runtime_scope_note": "Includes model inference, inverse scaling, quantiles, one output shard write and hash, and one atomic completion-marker write per evaluation batch. Excludes validation dataset construction, final directory/manifest reconciliation, and the later CPU scoring/bootstrap pass; this remains a projection, not an observed full Florida run.",
        "validation_dataset_constructed": False,
        "validation_targets_accessed": False,
        "final_test_dataset_constructed": False,
        "final_test_used": False,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"train_only_prediction_pipeline_profile_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    _atomic_json(output_path, report)
    summary = {
        "status": report["status"],
        "feasibility_status": report["feasibility_status"],
        "device_name": report["device_name"],
        "optimizer_steps": 0,
        "model_weights_updated": False,
        "projected_prediction_generation_runtime_seconds_by_family": estimate_by_family,
        "projected_prediction_generation_runtime_seconds_total": estimate_total,
        "validation_dataset_constructed": False,
        "validation_targets_accessed": False,
        "final_test_dataset_constructed": False,
        "output": str(output_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/content/CEVRE_PRO_modeling_v1"))
    parser.add_argument("--output-dir", type=Path, default=Path("/content/drive/MyDrive/CEVRE_PRO_COLAB_RUNS"))
    parser.add_argument("--memory-profile", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    run(args.root, args.output_dir, args.memory_profile, repeats=args.repeats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
