"""Score the completed paired Florida prediction shards once.

This command refuses to read validation target cells until the target-free
prediction manifest says every shard is complete. It reports train-IQR-
normalized macro WIS and q50 NMAE, with paired overlap-cluster bootstrap for
the deterministic-control q50 comparison. California is never constructed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


BOOTSTRAP_SEED = 20261030
CONFIDENCE = 0.95
MINIMUM_CLUSTERS = 10
FAMILY_ORDER = {"short": 0, "medium": 1, "long": 2}
PREDICTION_COLUMNS = [
    "station_id", "example_id", "timestamp_utc", "parameter_code",
    "diffusion_q05", "diffusion_q25", "diffusion_q50", "diffusion_q75", "diffusion_q95",
    "control_q50",
]
CELL_METRICS = (
    "diffusion_wis_physical",
    "diffusion_wis_nmae",
    "diffusion_q50_mae_physical",
    "diffusion_q50_nmae",
    "control_q50_mae_physical",
    "control_q50_nmae",
    "pinball_q05_physical",
    "pinball_q25_physical",
    "pinball_q50_physical",
    "pinball_q75_physical",
    "pinball_q95_physical",
    "coverage_50",
    "width_50_physical",
    "coverage_90",
    "width_90_physical",
)


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _wis(target: float, quantiles: list[float]) -> float:
    q05, q25, q50, q75, q95 = quantiles

    def interval_score(lower: float, upper: float, alpha: float) -> float:
        score = upper - lower
        if target < lower:
            score += (2.0 / alpha) * (lower - target)
        elif target > upper:
            score += (2.0 / alpha) * (target - upper)
        return score

    return (
        0.5 * abs(target - q50)
        + 0.25 * interval_score(q25, q75, 0.5)
        + 0.05 * interval_score(q05, q95, 0.1)
    ) / 2.5


def _pinball(target: float, prediction: float, level: float) -> float:
    error = target - prediction
    return max(level * error, (level - 1.0) * error)


def _macro(leaf_scores: dict[tuple[str, str, int, str], float], channel_order: list[str]) -> tuple[float, dict, dict]:
    by_channel_family: dict[str, dict[str, float]] = {}
    for channel in channel_order:
        family_scores: dict[str, float] = {}
        for family in ("short", "medium", "long"):
            patterns = sorted({key[1] for key in leaf_scores if key[0] == family and key[3] == channel})
            pattern_scores = []
            for pattern in patterns:
                durations = [
                    value for (row_family, row_pattern, _duration, row_channel), value in leaf_scores.items()
                    if row_family == family and row_pattern == pattern and row_channel == channel
                ]
                if durations:
                    pattern_scores.append(statistics.fmean(durations))
            if pattern_scores:
                family_scores[family] = statistics.fmean(pattern_scores)
        if family_scores:
            by_channel_family[channel] = family_scores
    if not by_channel_family:
        raise ValueError("No eligible macro strata remain after the minimum-cluster rule")
    by_channel = {
        channel: statistics.fmean(scores.values())
        for channel, scores in by_channel_family.items()
    }
    overall = statistics.fmean(by_channel.values())
    by_family = {
        family: statistics.fmean(
            values[family] for values in by_channel_family.values() if family in values
        )
        for family in ("short", "medium", "long")
        if any(family in values for values in by_channel_family.values())
    }
    return overall, by_channel, by_family


def _percentile_interval(values: list[float]) -> list[float]:
    ordered = sorted(values)
    alpha = (1.0 - CONFIDENCE) / 2.0
    lower = math.floor(alpha * len(ordered))
    upper = math.ceil((1.0 - alpha) * len(ordered)) - 1
    return [ordered[lower], ordered[upper]]


def run(training_run_dir: Path, *, bootstrap_replicates: int = 2000) -> dict:
    if bootstrap_replicates != 2000:
        raise ValueError("The frozen protocol requires exactly 2,000 bootstrap replicates")
    training_run_dir = training_run_dir.resolve()
    train_manifest_path = training_run_dir / "run_manifest.json"
    train_manifest = json.loads(train_manifest_path.read_text(encoding="utf-8"))
    if train_manifest.get("status") != "completed_fixed_step_train_only":
        raise PermissionError("Fixed-step train-only models are not complete")
    if train_manifest.get("final_test_used") or train_manifest.get("final_test_dataset_constructed"):
        raise PermissionError("Training run manifest indicates final-test access")

    inference_dir = training_run_dir / "validation_inference"
    inference_manifest_path = inference_dir / "inference_manifest.json"
    inference = json.loads(inference_manifest_path.read_text(encoding="utf-8"))
    if inference.get("status") != "completed_target_free_predictions":
        raise PermissionError("Florida target scoring is locked until every target-free prediction shard is complete")
    if inference.get("validation_targets_accessed") or inference.get("final_test_used"):
        raise PermissionError("Inference manifest violates the target/test access contract")
    if inference.get("training_run_manifest_sha256") != _sha256(train_manifest_path):
        raise ValueError("Inference artifacts were generated from a different training manifest")

    root = Path(train_manifest["project_root"]).resolve()
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    from multistation_dataset import CHANNEL_CODES, MultistationMaskedDataset

    protocol_path = root / "configs/modeling/generative_diffusion_protocol_v1.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if _sha256(protocol_path) != train_manifest.get("protocol_sha256"):
        raise ValueError("Protocol changed after training")
    bootstrap_protocol = protocol["validation_policy"]["paired_bootstrap"]
    if int(bootstrap_protocol["replicates"]) != bootstrap_replicates:
        raise ValueError("Requested bootstrap replicate count differs from the frozen protocol")
    if int(bootstrap_protocol["minimum_clusters_per_stratum"]) != MINIMUM_CLUSTERS:
        raise ValueError("Scorer minimum-cluster rule differs from the frozen protocol")
    if int(bootstrap_protocol["seed"]) != BOOTSTRAP_SEED or float(bootstrap_protocol["confidence_level"]) != CONFIDENCE:
        raise ValueError("Scorer bootstrap seed or confidence level differs from the frozen protocol")
    scaler_report_path = root / "data/interim/modeling/multistation_train_scaler_candidates_v1.json"
    scaler_report = json.loads(scaler_report_path.read_text(encoding="utf-8"))
    if _sha256(scaler_report_path) != train_manifest.get("scaler_train_report_sha256"):
        raise ValueError("Train-only scaler report changed after training")
    train_iqr = {
        code: float(scaler_report["pooled_train_statistics"][code]["iqr"])
        for code in CHANNEL_CODES
    }
    if any(not math.isfinite(value) or value <= 0 for value in train_iqr.values()):
        raise ValueError("Train-fitted IQR normalizers must be finite and positive")

    # Construct validation only after the manifest certifies that every
    # prediction quantile is already materialized and saved.
    dataset = MultistationMaskedDataset(root, "validation")
    if dataset.role != "validation" or len(dataset.examples) != int(inference["validation_example_count"]):
        raise ValueError("Validation dataset identity differs from target-free inference")
    if dataset.split_manifest["split_id"] != inference["split_id"] or dataset.mask_manifest["mask_plan_id"] != inference["mask_plan_id"]:
        raise ValueError("Validation split or mask plan changed after prediction generation")
    if inference.get("protocol_sha256") != _sha256(protocol_path):
        raise ValueError("Inference protocol hash differs from the scoring protocol")
    generator_path = root / "src/modeling/generate_conditional_diffusion_predictions.py"
    if inference.get("prediction_generator_sha256") != _sha256(generator_path):
        raise ValueError("Prediction generator source changed after inference")
    dataset_code_path = root / "src/modeling/multistation_dataset.py"
    if inference.get("dataset_code_sha256") != _sha256(dataset_code_path):
        raise ValueError("Dataset loader source changed after inference")
    pipeline_profile_path = Path(train_manifest["pipeline_profile_path"])
    if _sha256(pipeline_profile_path) != train_manifest.get("pipeline_profile_sha256"):
        raise ValueError("The train-only end-to-end profile changed after training")
    if inference.get("split_manifest_sha256") != _sha256(root / "data/processed/multistation_v1/manifest.json"):
        raise ValueError("Split manifest changed after prediction generation")
    if inference.get("mask_manifest_sha256") != _sha256(root / "data/processed/masks_multistation_v1/manifest.json"):
        raise ValueError("Mask manifest changed after prediction generation")
    expected_sources = {sid: station.source_csv_sha256 for sid, station in sorted(dataset.stations.items())}
    if inference.get("source_csv_sha256_by_station") != expected_sources:
        raise ValueError("Validation source CSV hashes differ from the prediction manifest")
    expected_masks = {
        item["station_id"]: item["sha256"]
        for item in dataset.mask_manifest["station_outputs"]
        if item["station_role"] == "validation"
    }
    if inference.get("mask_jsonl_sha256_by_station") != expected_masks:
        raise ValueError("Validation mask hashes differ from the prediction manifest")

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
    eval_batch_size = int(inference["batch_size"])
    batches = []
    for family in ("short", "medium", "long"):
        family_rows = [row for row in rows if str(row[2]["window_family"]) == family]
        for start in range(0, len(family_rows), eval_batch_size):
            batches.append(family_rows[start : start + eval_batch_size])
    markers_dir = inference_dir / "completed_batches"
    shard_dir = inference_dir / "prediction_shards"
    markers = sorted(markers_dir.glob("batch_*.json"))
    manifest_shards = inference.get("prediction_shards", [])
    if len(markers) != len(batches) or len(manifest_shards) != len(batches):
        raise ValueError("Prediction shard count does not match the validation batch schedule")

    # Leaf stratum -> overlap cluster -> per-example metric rows.
    by_stratum_cluster: dict[tuple[str, str, int, str], dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    scored_rows = 0
    for batch_id, batch in enumerate(batches):
        shard_path = shard_dir / f"batch_{batch_id:06d}.csv"
        marker_path = markers_dir / f"batch_{batch_id:06d}.json"
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if marker.get("batch_id") != batch_id or marker.get("shard_sha256") != _sha256(shard_path):
            raise ValueError(f"Prediction shard/marker mismatch at batch {batch_id}")
        manifest_shard = manifest_shards[batch_id]
        if (
            manifest_shard.get("path") != str(shard_path)
            or manifest_shard.get("sha256") != marker.get("shard_sha256")
            or int(manifest_shard.get("rows", -1)) != int(marker.get("prediction_row_count", -2))
        ):
            raise ValueError(f"Prediction manifest entry mismatch at batch {batch_id}")
        batch_ids = [str(record["example_id"]) for _, _, record in batch]
        if marker.get("example_ids") != batch_ids:
            raise ValueError(f"Prediction batch example order mismatch at batch {batch_id}")
        with shard_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != PREDICTION_COLUMNS:
                raise ValueError(f"Unexpected prediction columns in {shard_path}")
            actual = iter(reader)
            shard_rows = 0
            for index, station_id, record in batch:
                values_by_channel: dict[str, list[dict[str, float]]] = defaultdict(list)
                for expected in dataset.iter_loss_cells(index):
                    try:
                        row = next(actual)
                    except StopIteration as exc:
                        raise ValueError(f"Prediction shard ended before {expected}") from exc
                    actual_key = tuple(row[key] for key in ("station_id", "example_id", "timestamp_utc", "parameter_code"))
                    expected_key = tuple(str(expected[key]) for key in ("station_id", "example_id", "timestamp_utc", "parameter_code"))
                    if actual_key != expected_key:
                        raise ValueError(f"Prediction/target key mismatch: expected {expected_key}, got {actual_key}")
                    try:
                        quantiles = [float(row[f"diffusion_{name}"]) for name in ("q05", "q25", "q50", "q75", "q95")]
                        control_q50 = float(row["control_q50"])
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"Invalid prediction at {expected_key}") from exc
                    target = float(expected["target"])
                    if not all(math.isfinite(value) for value in [*quantiles, control_q50, target]):
                        raise ValueError(f"Nonfinite score input at {expected_key}")
                    if any(left > right for left, right in zip(quantiles, quantiles[1:])):
                        raise ValueError(f"Nonmonotone diffusion quantiles at {expected_key}")
                    code = str(expected["parameter_code"])
                    normalizer = train_iqr[code]
                    levels = (0.05, 0.25, 0.5, 0.75, 0.95)
                    wis_physical = _wis(target, quantiles)
                    values_by_channel[code].append(
                        {
                            "diffusion_wis_physical": wis_physical,
                            "diffusion_wis_nmae": wis_physical / normalizer,
                            "diffusion_q50_mae_physical": abs(quantiles[2] - target),
                            "diffusion_q50_nmae": abs(quantiles[2] - target) / normalizer,
                            "control_q50_mae_physical": abs(control_q50 - target),
                            "control_q50_nmae": abs(control_q50 - target) / normalizer,
                            **{
                                f"pinball_q{int(level * 100):02d}_physical": _pinball(target, value, level)
                                for value, level in zip(quantiles, levels)
                            },
                            "coverage_50": float(quantiles[1] <= target <= quantiles[3]),
                            "width_50_physical": quantiles[3] - quantiles[1],
                            "coverage_90": float(quantiles[0] <= target <= quantiles[4]),
                            "width_90_physical": quantiles[4] - quantiles[0],
                        }
                    )
                    scored_rows += 1
                    shard_rows += 1
                cluster_id = str(record.get("overlap_cluster_id", ""))
                if not cluster_id:
                    raise ValueError(f"Validation example lacks overlap_cluster_id: {record['example_id']}")
                for code, cell_values in values_by_channel.items():
                    key = (
                        str(record["window_family"]),
                        str(record["pattern_id"]),
                        int(record["mask_duration_minutes"]),
                        code,
                    )
                    by_stratum_cluster[key][cluster_id].append(
                        {
                            "example_id": str(record["example_id"]),
                            **{metric: statistics.fmean(value[metric] for value in cell_values) for metric in CELL_METRICS},
                            "scored_target_cells": len(cell_values),
                        }
                    )
            if next(actual, None) is not None:
                raise ValueError(f"Unexpected extra prediction row in {shard_path}")
            if shard_rows != int(marker.get("prediction_row_count", -1)):
                raise ValueError(f"Prediction row count differs from marker at batch {batch_id}")

    cluster_values: dict[tuple[str, str, int, str], dict[str, dict[str, float]]] = {}
    stratum_reports = []
    excluded_strata = []
    for key in sorted(by_stratum_cluster):
        cluster_map = {}
        for cluster_id, examples in sorted(by_stratum_cluster[key].items()):
            cluster_map[cluster_id] = {
                metric: statistics.fmean(float(example[metric]) for example in examples)
                for metric in CELL_METRICS
            }
        included = len(cluster_map) >= MINIMUM_CLUSTERS
        if included:
            cluster_values[key] = cluster_map
        else:
            excluded_strata.append(
                {"window_family": key[0], "pattern_id": key[1], "mask_duration_minutes": key[2],
                 "parameter_code": key[3], "overlap_cluster_count": len(cluster_map)}
            )
        stratum_report = {
                "window_family": key[0],
                "pattern_id": key[1],
                "mask_duration_minutes": key[2],
                "parameter_code": key[3],
                "overlap_cluster_count": len(cluster_map),
                "included_in_macro_and_bootstrap": included,
                "cluster_ids": sorted(cluster_map),
                "cluster_macro_metrics": {
                    metric: statistics.fmean(row[metric] for row in cluster_map.values())
                    for metric in CELL_METRICS
                },
            }
        stratum_reports.append(stratum_report)

    point = {}
    channel_family = {}
    for metric in CELL_METRICS:
        leaves = {
            key: statistics.fmean(cluster[metric] for cluster in clusters.values())
            for key, clusters in cluster_values.items()
        }
        point[metric], by_channel, by_family = _macro(leaves, list(CHANNEL_CODES))
        channel_family[metric] = {"by_channel": by_channel, "by_family": by_family}
    paired_delta = point["diffusion_q50_nmae"] - point["control_q50_nmae"]

    rng = random.Random(BOOTSTRAP_SEED)
    bootstrap_values = {name: [] for name in (
        "diffusion_wis_nmae", "diffusion_q50_nmae", "control_q50_nmae", "q50_delta"
    )}
    stratum_keys = sorted(cluster_values)
    if not stratum_keys:
        raise ValueError("No strata meet the minimum overlap-cluster count")
    for _ in range(bootstrap_replicates):
        replicate_leaf = {name: {} for name in ("diffusion_wis_nmae", "diffusion_q50_nmae", "control_q50_nmae")}
        for key in stratum_keys:
            cluster_map = cluster_values[key]
            cluster_ids = sorted(cluster_map)
            sampled_ids = [rng.choice(cluster_ids) for _ in cluster_ids]
            for metric in replicate_leaf:
                replicate_leaf[metric][key] = statistics.fmean(cluster_map[cid][metric] for cid in sampled_ids)
        rep_scores = {
            metric: _macro(values, list(CHANNEL_CODES))[0]
            for metric, values in replicate_leaf.items()
        }
        bootstrap_values["diffusion_wis_nmae"].append(rep_scores["diffusion_wis_nmae"])
        bootstrap_values["diffusion_q50_nmae"].append(rep_scores["diffusion_q50_nmae"])
        bootstrap_values["control_q50_nmae"].append(rep_scores["control_q50_nmae"])
        bootstrap_values["q50_delta"].append(rep_scores["diffusion_q50_nmae"] - rep_scores["control_q50_nmae"])

    report = {
        "status": "completed_single_florida_validation_score",
        "role": "validation",
        "station_ids": sorted(dataset.stations),
        "validation_example_count": len(dataset.examples),
        "scored_target_cell_rows": scored_rows,
        "training_run_id": train_manifest["run_id"],
        "training_run_manifest_sha256": _sha256(train_manifest_path),
        "inference_manifest_sha256": _sha256(inference_manifest_path),
        "scorer_code_sha256": _sha256(Path(__file__).resolve()),
        "protocol_sha256": _sha256(protocol_path),
        "scaler_id": train_manifest["scaler_id"],
        "metric_aggregation": "cluster mean -> duration -> pattern -> family -> channel; equal weight at each eligible level",
        "minimum_clusters_per_stratum": MINIMUM_CLUSTERS,
        "excluded_strata_count": len(excluded_strata),
        "excluded_strata": excluded_strata,
        "macro_metrics": {
            "diffusion_train_iqr_normalized_macro_wis": {
                "point": point["diffusion_wis_nmae"],
                "bootstrap_95pct_ci": _percentile_interval(bootstrap_values["diffusion_wis_nmae"]),
            },
            "diffusion_q50_train_iqr_normalized_macro_mae": {
                "point": point["diffusion_q50_nmae"],
                "bootstrap_95pct_ci": _percentile_interval(bootstrap_values["diffusion_q50_nmae"]),
            },
            "control_q50_train_iqr_normalized_macro_mae": {
                "point": point["control_q50_nmae"],
                "bootstrap_95pct_ci": _percentile_interval(bootstrap_values["control_q50_nmae"]),
            },
            "paired_q50_delta_diffusion_minus_control": {
                "point": paired_delta,
                "bootstrap_95pct_ci": _percentile_interval(bootstrap_values["q50_delta"]),
                "negative_favors": "diffusion",
            },
        },
        "secondary_physical_unit_and_coverage_metrics_by_channel_and_family": channel_family,
        "secondary_macro_metrics": {
            metric: point[metric]
            for metric in CELL_METRICS
            if metric not in {"diffusion_wis_nmae", "diffusion_q50_nmae", "control_q50_nmae"}
        },
        "strata": stratum_reports,
        "bootstrap": {
            "method": "stratified overlap-cluster resampling with paired q50 cluster draws",
            "replicates": bootstrap_replicates,
            "seed": BOOTSTRAP_SEED,
            "confidence_level": CONFIDENCE,
            "diffusion_wis_interval_scope": "single-candidate diffusion bootstrap",
            "q50_comparison_scope": "same resampled overlap clusters for diffusion and control in every stratum",
        },
        "validation_targets_accessed_after_all_predictions": True,
        "final_test_dataset_constructed": False,
        "final_test_used": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    output_path = inference_dir / "validation_score_report.json"
    _atomic_json(output_path, report)
    summary = {
        "status": report["status"],
        "role": report["role"],
        "scored_target_cell_rows": scored_rows,
        "diffusion_normalized_macro_wis": point["diffusion_wis_nmae"],
        "diffusion_q50_macro_nmae": point["diffusion_q50_nmae"],
        "control_q50_macro_nmae": point["control_q50_nmae"],
        "paired_q50_delta": paired_delta,
        "excluded_strata_count": len(excluded_strata),
        "final_test_used": False,
        "output": str(output_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-run-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    args = parser.parse_args()
    run(args.training_run_dir, bootstrap_replicates=args.bootstrap_replicates)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
