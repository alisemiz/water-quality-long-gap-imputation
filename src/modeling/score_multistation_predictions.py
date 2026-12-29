"""Validate and score multistation V1 predictions in original physical units."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from multistation_dataset import (
    CHANNEL_CODES,
    MultistationMaskedDataset,
    resolve_project_path,
    sha256,
)


PREDICTION_COLUMNS = ["station_id", "example_id", "timestamp_utc", "parameter_code", "prediction"]
CONTRACT_ID = "multistation_prediction_artifact_v1"
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261030
CONFIDENCE_LEVEL = 0.95


def _example_metrics(errors: list[float]) -> dict:
    absolute = sorted(abs(value) for value in errors)
    return {
        "mae": statistics.fmean(absolute),
        "rmse": math.sqrt(statistics.fmean(value * value for value in errors)),
        "mean_error_prediction_minus_target": statistics.fmean(errors),
        "median_absolute_error": statistics.median(absolute),
        "p95_absolute_error": absolute[math.ceil(0.95 * len(absolute)) - 1],
        "scored_target_cells": len(errors),
    }


def _cluster_metric(examples: list[dict]) -> dict:
    return {
        metric: statistics.fmean(item[metric] for item in examples)
        for metric in (
            "mae",
            "rmse",
            "mean_error_prediction_minus_target",
            "median_absolute_error",
            "p95_absolute_error",
        )
    } | {
        "cluster_id": examples[0]["cluster_id"],
        "example_count": len(examples),
        "scored_target_cells": sum(item["scored_target_cells"] for item in examples),
    }


def _bootstrap_interval(values: list[dict], metric: str, rng: random.Random) -> list[float]:
    count = len(values)
    estimates = sorted(
        statistics.fmean(rng.choice(values)[metric] for _ in range(count))
        for _ in range(BOOTSTRAP_REPLICATES)
    )
    alpha = (1.0 - CONFIDENCE_LEVEL) / 2.0
    lower = math.floor(alpha * len(estimates))
    upper = math.ceil((1.0 - alpha) * len(estimates)) - 1
    return [estimates[lower], estimates[upper]]


def _validate_metadata(
    *,
    root: Path,
    metadata: dict,
    prediction_path: Path,
    dataset: MultistationMaskedDataset,
    role: str,
    window_family: str,
    split_manifest_rel: str,
    mask_manifest_rel: str,
) -> None:
    station_hashes = {
        station_id: station.source_csv_sha256
        for station_id, station in dataset.stations.items()
    }
    mask_outputs = {
        item["station_id"]: item
        for item in dataset.mask_manifest["station_outputs"]
        if item["station_id"] in dataset.stations
    }
    expected = {
        "prediction_artifact_contract_id": CONTRACT_ID,
        "split_id": dataset.split_manifest["split_id"],
        "mask_plan_id": dataset.mask_manifest["mask_plan_id"],
        "role": role,
        "window_family": window_family,
        "channel_order": list(CHANNEL_CODES),
        "source_csv_sha256_by_station": station_hashes,
        "mask_jsonl_sha256_by_station": {
            station_id: output["sha256"] for station_id, output in mask_outputs.items()
        },
        "split_manifest_sha256": sha256(root / split_manifest_rel),
        "mask_manifest_sha256": sha256(root / mask_manifest_rel),
        "mask_config_sha256": dataset.mask_manifest["mask_config_sha256"],
        "prediction_csv_sha256": sha256(prediction_path),
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Prediction metadata {key} mismatch")
    for key in ("scaler_id", "model_run_id", "created_at_utc"):
        if not isinstance(metadata.get(key), str) or not metadata[key].strip():
            raise ValueError(f"Prediction metadata requires non-empty {key}")
    try:
        created = datetime.fromisoformat(metadata["created_at_utc"].replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("Prediction metadata created_at_utc is not ISO-8601") from exc
    if created.tzinfo is None:
        raise ValueError("Prediction metadata created_at_utc must include a timezone")


def score_predictions(
    *,
    root: Path,
    predictions_rel: str,
    metadata_rel: str,
    output_rel: str,
    role: str,
    window_family: str,
    allow_final_test: bool = False,
    final_test_access_reason: str | None = None,
    final_freeze_manifest_rel: str | None = None,
) -> dict:
    if window_family not in {"short", "medium", "long"}:
        raise ValueError(f"Unknown window family: {window_family}")
    if role not in {"validation", "final_test"}:
        raise ValueError("Scoring role must be validation or final_test")
    if role == "final_test" and (
        not allow_final_test
        or not (final_test_access_reason or "").strip()
        or not (final_freeze_manifest_rel or "").strip()
    ):
        raise PermissionError("Final-test scoring requires explicit access, a freeze manifest and a recorded reason")

    split_manifest_rel = "data/processed/multistation_v1/manifest.json"
    split_validation_rel = "data/processed/multistation_v1/split_validation.json"
    mask_manifest_rel = "data/processed/masks_multistation_v1/manifest.json"
    root = root.resolve()
    prediction_path = resolve_project_path(root, predictions_rel)
    metadata_path = resolve_project_path(root, metadata_rel)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("Prediction metadata must be a JSON object")

    dataset = MultistationMaskedDataset(
        root,
        role,
        split_manifest_rel=split_manifest_rel,
        split_validation_rel=split_validation_rel,
        mask_manifest_rel=mask_manifest_rel,
        allow_final_test=allow_final_test,
        final_test_access_reason=final_test_access_reason,
        final_freeze_manifest_rel=final_freeze_manifest_rel,
    )
    _validate_metadata(
        root=root,
        metadata=metadata,
        prediction_path=prediction_path,
        dataset=dataset,
        role=role,
        window_family=window_family,
        split_manifest_rel=split_manifest_rel,
        mask_manifest_rel=mask_manifest_rel,
    )

    output_groups: dict[tuple[str, int, str], dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    intervals_by_group: dict[tuple[str, int, str], set[tuple[str, str]]] = defaultdict(set)
    examples_by_group: dict[tuple[str, int, str], int] = defaultdict(int)
    scored_cells = 0
    selected_examples = [
        (index, station_id, record)
        for index, (station_id, record) in enumerate(dataset.examples)
        if record["window_family"] == window_family
    ]
    selected_examples.sort(key=lambda item: (item[1], item[2]["example_id"]))
    if not selected_examples:
        raise ValueError(f"No manifest examples for role={role}, window_family={window_family}")

    with prediction_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != PREDICTION_COLUMNS:
            raise ValueError(f"Prediction CSV columns must be exactly {PREDICTION_COLUMNS}")
        actual = iter(reader)
        for index, station_id, record in selected_examples:
            errors_by_channel: dict[str, list[float]] = defaultdict(list)
            for expected_cell in dataset.iter_loss_cells(index):
                try:
                    row = next(actual)
                except StopIteration as exc:
                    raise ValueError(f"Missing prediction for {expected_cell}") from exc
                key_fields = ("station_id", "example_id", "timestamp_utc", "parameter_code")
                expected_key = tuple(expected_cell[field] for field in key_fields)
                actual_key = tuple(row[field] for field in key_fields)
                if actual_key != expected_key:
                    raise ValueError(f"Prediction row mismatch: expected {expected_key}, got {actual_key}")
                try:
                    prediction = float(row["prediction"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid prediction for {expected_key}") from exc
                if not math.isfinite(prediction):
                    raise ValueError(f"Nonfinite prediction for {expected_key}")
                errors_by_channel[expected_cell["parameter_code"]].append(prediction - expected_cell["target"])
                scored_cells += 1

            for code, errors in errors_by_channel.items():
                group_key = (record["pattern_id"], int(record["mask_duration_minutes"]), code)
                cluster_id = record["overlap_cluster_id"]
                if not cluster_id:
                    raise ValueError(f"Evaluation example lacks overlap_cluster_id: {record['example_id']}")
                metrics = _example_metrics(errors)
                output_groups[group_key][cluster_id].append(
                    {"example_id": record["example_id"], "cluster_id": cluster_id, **metrics}
                )
                intervals_by_group[group_key].add((record["mask_start_utc"], record["mask_end_exclusive_utc"]))
                examples_by_group[group_key] += 1

        try:
            extra = next(actual)
        except StopIteration:
            extra = None
        if extra is not None:
            raise ValueError(f"Unexpected extra prediction row: {extra}")

    minimum_clusters = int(dataset.mask_config["evaluation"]["minimum_independent_temporal_clusters_for_confidence_interval"])
    rng = random.Random(BOOTSTRAP_SEED)
    groups = []
    for group_key in sorted(output_groups):
        pattern_id, duration_minutes, code = group_key
        cluster_metrics = [
            _cluster_metric(examples)
            for _, examples in sorted(output_groups[group_key].items())
        ]
        group = {
            "window_family": window_family,
            "pattern_id": pattern_id,
            "mask_duration_minutes": duration_minutes,
            "parameter_code": code,
            "example_count": examples_by_group[group_key],
            "unique_blackout_intervals": len(intervals_by_group[group_key]),
            "overlap_clusters": len(cluster_metrics),
            "scored_target_cells": sum(item["scored_target_cells"] for item in cluster_metrics),
            "cluster_macro_mae": statistics.fmean(item["mae"] for item in cluster_metrics),
            "cluster_macro_rmse": statistics.fmean(item["rmse"] for item in cluster_metrics),
            "cluster_macro_mean_error": statistics.fmean(
                item["mean_error_prediction_minus_target"] for item in cluster_metrics
            ),
            "cluster_metrics": cluster_metrics,
        }
        if len(cluster_metrics) >= minimum_clusters:
            for metric, output_key in (
                ("mae", "cluster_macro_mae"),
                ("rmse", "cluster_macro_rmse"),
                ("mean_error_prediction_minus_target", "cluster_macro_mean_error"),
            ):
                group[f"{output_key}_bootstrap_95pct_ci"] = _bootstrap_interval(cluster_metrics, metric, rng)
        else:
            group["confidence_interval_status"] = "omitted_below_minimum_cluster_count"
        groups.append(group)

    report = {
        "status": "passed",
        "prediction_artifact_contract_id": CONTRACT_ID,
        "role": role,
        "window_family": window_family,
        "split_id": dataset.split_manifest["split_id"],
        "mask_plan_id": dataset.mask_manifest["mask_plan_id"],
        "model_run_id": metadata["model_run_id"],
        "scaler_id": metadata["scaler_id"],
        "station_ids": sorted(dataset.stations),
        "example_count": len(selected_examples),
        "scored_target_cells": scored_cells,
        "bootstrap": {
            "method": "overlap_cluster_resampling",
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "confidence_level": CONFIDENCE_LEVEL,
            "minimum_clusters": minimum_clusters,
        },
        "final_test_access_reason": final_test_access_reason if role == "final_test" else None,
        "final_freeze_manifest_sha256": dataset.final_freeze_manifest_sha256,
        "groups": groups,
    }
    output_path = resolve_project_path(root, output_rel)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--role", choices=("validation", "final_test"), required=True)
    parser.add_argument("--window-family", choices=("short", "medium", "long"), required=True)
    parser.add_argument("--allow-final-test", action="store_true")
    parser.add_argument("--final-test-access-reason")
    parser.add_argument("--final-freeze-manifest")
    args = parser.parse_args()
    report = score_predictions(
        root=args.root,
        predictions_rel=args.predictions,
        metadata_rel=args.metadata,
        output_rel=args.output,
        role=args.role,
        window_family=args.window_family,
        allow_final_test=args.allow_final_test,
        final_test_access_reason=args.final_test_access_reason,
        final_freeze_manifest_rel=args.final_freeze_manifest,
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "role": report["role"],
                "window_family": report["window_family"],
                "groups": len(report["groups"]),
                "scored_target_cells": report["scored_target_cells"],
                "output": args.output,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
