"""Validate and score quantile forecasts for multistation V1 hidden targets."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from multistation_dataset import CHANNEL_CODES, MultistationMaskedDataset, resolve_project_path, sha256


CONTRACT_ID = "multistation_quantile_prediction_v1"
CONTRACT_REL = "configs/modeling/quantile_prediction_contract_v1.json"
SPLIT_MANIFEST_REL = "data/processed/multistation_v1/manifest.json"
SPLIT_VALIDATION_REL = "data/processed/multistation_v1/split_validation.json"
MASK_MANIFEST_REL = "data/processed/masks_multistation_v1/manifest.json"
KEY_COLUMNS = ["station_id", "example_id", "timestamp_utc", "parameter_code"]


def _fmean(values: list[float]) -> float:
    if not values:
        raise ValueError("Cannot aggregate an empty metric list")
    return statistics.fmean(values)


def _weighted_interval_score(y: float, q05: float, q25: float, q50: float, q75: float, q95: float) -> float:
    absolute_median_error = abs(y - q50)

    def interval_score(lower: float, upper: float, alpha: float) -> float:
        score = upper - lower
        if y < lower:
            score += (2.0 / alpha) * (lower - y)
        elif y > upper:
            score += (2.0 / alpha) * (y - upper)
        return score

    score_50 = interval_score(q25, q75, 0.5)
    score_90 = interval_score(q05, q95, 0.1)
    return (0.5 * absolute_median_error + 0.25 * score_50 + 0.05 * score_90) / 2.5


def _pinball_loss(y: float, quantile_value: float, level: float) -> float:
    error = y - quantile_value
    return max(level * error, (level - 1.0) * error)


def _bootstrap_interval(
    cluster_values: list[dict],
    metric: str,
    *,
    replicates: int,
    confidence_level: float,
    rng: random.Random,
) -> list[float]:
    cluster_count = len(cluster_values)
    estimates = sorted(
        _fmean([rng.choice(cluster_values)[metric] for _ in range(cluster_count)])
        for _ in range(replicates)
    )
    alpha = (1.0 - confidence_level) / 2.0
    lower_index = math.floor(alpha * len(estimates))
    upper_index = math.ceil((1.0 - alpha) * len(estimates)) - 1
    return [estimates[lower_index], estimates[upper_index]]


def _validate_metadata(
    *,
    root: Path,
    metadata: dict,
    prediction_path: Path,
    contract: dict,
    dataset: MultistationMaskedDataset,
    role: str,
    window_family: str,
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
        "prediction_artifact_contract_id": contract["prediction_contract_id"],
        "prediction_contract_sha256": sha256(root / CONTRACT_REL),
        "split_id": dataset.split_manifest["split_id"],
        "mask_plan_id": dataset.mask_manifest["mask_plan_id"],
        "role": role,
        "window_family": window_family,
        "channel_order": list(CHANNEL_CODES),
        "quantile_levels": contract["prediction_file"]["quantile_levels"],
        "source_csv_sha256_by_station": station_hashes,
        "mask_jsonl_sha256_by_station": {
            station_id: output["sha256"] for station_id, output in mask_outputs.items()
        },
        "split_manifest_sha256": sha256(root / SPLIT_MANIFEST_REL),
        "mask_manifest_sha256": sha256(root / MASK_MANIFEST_REL),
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


def _cell_metrics(y: float, quantiles: list[float], levels: list[float]) -> dict[str, float]:
    q05, q25, q50, q75, q95 = quantiles
    return {
        "error": q50 - y,
        "absolute_error": abs(q50 - y),
        "squared_error": (q50 - y) ** 2,
        "weighted_interval_score": _weighted_interval_score(y, q05, q25, q50, q75, q95),
        "coverage_50": float(q25 <= y <= q75),
        "width_50": q75 - q25,
        "coverage_90": float(q05 <= y <= q95),
        "width_90": q95 - q05,
        **{
            f"pinball_loss_q{int(level * 100):02d}": _pinball_loss(y, value, level)
            for value, level in zip(quantiles, levels)
        },
    }


def _example_metrics(cells: list[dict]) -> dict[str, float | int]:
    absolute_errors = sorted(float(item["absolute_error"]) for item in cells)
    if not absolute_errors:
        raise ValueError("An evaluation example has no quantile predictions")
    errors = [float(item["error"]) for item in cells]
    metrics: dict[str, float | int] = {
        "mae": _fmean(absolute_errors),
        "rmse": math.sqrt(_fmean([float(item["squared_error"]) for item in cells])),
        "mean_error_prediction_minus_target": _fmean(errors),
        "median_absolute_error": statistics.median(absolute_errors),
        "p95_absolute_error": absolute_errors[math.ceil(0.95 * len(absolute_errors)) - 1],
        "weighted_interval_score": _fmean([float(item["weighted_interval_score"]) for item in cells]),
        "coverage_50": _fmean([float(item["coverage_50"]) for item in cells]),
        "width_50": _fmean([float(item["width_50"]) for item in cells]),
        "coverage_90": _fmean([float(item["coverage_90"]) for item in cells]),
        "width_90": _fmean([float(item["width_90"]) for item in cells]),
        "scored_target_cells": len(cells),
    }
    for level in (5, 25, 50, 75, 95):
        key = f"pinball_loss_q{level:02d}"
        metrics[key] = _fmean([float(item[key]) for item in cells])
    return metrics


def _cluster_metrics(examples: list[dict], cluster_id: str) -> dict:
    metric_names = (
        "mae",
        "rmse",
        "mean_error_prediction_minus_target",
        "median_absolute_error",
        "p95_absolute_error",
        "weighted_interval_score",
        "coverage_50",
        "width_50",
        "coverage_90",
        "width_90",
        "pinball_loss_q05",
        "pinball_loss_q25",
        "pinball_loss_q50",
        "pinball_loss_q75",
        "pinball_loss_q95",
    )
    cluster = {metric: _fmean([float(item[metric]) for item in examples]) for metric in metric_names}
    cluster.update(
        {
            "cluster_id": cluster_id,
            "example_count": len(examples),
            "scored_target_cells": sum(int(item["scored_target_cells"]) for item in examples),
        }
    )
    return cluster


def score_quantile_predictions(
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

    root = root.resolve()
    contract_path = resolve_project_path(root, CONTRACT_REL)
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    allowed_contract_statuses = {"candidate_v1", "frozen_v1"}
    if contract.get("status") not in allowed_contract_statuses or contract.get("prediction_contract_id") != CONTRACT_ID:
        raise ValueError("Quantile prediction contract is not an accepted V1 contract")
    if role == "final_test" and contract.get("status") != "frozen_v1":
        raise PermissionError("Final-test quantile scoring requires a frozen prediction contract")
    if contract["prediction_file"].get("quantile_levels") != [0.05, 0.25, 0.5, 0.75, 0.95]:
        raise ValueError("Unexpected quantile levels in prediction contract")
    columns = list(contract["prediction_file"]["columns"])
    if columns[:4] != KEY_COLUMNS:
        raise ValueError("Quantile prediction contract has an invalid key column order")
    quantile_columns = columns[4:]
    if quantile_columns != ["q05", "q25", "q50", "q75", "q95"]:
        raise ValueError("Quantile prediction contract has invalid quantile columns")

    prediction_path = resolve_project_path(root, predictions_rel)
    metadata_path = resolve_project_path(root, metadata_rel)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("Prediction metadata must be a JSON object")
    dataset = MultistationMaskedDataset(
        root,
        role,
        split_manifest_rel=SPLIT_MANIFEST_REL,
        split_validation_rel=SPLIT_VALIDATION_REL,
        mask_manifest_rel=MASK_MANIFEST_REL,
        allow_final_test=allow_final_test,
        final_test_access_reason=final_test_access_reason,
        final_freeze_manifest_rel=final_freeze_manifest_rel,
    )
    _validate_metadata(
        root=root,
        metadata=metadata,
        prediction_path=prediction_path,
        contract=contract,
        dataset=dataset,
        role=role,
        window_family=window_family,
    )

    examples_by_group: dict[tuple[str, int, str], dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    intervals_by_group: dict[tuple[str, int, str], set[tuple[str, str]]] = defaultdict(set)
    examples_count_by_group: dict[tuple[str, int, str], int] = defaultdict(int)
    selected_examples = [
        (index, station_id, record)
        for index, (station_id, record) in enumerate(dataset.examples)
        if record["window_family"] == window_family
    ]
    selected_examples.sort(key=lambda item: (item[1], item[2]["example_id"]))
    if not selected_examples:
        raise ValueError(f"No manifest examples for role={role}, window_family={window_family}")

    scored_cells = 0
    with prediction_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != columns:
            raise ValueError(f"Quantile prediction CSV columns must be exactly {columns}")
        actual = iter(reader)
        for index, station_id, record in selected_examples:
            cell_metrics: dict[str, list[dict]] = defaultdict(list)
            for expected in dataset.iter_loss_cells(index):
                try:
                    row = next(actual)
                except StopIteration as exc:
                    raise ValueError(f"Missing quantile prediction for {expected}") from exc
                actual_key = tuple(row[key] for key in KEY_COLUMNS)
                expected_key = tuple(expected[key] for key in KEY_COLUMNS)
                if actual_key != expected_key:
                    raise ValueError(f"Quantile prediction row mismatch: expected {expected_key}, got {actual_key}")

                try:
                    quantiles = [float(row[column]) for column in quantile_columns]
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid quantile prediction for {expected_key}") from exc
                if any(not math.isfinite(value) for value in quantiles):
                    raise ValueError(f"Nonfinite quantile prediction for {expected_key}")
                if any(left > right for left, right in zip(quantiles, quantiles[1:])):
                    raise ValueError(f"Quantiles are not monotone for {expected_key}")
                metrics = _cell_metrics(expected["target"], quantiles, contract["prediction_file"]["quantile_levels"])
                cell_metrics[expected["parameter_code"]].append(metrics)
                scored_cells += 1

            for code, cells in cell_metrics.items():
                group_key = (record["pattern_id"], int(record["mask_duration_minutes"]), code)
                cluster_id = record.get("overlap_cluster_id")
                if not cluster_id:
                    raise ValueError(f"Evaluation example lacks overlap_cluster_id: {record['example_id']}")
                examples_by_group[group_key][cluster_id].append(
                    {"example_id": record["example_id"], "scored_target_cells": len(cells), **_example_metrics(cells)}
                )
                intervals_by_group[group_key].add((record["mask_start_utc"], record["mask_end_exclusive_utc"]))
                examples_count_by_group[group_key] += 1

        try:
            extra = next(actual)
        except StopIteration:
            extra = None
        if extra is not None:
            raise ValueError(f"Unexpected extra quantile prediction row: {extra}")

    bootstrap = contract["aggregation"]["bootstrap"]
    min_clusters = int(bootstrap["minimum_clusters"])
    rng = random.Random(int(bootstrap["seed"]))
    groups = []
    ci_metrics = (
        ("mae", "cluster_macro_mae"),
        ("rmse", "cluster_macro_rmse"),
        ("weighted_interval_score", "cluster_macro_weighted_interval_score"),
        ("coverage_50", "cluster_macro_coverage_50"),
        ("coverage_90", "cluster_macro_coverage_90"),
    )
    point_and_prob_metrics = (
        "mae",
        "rmse",
        "mean_error_prediction_minus_target",
        "median_absolute_error",
        "p95_absolute_error",
        "weighted_interval_score",
        "coverage_50",
        "width_50",
        "coverage_90",
        "width_90",
        "pinball_loss_q05",
        "pinball_loss_q25",
        "pinball_loss_q50",
        "pinball_loss_q75",
        "pinball_loss_q95",
    )
    for group_key in sorted(examples_by_group):
        pattern_id, duration, code = group_key
        clusters = [
            _cluster_metrics(items, cluster_id)
            for cluster_id, items in sorted(examples_by_group[group_key].items())
        ]
        group = {
            "window_family": window_family,
            "pattern_id": pattern_id,
            "mask_duration_minutes": duration,
            "parameter_code": code,
            "example_count": examples_count_by_group[group_key],
            "unique_blackout_intervals": len(intervals_by_group[group_key]),
            "overlap_clusters": len(clusters),
            "scored_target_cells": sum(item["scored_target_cells"] for item in clusters),
            "cluster_metrics": clusters,
        }
        for metric in point_and_prob_metrics:
            group[f"cluster_macro_{metric}"] = _fmean([float(item[metric]) for item in clusters])
        if len(clusters) >= min_clusters:
            for metric, output_key in ci_metrics:
                group[f"{output_key}_bootstrap_95pct_ci"] = _bootstrap_interval(
                    clusters,
                    metric,
                    replicates=int(bootstrap["replicates"]),
                    confidence_level=float(bootstrap["confidence_level"]),
                    rng=rng,
                )
        else:
            group["confidence_interval_status"] = "omitted_below_minimum_cluster_count"
        groups.append(group)

    report = {
        "status": "passed",
        "prediction_artifact_contract_id": contract["prediction_contract_id"],
        "prediction_contract_sha256": sha256(contract_path),
        "role": role,
        "window_family": window_family,
        "split_id": dataset.split_manifest["split_id"],
        "mask_plan_id": dataset.mask_manifest["mask_plan_id"],
        "model_run_id": metadata["model_run_id"],
        "scaler_id": metadata["scaler_id"],
        "quantile_levels": contract["prediction_file"]["quantile_levels"],
        "station_ids": sorted(dataset.stations),
        "example_count": len(selected_examples),
        "scored_target_cells": scored_cells,
        "bootstrap": {
            "method": bootstrap["method"],
            "replicates": int(bootstrap["replicates"]),
            "seed": int(bootstrap["seed"]),
            "confidence_level": float(bootstrap["confidence_level"]),
            "minimum_clusters": min_clusters,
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
    report = score_quantile_predictions(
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
