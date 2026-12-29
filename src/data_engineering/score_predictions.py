#!/usr/bin/env python3
"""Validate prediction artifacts and score masked targets in physical units."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

from masked_dataset import MaskedExampleDataset, parse_utc, sha256


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, help="Prediction CSV path, relative to project root")
    parser.add_argument("--metadata", required=True, help="Prediction metadata JSON path, relative to project root")
    parser.add_argument("--output", required=True, help="Score report JSON path, relative to project root")
    parser.add_argument("--mask-manifest", default="data/processed/masks_v2/manifest.json")
    parser.add_argument("--window-days", type=int, choices=(7, 30), required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    prediction_path, metadata_path = root / args.predictions, root / args.metadata
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    mask_manifest = json.loads((root / args.mask_manifest).read_text(encoding="utf-8"))
    benchmark_config = json.loads((root / "configs/data_engineering/benchmark_reporting_v1.json").read_text(encoding="utf-8"))
    dataset_manifest = json.loads((root / "data/processed/smith_creek_15min_v1.manifest.json").read_text(encoding="utf-8"))
    dataset_hash = dataset_manifest["output_sha256"]
    required = {
        "prediction_artifact_contract_id": "smith_creek_prediction_artifact_v1",
        "dataset_id": dataset_manifest["dataset_id"],
        "dataset_sha256": dataset_hash,
        "mask_plan_id": mask_manifest["mask_plan_id"],
        "split": args.split,
        "window_family_days": args.window_days,
    }
    for key, value in required.items():
        if metadata.get(key) != value:
            raise ValueError(f"Metadata {key} mismatch: expected {value!r}, got {metadata.get(key)!r}")
    for key in ("channel_order", "scaling_candidate_id", "model_run_id", "created_at_utc"):
        if key not in metadata:
            raise ValueError(f"Metadata is missing required field: {key}")
    if metadata.get("prediction_file_sha256") != sha256(prediction_path):
        raise ValueError("Prediction CSV SHA-256 mismatch")

    dataset = MaskedExampleDataset(root, args.split, masks_manifest_rel=args.mask_manifest)
    if metadata["channel_order"] != dataset.codes:
        raise ValueError("Metadata channel_order does not match dataset channel order")
    expected: dict[tuple[str, str, str], tuple[float, dict]] = {}
    step = timedelta(minutes=dataset.step_minutes)
    for index, record in enumerate(dataset.examples):
        if record["window_days"] != args.window_days:
            continue
        sample = dataset[index]
        start = parse_utc(record["window_start_utc"])
        for ti, ci in zip(*sample["loss_mask"].nonzero()):
            key = (record["example_id"], (start + ti * step).isoformat().replace("+00:00", "Z"), dataset.codes[ci])
            expected[key] = (float(sample["target_values"][ti, ci]), record)

    seen: set[tuple[str, str, str]] = set()
    absolute_errors: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    signed_errors: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    with prediction_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = ["example_id", "timestamp_utc", "parameter_code", "prediction"]
        if reader.fieldnames != fields:
            raise ValueError(f"CSV columns must be exactly {fields}")
        for row in reader:
            key = (row["example_id"], row["timestamp_utc"], row["parameter_code"])
            if key in seen:
                raise ValueError(f"Duplicate prediction key: {key}")
            if key not in expected:
                raise ValueError(f"Unexpected prediction key (not a loss_mask cell): {key}")
            try:
                prediction = float(row["prediction"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid prediction at {key}") from exc
            if not math.isfinite(prediction):
                raise ValueError(f"Nonfinite prediction at {key}")
            target, record = expected[key]
            error = prediction - target
            group = (record["pattern_id"], str(record["masked_steps_per_channel"]), row["parameter_code"], record["overlap_cluster_id"], record["example_id"])
            absolute_errors[group].append(abs(error))
            signed_errors[group].append(error)
            seen.add(key)
    missing = set(expected) - seen
    if missing:
        raise ValueError(f"Missing {len(missing)} required predictions; first missing key: {next(iter(missing))}")

    cluster_examples: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for (pattern, steps, code, cluster, example_id), errors in absolute_errors.items():
        signed = signed_errors[(pattern, steps, code, cluster, example_id)]
        cluster_examples[(pattern, steps, code, cluster)].append({
            "example_id": example_id,
            "mae": statistics.mean(errors),
            "rmse": math.sqrt(statistics.mean(x * x for x in errors)),
            "mean_error_prediction_minus_target": statistics.mean(signed),
            "median_absolute_error": statistics.median(errors),
            "p95_absolute_error": sorted(errors)[math.ceil(0.95 * len(errors)) - 1],
            "scored_target_cells": len(errors),
        })
    clusters: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for (pattern, steps, code, cluster), examples in cluster_examples.items():
        clusters[(pattern, steps, code)].append({
            "cluster_id": cluster,
            "mae": statistics.mean(x["mae"] for x in examples),
            "rmse": statistics.mean(x["rmse"] for x in examples),
            "mean_error_prediction_minus_target": statistics.mean(x["mean_error_prediction_minus_target"] for x in examples),
            "median_absolute_error": statistics.mean(x["median_absolute_error"] for x in examples),
            "p95_absolute_error": statistics.mean(x["p95_absolute_error"] for x in examples),
            "example_count": len(examples),
            "scored_target_cells": sum(x["scored_target_cells"] for x in examples),
        })
    uncertainty = benchmark_config["aggregation"]["uncertainty"]
    report = {"status": "passed", "split": args.split, "window_family_days": args.window_days,
              "example_count": len({key[0] for key in expected}), "scored_target_cells": len(expected), "groups": []}
    for (pattern, steps, code), values in sorted(clusters.items()):
        group = {"pattern_id": pattern, "masked_steps_per_channel": int(steps), "parameter_code": code,
            "overlap_clusters": len(values), "cluster_macro_mae": statistics.mean(x["mae"] for x in values),
            "cluster_macro_rmse": statistics.mean(x["rmse"] for x in values),
            "cluster_macro_mean_error": statistics.mean(x["mean_error_prediction_minus_target"] for x in values),
            "cluster_metrics": values}
        n_clusters = len(values)
        if n_clusters >= int(uncertainty["minimum_clusters_for_interval"]):
            rng = random.Random(int(uncertainty["seed"]))
            for metric, output_key in (("mae", "cluster_macro_mae"), ("rmse", "cluster_macro_rmse"),
                                       ("mean_error_prediction_minus_target", "cluster_macro_mean_error")):
                estimates = sorted(statistics.mean(rng.choice(values)[metric] for _ in range(n_clusters))
                                   for _ in range(int(uncertainty["replicates"])))
                lower_index = math.floor((1 - float(uncertainty["confidence_level"])) / 2 * len(estimates))
                upper_index = math.ceil((1 + float(uncertainty["confidence_level"])) / 2 * len(estimates)) - 1
                group[output_key + "_bootstrap_95pct_ci"] = [estimates[lower_index], estimates[upper_index]]
        else:
            group["confidence_interval_status"] = "omitted_below_minimum_cluster_count"
        report["groups"].append(group)
    output_path = root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "passed", "groups": len(report["groups"]), "scored_target_cells": len(expected), "output": args.output}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
