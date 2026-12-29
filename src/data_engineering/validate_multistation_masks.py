#!/usr/bin/env python3
"""Validate mask hashes, source-role isolation, blackout labels, and evaluation independence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path

from pilot import parse_timestamp


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prefix_sum(flags: list[bool]) -> list[int]:
    prefix = [0] * (len(flags) + 1)
    for index, flag in enumerate(flags):
        prefix[index + 1] = prefix[index] + int(flag)
    return prefix


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/processed/masks_multistation_v1/manifest.json")
    parser.add_argument("--output", default="data/processed/masks_multistation_v1/validation.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]

    manifest_path = root / args.manifest
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mask_config_path = root / manifest["mask_config"]
    mask_config = json.loads(mask_config_path.read_text(encoding="utf-8"))
    split_manifest_path = root / manifest["split_manifest"]
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    split_validation = json.loads((root / manifest["split_validation"]).read_text(encoding="utf-8"))
    errors = []

    if manifest.get("status") != "generated_multistation_masks_v1":
        errors.append("Unexpected mask manifest status")
    if mask_config.get("status") != "frozen_v1":
        errors.append("Mask config is not frozen")
    if sha256(mask_config_path) != manifest.get("mask_config_sha256"):
        errors.append("Mask config SHA-256 does not match generated manifest")
    if split_manifest.get("status") != "built_station_split_v1" or split_validation.get("status") != "passed":
        errors.append("Source station split is not frozen and validated")
    if split_validation.get("split_config_status") != "frozen_v1":
        errors.append("Source station split config is not frozen")

    role_map = {
        item["station_id"]: item
        for item in split_manifest.get("stations", [])
    }
    configured_tasks = {
        (family["id"], int(block_minutes), pattern["id"])
        for family in mask_config["window_families"]
        for block_minutes in family["block_minutes"]
        for pattern in mask_config["mask_patterns"]
    }
    pattern_by_id = {pattern["id"]: pattern for pattern in mask_config["mask_patterns"]}
    family_by_id = {family["id"]: family for family in mask_config["window_families"]}
    examples_by_split = Counter()
    examples_by_station_task = Counter()
    clusters_by_station_task = defaultdict(set)
    window_intervals_by_station_task = defaultdict(list)
    seen_example_ids = set()
    checked_station_reports = []
    step_minutes = int(mask_config["reference_interval_minutes"])

    for station_output in manifest.get("station_outputs", []):
        station_id = station_output["station_id"]
        assignment = role_map.get(station_id)
        if assignment is None:
            errors.append(f"Mask output references unassigned station {station_id}")
            continue
        role = assignment["role"]
        expected_split = {"train": "train", "validation": "validation", "final_test": "test"}[role]
        if station_output.get("station_role") != role:
            errors.append(f"Station role mismatch in mask output for {station_id}")
        mask_path = root / station_output["path"]
        if not mask_path.exists() or sha256(mask_path) != station_output.get("sha256"):
            errors.append(f"Mask JSONL missing or hash mismatch for {station_id}")
            continue

        dataset_manifest_path = root / assignment["dataset_manifest"]
        dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
        config_path = root / dataset_manifest["config"]
        dataset_config = json.loads(config_path.read_text(encoding="utf-8"))
        csv_path = root / dataset_manifest["output_csv"]
        if sha256(csv_path) != dataset_manifest.get("output_sha256"):
            errors.append(f"Source CSV hash mismatch while validating masks for {station_id}")
        if station_output.get("source_csv_sha256") != dataset_manifest.get("output_sha256"):
            errors.append(f"Mask source hash does not match station dataset for {station_id}")

        codes = list(dataset_config["channels"])
        target_flags = {code: [] for code in codes}
        with csv_path.open(newline="", encoding="utf-8") as csv_handle:
            for row in csv.DictReader(csv_handle):
                if row["split"] != expected_split:
                    errors.append(f"Source CSV has unexpected role label for {station_id}")
                    break
                for code in codes:
                    target_flags[code].append(row[f"{code}_target_mask"] == "1")
        row_count = len(target_flags[codes[0]])
        target_prefix = {code: prefix_sum(flags) for code, flags in target_flags.items()}
        grid_start = parse_timestamp(dataset_config["grid_start_utc"])
        station_count = 0
        tasks_seen = set()

        with mask_path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                station_count += 1
                example_id = record.get("example_id")
                if example_id in seen_example_ids:
                    errors.append(f"Duplicate example_id: {example_id}")
                seen_example_ids.add(example_id)
                if record.get("station_id") != station_id or record.get("station_role") != role:
                    errors.append(f"Station/role mismatch in {station_id} mask record line {line_number}")
                if record.get("split") != expected_split:
                    errors.append(f"Wrong split label in {station_id} mask record line {line_number}")
                if record.get("dataset_id") != dataset_manifest.get("dataset_id"):
                    errors.append(f"Dataset ID mismatch in {station_id} mask record line {line_number}")
                if record.get("source_csv_sha256") != dataset_manifest.get("output_sha256"):
                    errors.append(f"Source hash mismatch in {station_id} mask record line {line_number}")

                task_key = (record.get("window_family"), int(record.get("mask_duration_minutes", -1)), record.get("pattern_id"))
                tasks_seen.add(task_key)
                if task_key not in configured_tasks:
                    errors.append(f"Unconfigured mask task {task_key} in {station_id}")
                    continue
                parameter_codes = record.get("parameter_codes", [])
                if not parameter_codes or any(code not in target_prefix for code in parameter_codes):
                    errors.append(f"Invalid target channel list in {station_id} mask record line {line_number}")
                    continue
                if parameter_codes != pattern_by_id[record["pattern_id"]]["parameter_codes"]:
                    errors.append(f"Mask channel pattern mismatch in {station_id} mask record line {line_number}")
                family_config = family_by_id[record["window_family"]]
                if int(record["window_minutes"]) != int(family_config["window_minutes"]):
                    errors.append(f"Window family duration mismatch in {station_id} mask record line {line_number}")

                window_start = parse_timestamp(record["window_start_utc"])
                window_end = parse_timestamp(record["window_end_exclusive_utc"])
                mask_start = parse_timestamp(record["mask_start_utc"])
                mask_end = parse_timestamp(record["mask_end_exclusive_utc"])
                window_start_delta = (window_start - grid_start).total_seconds()
                if window_start_delta < 0 or window_start_delta % (step_minutes * 60):
                    errors.append(f"Unaligned window start in {station_id} mask record line {line_number}")
                    continue
                start_index = int(window_start_delta // (step_minutes * 60))
                window_steps = int(record["window_steps"])
                block_steps = int(record["masked_steps_per_channel"])
                if window_end - window_start != timedelta(minutes=int(record["window_minutes"])):
                    errors.append(f"Window duration mismatch in {station_id} mask record line {line_number}")
                if mask_end - mask_start != timedelta(minutes=int(record["mask_duration_minutes"])):
                    errors.append(f"Mask duration mismatch in {station_id} mask record line {line_number}")
                mask_start_delta = (mask_start - grid_start).total_seconds()
                if mask_start_delta < 0 or mask_start_delta % (step_minutes * 60):
                    errors.append(f"Unaligned mask start in {station_id} mask record line {line_number}")
                    continue
                mask_start_index = int(mask_start_delta // (step_minutes * 60))
                if (
                    start_index + window_steps > row_count
                    or mask_start_index < start_index
                    or mask_start_index + block_steps > start_index + window_steps
                    or int(record["window_steps"]) * step_minutes != int(record["window_minutes"])
                    or block_steps * step_minutes != int(record["mask_duration_minutes"])
                ):
                    errors.append(f"Window or mask outside source grid in {station_id} mask record line {line_number}")
                    continue
                context_steps = int(family_config["min_context_minutes_each_side"]) // step_minutes
                mask_offset = mask_start_index - start_index
                if mask_offset < context_steps or window_steps - mask_offset - block_steps < context_steps:
                    errors.append(f"Insufficient context around blackout in {station_id} mask record line {line_number}")
                if role != "train" and mask_offset != (window_steps - block_steps) // 2:
                    errors.append(f"Held-out blackout is not centered in {station_id} mask record line {line_number}")

                for code in parameter_codes:
                    prefix = target_prefix[code]
                    if prefix[mask_start_index + block_steps] - prefix[mask_start_index] != block_steps:
                        errors.append(f"Ineligible blackout label for {code} in {station_id} mask record line {line_number}")
                        break

                examples_by_split[expected_split] += 1
                examples_by_station_task[(station_id, task_key)] += 1
                if role != "train":
                    cluster = record.get("overlap_cluster_id")
                    if not cluster:
                        errors.append(f"Held-out mask lacks an independent cluster ID: {example_id}")
                    elif cluster in clusters_by_station_task[(station_id, task_key)]:
                        errors.append(f"Duplicate held-out cluster ID: {cluster}")
                    else:
                        clusters_by_station_task[(station_id, task_key)].add(cluster)
                elif record.get("overlap_cluster_id") is not None:
                    errors.append(f"Training mask should not claim an evaluation cluster: {example_id}")

                window_intervals_by_station_task[(station_id, task_key)].append((start_index, start_index + window_steps))

        # Every configured task must have at least one eligible example for each assigned station.
        missing_tasks = configured_tasks - tasks_seen
        for missing in sorted(missing_tasks):
            errors.append(f"No generated eligible mask for station {station_id} task {missing}")

        for task_key in configured_tasks:
            count = examples_by_station_task[(station_id, task_key)]
            if role == "train" and count > int(mask_config["train_sampling"]["max_examples_per_station_pattern_duration"]):
                errors.append(f"Training example cap exceeded for {station_id} task {task_key}")
            intervals = sorted(window_intervals_by_station_task[(station_id, task_key)])
            for previous, current in zip(intervals, intervals[1:]):
                if current[0] < previous[1]:
                    errors.append(f"Overlapping windows for {station_id} task {task_key}")
                    break
        checked_station_reports.append({
            "station_id": station_id,
            "role": role,
            "examples": station_count,
            "task_count": len(tasks_seen),
            "expected_task_count": len(configured_tasks),
        })

    expected_total = manifest.get("total_mask_examples")
    actual_total = sum(examples_by_split.values())
    if actual_total != expected_total:
        errors.append(f"Total mask count mismatch: manifest={expected_total}, checked={actual_total}")
    if dict(examples_by_split) != manifest.get("example_count_by_split"):
        errors.append("Per-split example counts differ from mask manifest")
    if manifest.get("source_values_modified") is not False or manifest.get("model_training_performed") is not False:
        errors.append("Mask manifest incorrectly reports source changes or model training")

    cluster_counts = {}
    min_clusters = int(mask_config["evaluation"]["minimum_independent_temporal_clusters_for_confidence_interval"])
    for key, clusters in clusters_by_station_task.items():
        station_id, task_key = key
        cluster_counts[f"{station_id}|{'|'.join(map(str, task_key))}"] = {
            "cluster_count": len(clusters),
            "confidence_interval_supported": len(clusters) >= min_clusters,
        }

    result = {
        "mask_plan_id": mask_config["mask_plan_id"],
        "status": "passed" if not errors else "failed",
        "mask_manifest": str(manifest_path.relative_to(root)),
        "station_count": len(checked_station_reports),
        "task_count_per_station": len(configured_tasks),
        "example_count_by_split": dict(examples_by_split),
        "total_examples_checked": actual_total,
        "minimum_independent_clusters_for_confidence_interval": min_clusters,
        "heldout_cluster_support": cluster_counts,
        "station_reports": checked_station_reports,
        "errors": errors,
        "source_values_modified": False,
        "imputation_performed": False,
        "model_training_performed": False,
    }
    output_path = root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "station_count": result["station_count"],
        "task_count_per_station": result["task_count_per_station"],
        "example_count_by_split": result["example_count_by_split"],
        "total_examples_checked": result["total_examples_checked"],
        "error_count": len(errors),
        "output": str(output_path.relative_to(root)),
    }, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
