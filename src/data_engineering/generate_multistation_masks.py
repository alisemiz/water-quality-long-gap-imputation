#!/usr/bin/env python3
"""Generate station-balanced short/medium/long blackout manifests for a frozen split."""

from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import random
from datetime import datetime, timedelta, timezone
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


def format_duration(minutes: int) -> str:
    if minutes % (24 * 60) == 0:
        return f"{minutes // (24 * 60)}d"
    if minutes % 60 == 0:
        return f"{minutes // 60}h"
    return f"{minutes}m"


def stable_seed(base_seed: int, *parts: str) -> int:
    payload = "|".join([str(base_seed), *parts]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def choose_train_windows(candidates: list[dict], max_examples: int, rng: random.Random, window_steps: int) -> list[dict]:
    shuffled = candidates[:]
    rng.shuffle(shuffled)
    selected = []
    intervals = []
    for candidate in shuffled:
        start = candidate["window_start_index"]
        end = start + window_steps
        if all(end <= old_start or start >= old_end for old_start, old_end in intervals):
            selected.append(candidate)
            intervals.append((start, end))
            if len(selected) >= max_examples:
                break
    return sorted(selected, key=lambda item: item["window_start_index"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-manifest", default="data/processed/multistation_v1/manifest.json")
    parser.add_argument("--split-validation", default="data/processed/multistation_v1/split_validation.json")
    parser.add_argument("--mask-config", default="configs/data_engineering/mask_scenarios_multistation_v1.json")
    parser.add_argument("--output-dir", default="data/processed/masks_multistation_v1")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    split_manifest_path = root / args.split_manifest
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    validation_path = root / args.split_validation
    split_validation = json.loads(validation_path.read_text(encoding="utf-8"))
    mask_config_path = root / args.mask_config
    mask_config = json.loads(mask_config_path.read_text(encoding="utf-8"))
    if mask_config.get("status") != "frozen_v1":
        parser.error("Mask config must be frozen_v1 before generating masks")
    if (
        split_manifest.get("status") != "built_station_split_v1"
        or split_validation.get("status") != "passed"
        or split_validation.get("split_config_status") != "frozen_v1"
    ):
        parser.error("A frozen, validated station split is required")
    if split_manifest.get("split_id") != mask_config.get("dataset_split_id"):
        parser.error("Mask config and split manifest IDs differ")

    step_minutes = int(mask_config["reference_interval_minutes"])
    output_dir = root / args.output_dir
    reports = []
    counts_by_role = {}

    for station in split_manifest["stations"]:
        role = station["role"]
        split_label = {"train": "train", "validation": "validation", "final_test": "test"}[role]
        dataset_manifest_path = root / station["dataset_manifest"]
        dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
        dataset_config_path = root / dataset_manifest["config"]
        dataset_config = json.loads(dataset_config_path.read_text(encoding="utf-8"))
        if dataset_config.get("status") != "frozen_v1" or dataset_config.get("station_role") != role:
            parser.error(f"Frozen dataset config/role mismatch for {station['station_id']}")
        csv_path = root / dataset_manifest["output_csv"]
        if sha256(csv_path) != dataset_manifest.get("output_sha256"):
            parser.error(f"Source data hash mismatch for {station['station_id']}")
        codes = list(dataset_config["channels"])
        flags_by_code = {code: [] for code in codes}
        with csv_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if row["split"] != split_label:
                    parser.error(f"Unexpected row split label for {station['station_id']}: {row['split']}")
                for code in codes:
                    flags_by_code[code].append(row[f"{code}_target_mask"] == "1")
        row_count = len(flags_by_code[codes[0]])
        if row_count != dataset_manifest["row_count"] or any(len(v) != row_count for v in flags_by_code.values()):
            parser.error(f"Source row/mask count mismatch for {station['station_id']}")

        grid_start = parse_timestamp(dataset_config["grid_start_utc"])
        station_mask_records = []
        task_support = []

        for pattern in mask_config["mask_patterns"]:
            selected_codes = pattern["parameter_codes"]
            if any(code not in flags_by_code for code in selected_codes):
                parser.error(f"Unknown parameter in mask pattern {pattern['id']}")
            combined_flags = [all(flags_by_code[code][index] for code in selected_codes) for index in range(row_count)]
            target_prefix = prefix_sum(combined_flags)

            for family in mask_config["window_families"]:
                window_minutes = int(family["window_minutes"])
                window_steps = window_minutes // step_minutes
                context_steps = int(family["min_context_minutes_each_side"]) // step_minutes
                if window_minutes % step_minutes:
                    parser.error(f"Window for {family['id']} does not align to the grid")
                for block_minutes in family["block_minutes"]:
                    block_minutes = int(block_minutes)
                    block_steps = block_minutes // step_minutes
                    if block_minutes % step_minutes or block_steps + 2 * context_steps > window_steps:
                        parser.error(f"Invalid blackout duration/context in {family['id']}")

                    # Prefix of valid blackout-start positions for this pattern and duration.
                    valid_count_prefix = [0] * (row_count - block_steps + 2)
                    for start in range(row_count - block_steps + 1):
                        valid_count_prefix[start + 1] = valid_count_prefix[start] + int(
                            target_prefix[start + block_steps] - target_prefix[start] == block_steps
                        )

                    candidates = []
                    max_window_start = row_count - window_steps
                    if role == "train":
                        stride_steps = int(family["training_candidate_stride_minutes"]) // step_minutes
                        for window_start in range(0, max_window_start + 1, stride_steps):
                            first = window_start + context_steps
                            after_last = window_start + window_steps - block_steps - context_steps + 1
                            eligible_count = valid_count_prefix[after_last] - valid_count_prefix[first]
                            if eligible_count <= 0:
                                continue
                            seed = stable_seed(mask_config["train_sampling"]["seed"], station["station_id"], family["id"], pattern["id"], str(block_minutes))
                            rng = random.Random(seed ^ window_start)
                            rank = rng.randrange(eligible_count)
                            wanted_prefix_value = valid_count_prefix[first] + rank + 1
                            prefix_index = bisect.bisect_left(valid_count_prefix, wanted_prefix_value, lo=first + 1, hi=after_last + 1)
                            block_start = prefix_index - 1
                            candidates.append({"window_start_index": window_start, "block_start_index": block_start})
                        task_seed = stable_seed(mask_config["train_sampling"]["seed"], station["station_id"], family["id"], pattern["id"], str(block_minutes))
                        selected = choose_train_windows(
                            candidates,
                            int(mask_config["train_sampling"]["max_examples_per_station_pattern_duration"]),
                            random.Random(task_seed),
                            window_steps,
                        )
                    else:
                        center_offset = (window_steps - block_steps) // 2
                        for window_start in range(0, max_window_start + 1, window_steps):
                            block_start = window_start + center_offset
                            if target_prefix[block_start + block_steps] - target_prefix[block_start] == block_steps:
                                candidates.append({"window_start_index": window_start, "block_start_index": block_start})
                        selected = candidates
                        task_seed = stable_seed(mask_config["train_sampling"]["seed"], role, station["station_id"], family["id"], pattern["id"], str(block_minutes))

                    task_support.append({
                        "family_id": family["id"],
                        "pattern_id": pattern["id"],
                        "block_minutes": block_minutes,
                        "candidate_window_count": len(candidates),
                        "selected_example_count": len(selected),
                        "evaluation_cluster_count": len(selected) if role != "train" else None,
                        "confidence_interval_supported": (len(selected) >= int(mask_config["evaluation"]["minimum_independent_temporal_clusters_for_confidence_interval"])) if role != "train" else None,
                    })

                    for number, item in enumerate(selected):
                        window_start_time = grid_start + timedelta(minutes=item["window_start_index"] * step_minutes)
                        window_end_time = window_start_time + timedelta(minutes=window_minutes)
                        blackout_start_time = grid_start + timedelta(minutes=item["block_start_index"] * step_minutes)
                        blackout_end_time = blackout_start_time + timedelta(minutes=block_minutes)
                        cluster_id = None if role == "train" else f"{split_label}_{station['station_id']}_{family['id']}_{pattern['id']}_{format_duration(block_minutes)}_cluster_{number:05d}"
                        station_mask_records.append({
                            "example_id": f"{split_label}_{station['station_id']}_{family['id']}_{pattern['id']}_{format_duration(block_minutes)}_{number:05d}",
                            "mask_plan_id": mask_config["mask_plan_id"],
                            "dataset_id": dataset_manifest["dataset_id"],
                            "station_id": station["station_id"],
                            "station_role": role,
                            "station_class": station["station_class"],
                            "split": split_label,
                            "source_csv": dataset_manifest["output_csv"],
                            "source_csv_sha256": dataset_manifest["output_sha256"],
                            "window_family": family["id"],
                            "window_minutes": window_minutes,
                            "window_steps": window_steps,
                            "window_start_utc": window_start_time.isoformat(timespec="seconds").replace("+00:00", "Z"),
                            "window_end_exclusive_utc": window_end_time.isoformat(timespec="seconds").replace("+00:00", "Z"),
                            "mask_start_utc": blackout_start_time.isoformat(timespec="seconds").replace("+00:00", "Z"),
                            "mask_end_exclusive_utc": blackout_end_time.isoformat(timespec="seconds").replace("+00:00", "Z"),
                            "mask_duration_minutes": block_minutes,
                            "masked_steps_per_channel": block_steps,
                            "masked_fraction_of_window": round(block_steps / window_steps, 8),
                            "pattern_id": pattern["id"],
                            "parameter_codes": selected_codes,
                            "seed": task_seed,
                            "overlap_cluster_id": cluster_id,
                        })

        split_label = {"train": "train", "validation": "validation", "final_test": "test"}[role]
        station_out = output_dir / split_label / f"{station['station_id']}.jsonl"
        station_out.parent.mkdir(parents=True, exist_ok=True)
        station_mask_records.sort(key=lambda item: (
            item["window_family"], item["window_start_utc"], item["pattern_id"], item["mask_duration_minutes"]
        ))
        with station_out.open("w", encoding="utf-8", newline="\n") as handle:
            for record in station_mask_records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        reports.append({
            "station_id": station["station_id"],
            "station_role": role,
            "station_class": station["station_class"],
            "path": str(station_out.relative_to(root)),
            "sha256": sha256(station_out),
            "example_count": len(station_mask_records),
            "source_csv_sha256": dataset_manifest["output_sha256"],
            "task_support": task_support,
        })
        counts_by_role[split_label] = counts_by_role.get(split_label, 0) + len(station_mask_records)

    manifest = {
        "mask_plan_id": mask_config["mask_plan_id"],
        "split_id": split_manifest["split_id"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "generated_multistation_masks_v1",
        "mask_config": str(mask_config_path.relative_to(root)),
        "mask_config_sha256": sha256(mask_config_path),
        "split_manifest": str(split_manifest_path.relative_to(root)),
        "split_validation": str(validation_path.relative_to(root)),
        "eligibility_policy": mask_config["eligibility"]["policy"],
        "task_families": mask_config["window_families"],
        "excluded_stress_family": mask_config.get("excluded_stress_family"),
        "station_outputs": reports,
        "example_count_by_split": counts_by_role,
        "total_mask_examples": sum(counts_by_role.values()),
        "source_values_modified": False,
        "imputation_performed": False,
        "model_training_performed": False,
        "notes": [
            "Only observed, Approved, unqualified targets inside the blackout are eligible labels.",
            "Natural missingness and quality-excluded context remain missing; masks do not create labels inside them.",
            "Training sampling is capped and balanced separately per station, pattern, and duration.",
            "Validation/final-test windows are fixed-center and non-overlapping within each task.",
            "Final-test masks were generated only after duration freeze; no target values or model scores were opened.",
        ],
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": manifest["status"],
        "example_count_by_split": counts_by_role,
        "total_mask_examples": manifest["total_mask_examples"],
        "manifest": str(manifest_path.relative_to(root)),
        "source_values_modified": False,
        "model_training_performed": False,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
