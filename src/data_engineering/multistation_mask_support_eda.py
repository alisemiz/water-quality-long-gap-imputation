#!/usr/bin/env python3
"""Measure eligible blackout-window support by station, role, pattern, and duration."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def prefix_sum(flags: list[bool]) -> list[int]:
    prefix = [0] * (len(flags) + 1)
    for index, flag in enumerate(flags):
        prefix[index + 1] = prefix[index] + int(flag)
    return prefix


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-manifest", default="data/processed/multistation_candidate_v1/manifest.json")
    parser.add_argument("--mask-config", default="configs/data_engineering/mask_scenarios_multistation_v1.json")
    parser.add_argument("--output", default="data/interim/station_inventory/multistation_mask_support_candidate_v1.json")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    split_manifest_path = root / args.split_manifest
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    mask_config_path = root / args.mask_config
    mask_config = json.loads(mask_config_path.read_text(encoding="utf-8"))
    step_minutes = int(mask_config["reference_interval_minutes"])
    patterns = mask_config["mask_patterns"]
    results = []

    for station in split_manifest["stations"]:
        station_manifest_path = root / station["dataset_manifest"]
        station_manifest = json.loads(station_manifest_path.read_text(encoding="utf-8"))
        config = json.loads((root / station_manifest["config"]).read_text(encoding="utf-8"))
        codes = list(config["channels"])
        csv_path = root / station_manifest["output_csv"]
        flags_by_code = {code: [] for code in codes}
        with csv_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                for code in codes:
                    flags_by_code[code].append(row[f"{code}_target_mask"] == "1")
        row_count = len(flags_by_code[codes[0]])
        if any(len(values) != row_count for values in flags_by_code.values()):
            parser.error(f"Per-channel target-mask lengths differ for {station['station_id']}")

        prefixes_by_pattern = {}
        for pattern in patterns:
            selected_codes = pattern["parameter_codes"]
            if any(code not in flags_by_code for code in selected_codes):
                parser.error(f"Mask pattern {pattern['id']} references unknown channel at {station['station_id']}")
            combined = [all(flags_by_code[code][index] for code in selected_codes) for index in range(row_count)]
            prefixes_by_pattern[pattern["id"]] = prefix_sum(combined)

        for family in mask_config["window_families"]:
            window_minutes = int(family["window_minutes"])
            if window_minutes % step_minutes:
                parser.error(f"Window {family['id']} is not aligned to the reference interval")
            window_steps = window_minutes // step_minutes
            min_context_steps = int(family["min_context_minutes_each_side"]) // step_minutes
            train_stride_steps = int(family["training_candidate_stride_minutes"]) // step_minutes
            if min_context_steps * 2 > window_steps:
                parser.error(f"Window {family['id']} has less context than its minimum")

            for block_minutes in family["block_minutes"]:
                block_minutes = int(block_minutes)
                if block_minutes % step_minutes:
                    parser.error(f"Blackout {block_minutes}m is not aligned to the reference interval")
                block_steps = block_minutes // step_minutes
                if block_steps + 2 * min_context_steps > window_steps:
                    parser.error(f"Blackout {block_minutes}m cannot fit in {family['id']} with required context")

                for pattern in patterns:
                    prefix = prefixes_by_pattern[pattern["id"]]
                    max_valid_start = row_count - block_steps
                    valid_prefix = [0] * (max_valid_start + 2)
                    for start in range(max_valid_start + 1):
                        valid_prefix[start + 1] = valid_prefix[start] + int(
                            prefix[start + block_steps] - prefix[start] == block_steps
                        )

                    fixed_offset = (window_steps - block_steps) // 2
                    train_candidate_count = 0
                    eval_candidate_count = 0
                    eval_window_count = 0
                    if row_count >= window_steps:
                        for window_start in range(0, row_count - window_steps + 1, train_stride_steps):
                            first_block_start = window_start + min_context_steps
                            after_last_block_start = window_start + window_steps - block_steps - min_context_steps + 1
                            if valid_prefix[after_last_block_start] - valid_prefix[first_block_start] > 0:
                                train_candidate_count += 1

                        # Held-out support uses fixed centered masks and non-overlapping windows.
                        for window_start in range(0, row_count - window_steps + 1, window_steps):
                            eval_window_count += 1
                            block_start = window_start + fixed_offset
                            if prefix[block_start + block_steps] - prefix[block_start] == block_steps:
                                eval_candidate_count += 1

                    results.append({
                        "station_id": station["station_id"],
                        "source_csv_sha256": station_manifest.get("output_sha256"),
                        "state": station["state"],
                        "role": station["role"],
                        "station_class": station["station_class"],
                        "family_id": family["id"],
                        "window_minutes": window_minutes,
                        "block_minutes": block_minutes,
                        "pattern_id": pattern["id"],
                        "parameter_codes": pattern["parameter_codes"],
                        "train_candidate_windows_1day_stride": train_candidate_count if station["role"] == "train" else None,
                        "heldout_nonoverlap_candidate_windows": eval_candidate_count if station["role"] != "train" else None,
                        "heldout_nonoverlap_windows_scanned": eval_window_count if station["role"] != "train" else None,
                        "support_status": "supported" if (train_candidate_count if station["role"] == "train" else eval_candidate_count) > 0 else "no_eligible_window",
                    })

    # Train counts inform duration selection; held-out counts only report support after that selection.
    grouped = {}
    for row in results:
        key = (row["family_id"], row["block_minutes"], row["pattern_id"])
        item = grouped.setdefault(key, {
            "family_id": row["family_id"],
            "window_minutes": row["window_minutes"],
            "block_minutes": row["block_minutes"],
            "pattern_id": row["pattern_id"],
            "parameter_codes": row["parameter_codes"],
            "train_station_candidate_windows_1day_stride": 0,
            "train_station_support_count": 0,
            "validation_nonoverlap_windows": 0,
            "final_test_nonoverlap_windows": 0,
        })
        if row["role"] == "train":
            item["train_station_candidate_windows_1day_stride"] += row["train_candidate_windows_1day_stride"]
            item["train_station_support_count"] += int(row["train_candidate_windows_1day_stride"] > 0)
        elif row["role"] == "validation":
            item["validation_nonoverlap_windows"] += row["heldout_nonoverlap_candidate_windows"]
        elif row["role"] == "final_test":
            item["final_test_nonoverlap_windows"] += row["heldout_nonoverlap_candidate_windows"]

    out_path = root / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "analysis_id": "multistation_mask_support_eda_v1",
        "status": "diagnostic_frozen_split" if split_manifest.get("status") == "built_station_split_v1" else "diagnostic_candidate_split",
        "split_manifest": str(split_manifest_path.relative_to(root)),
        "split_manifest_status": split_manifest.get("status"),
        "mask_config": str(mask_config_path.relative_to(root)),
        "mask_plan_id": mask_config["mask_plan_id"],
        "selection_policy": "Select or remove duration families from train station natural-gap EDA and train target support only; validation/final-test counts are support checks and must not set durations.",
        "heldout_confidence_interval_minimum_clusters": mask_config["evaluation"]["minimum_independent_temporal_clusters_for_confidence_interval"],
        "summary_by_pattern_and_duration": list(grouped.values()),
        "per_station_support": results,
        "model_training_performed": False,
        "masks_generated": False,
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "task_count": len(results),
        "train_task_count_supported_on_all_train_stations": sum(
            row["role"] == "train" and row["support_status"] == "supported" for row in results
        ),
        "output": str(out_path.relative_to(root)),
        "masks_generated": False,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
