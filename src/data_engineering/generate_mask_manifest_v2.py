#!/usr/bin/env python3
"""Generate candidate v2 masks that permit natural/quality gaps in context."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

from pilot import parse_timestamp

STEP_MINUTES = 15
STEPS_PER_DAY = 96


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-manifest", default="data/processed/smith_creek_15min_v1.manifest.json")
    parser.add_argument("--mask-config", default="configs/data_engineering/mask_scenarios_v2.json")
    parser.add_argument("--output-dir", default="data/processed/masks_v2")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    dataset_manifest_path = root / args.dataset_manifest
    dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    dataset_config = json.loads((root / dataset_manifest["config"]).read_text(encoding="utf-8"))
    mask_config_path = root / args.mask_config
    mask_config = json.loads(mask_config_path.read_text(encoding="utf-8"))
    if dataset_config.get("status") != "frozen_v1":
        parser.error("The source dataset config must be frozen")
    if mask_config.get("status") != "candidate_v2":
        parser.error("Expected a candidate_v2 mask config")
    if mask_config["eligibility"].get("policy") != "masked_channels_target_eligible_inside_blackout":
        parser.error("Unexpected v2 eligibility policy")

    codes = list(dataset_config["channels"])
    split_names = ("train", "validation", "test")
    eligibility = {split: {code: [] for code in codes} for split in split_names}
    split_global_start = {}
    with (root / dataset_manifest["output_csv"]).open(newline="", encoding="utf-8") as handle:
        for row_index, row in enumerate(csv.DictReader(handle)):
            split = row["split"]
            if split not in eligibility:
                continue
            split_global_start.setdefault(split, row_index)
            for code in codes:
                eligibility[split][code].append(row[f"{code}_target_mask"] == "1")

    prefixes = {}
    for split in split_names:
        prefixes[split] = {}
        for code in codes:
            prefix = [0]
            for eligible in eligibility[split][code]:
                prefix.append(prefix[-1] + int(eligible))
            prefixes[split][code] = prefix

    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    examples_by_split = {}
    selected_windows_by_scenario = {split: {} for split in split_names}
    grid_start = parse_timestamp(dataset_config["grid_start_utc"])

    for split in split_names:
        rng = random.Random(mask_config["seeds"][split])
        records = []
        for family in mask_config["window_families"]:
            days = int(family["window_days"])
            window_steps = days * STEPS_PER_DAY
            n_rows = len(eligibility[split][codes[0]])
            max_start = n_rows - window_steps
            if max_start < 0:
                continue
            if split != "train" and days == 7:
                starts = range(max_start + 1)  # scan each 15-minute point; greedily pack below
            else:
                stride = int(family["candidate_stride_days"][split]) * STEPS_PER_DAY
                starts = range(0, max_start + 1, stride)

            for pattern in family["mask_patterns"]:
                masked_codes = list(pattern["parameter_codes"])
                for block_days in family["block_days"]:
                    block_steps = int(block_days) * STEPS_PER_DAY
                    min_context = (1 if days == 7 else 6) * STEPS_PER_DAY
                    min_offset = min_context if split == "train" else (window_steps - block_steps) // 2
                    max_offset = window_steps - block_steps - min_context if split == "train" else min_offset
                    scenario_key = f"{days}_day/{pattern['id']}/{block_days}_day"
                    selected_windows_by_scenario[split][scenario_key] = 0
                    next_allowed_start = 0

                    for local_start in starts:
                        if split != "train" and days == 7 and local_start < next_allowed_start:
                            continue
                        if split == "train":
                            valid_offsets = []
                            for offset in range(min_offset, max_offset + 1):
                                block_start = local_start + offset
                                block_end = block_start + block_steps
                                if all(
                                    prefixes[split][code][block_end] - prefixes[split][code][block_start] == block_steps
                                    for code in masked_codes
                                ):
                                    valid_offsets.append(offset)
                            if not valid_offsets:
                                continue
                            mask_offset = rng.choice(valid_offsets)
                        else:
                            mask_offset = min_offset
                            block_start = local_start + mask_offset
                            block_end = block_start + block_steps
                            if not all(
                                prefixes[split][code][block_end] - prefixes[split][code][block_start] == block_steps
                                for code in masked_codes
                            ):
                                continue

                        global_start = split_global_start[split] + local_start
                        window_start_time = grid_start + timedelta(minutes=global_start * STEP_MINUTES)
                        window_end_time = window_start_time + timedelta(minutes=window_steps * STEP_MINUTES)
                        mask_start_time = window_start_time + timedelta(minutes=mask_offset * STEP_MINUTES)
                        mask_end_time = mask_start_time + timedelta(minutes=block_steps * STEP_MINUTES)
                        selected_windows_by_scenario[split][scenario_key] += 1
                        window_number = selected_windows_by_scenario[split][scenario_key] - 1
                        records.append({
                            "example_id": f"{split}_{days}d_{pattern['id']}_{block_days}d_{window_number:05d}",
                            "dataset_id": dataset_config["dataset_id"],
                            "split": split,
                            "window_days": days,
                            "window_start_utc": window_start_time.isoformat().replace("+00:00", "Z"),
                            "window_end_exclusive_utc": window_end_time.isoformat().replace("+00:00", "Z"),
                            "mask_start_utc": mask_start_time.isoformat().replace("+00:00", "Z"),
                            "mask_end_exclusive_utc": mask_end_time.isoformat().replace("+00:00", "Z"),
                            "window_steps": window_steps,
                            "masked_steps_per_channel": block_steps,
                            "masked_fraction_of_window": round(block_steps / window_steps, 6),
                            "pattern_id": pattern["id"],
                            "parameter_codes": masked_codes,
                            "seed": int(mask_config["seeds"][split]),
                        })
                        if split != "train" and days == 7:
                            next_allowed_start = local_start + window_steps

        scenario_records = {}
        for record in records:
            key = (record["window_days"], record["pattern_id"], record["masked_steps_per_channel"])
            scenario_records.setdefault(key, []).append(record)
        for (days, pattern_id, mask_steps), group_records in scenario_records.items():
            if split == "train":
                for record in group_records:
                    record["overlap_cluster_id"] = None
                continue
            ordered = sorted(group_records, key=lambda item: item["mask_start_utc"])
            cluster_number = 0
            cluster_end = None
            for record in ordered:
                mask_start = parse_timestamp(record["mask_start_utc"])
                mask_end = parse_timestamp(record["mask_end_exclusive_utc"])
                if cluster_end is None or mask_start > cluster_end:
                    cluster_number += 1
                    cluster_end = mask_end
                else:
                    cluster_end = max(cluster_end, mask_end)
                record["overlap_cluster_id"] = f"{split}_{days}d_{pattern_id}_{mask_steps // STEPS_PER_DAY}d_cluster_{cluster_number:03d}"

        records.sort(key=lambda item: (item["window_days"], item["window_start_utc"], item["pattern_id"], item["masked_steps_per_channel"]))
        output_path = output_dir / f"{split}.jsonl"
        with output_path.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        examples_by_split[split] = {
            "path": str(output_path.relative_to(root)),
            "example_count": len(records),
            "sha256": sha256(output_path),
        }

    result = {
        "mask_plan_id": mask_config["mask_plan_id"],
        "dataset_id": dataset_config["dataset_id"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "generated_candidate_v2",
        "eligibility_policy": mask_config["eligibility"]["policy"],
        "source_dataset": dataset_manifest["output_csv"],
        "source_dataset_sha256": dataset_manifest["output_sha256"],
        "dataset_config": str((root / dataset_manifest["config"]).relative_to(root)),
        "mask_config": str(mask_config_path.relative_to(root)),
        "mask_config_sha256": sha256(mask_config_path),
        "selected_windows_by_scenario": selected_windows_by_scenario,
        "examples_by_split": examples_by_split,
        "total_mask_examples": sum(item["example_count"] for item in examples_by_split.values()),
        "source_values_modified": False,
        "model_training_performed": False,
        "notes": "Natural/quality-excluded context remains unavailable to input; only hidden-channel targets inside each blackout require eligibility. Seven-day evaluation groups are non-overlapping per pattern/block; 30-day groups can overlap.",
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
