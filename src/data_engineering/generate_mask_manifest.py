#!/usr/bin/env python3
"""Generate separate, reproducible artificial blackout manifests from eligible windows."""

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
STEPS_PER_DAY = 24 * 60 // STEP_MINUTES


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-manifest", default="data/processed/smith_creek_15min_v1.manifest.json")
    parser.add_argument("--mask-config", default="configs/data_engineering/mask_scenarios_v1.json")
    parser.add_argument("--output-dir", default="data/processed/masks_v1")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    dataset_manifest_path = root / args.dataset_manifest
    dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    dataset_config = json.loads((root / dataset_manifest["config"]).read_text(encoding="utf-8"))
    mask_config_path = root / args.mask_config
    mask_config = json.loads(mask_config_path.read_text(encoding="utf-8"))
    if dataset_config.get("status") != "frozen_v1" or mask_config.get("status") != "frozen_v1":
        parser.error("Freeze dataset and mask configs before generating manifests")

    data_path = root / dataset_manifest["output_csv"]
    codes = list(dataset_config["channels"])
    split_names = [split["name"] for split in dataset_config["chronological_splits_utc"][:3]]
    eligible = {name: [] for name in split_names}
    starts = {name: [] for name in split_names}
    with data_path.open(newline="", encoding="utf-8") as handle:
        for row_index, row in enumerate(csv.DictReader(handle)):
            split = row["split"]
            if split not in eligible:
                continue
            eligible[split].append(all(row[f"{code}_target_mask"] == "1" for code in codes))
            starts[split].append(row_index)

    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    window_counts = {split: {} for split in split_names}
    mask_counts = {split: 0 for split in split_names}
    examples_per_split = {split: [] for split in split_names}
    patterns_by_family = {family["window_days"]: family for family in mask_config["window_families"]}

    for split in split_names:
        prefix = [0]
        for flag in eligible[split]:
            prefix.append(prefix[-1] + int(flag))
        rng = random.Random(mask_config["seeds"][split])
        records = []
        for family in mask_config["window_families"]:
            days = family["window_days"]
            window_steps = days * STEPS_PER_DAY
            if split != "train" and days == 7:
                # Greedily pack non-overlapping evaluation windows, scanning every
                # 15-minute start so gaps do not force a coarse calendar phase.
                stride_steps = 1
                candidates = []
                next_allowed_start = 0
                for start in range(0, max(0, len(eligible[split]) - window_steps + 1)):
                    if start < next_allowed_start:
                        continue
                    if prefix[start + window_steps] - prefix[start] == window_steps:
                        candidates.append(start)
                        next_allowed_start = start + window_steps
            else:
                stride_steps = family["candidate_stride_days"][split] * STEPS_PER_DAY
                candidates = []
                for start in range(0, max(0, len(eligible[split]) - window_steps + 1), stride_steps):
                    if prefix[start + window_steps] - prefix[start] == window_steps:
                        candidates.append(start)
            window_counts[split][f"{days}_day"] = len(candidates)
            for window_number, local_start in enumerate(candidates):
                global_start = starts[split][local_start]
                window_start_time = parse_timestamp(dataset_config["grid_start_utc"]) + timedelta(minutes=global_start * STEP_MINUTES)
                window_end_time = window_start_time + timedelta(minutes=window_steps * STEP_MINUTES)
                for pattern in family["mask_patterns"]:
                    for block_days in family["block_days"]:
                        block_steps = block_days * STEPS_PER_DAY
                        if split == "train":
                            min_context = (1 if days == 7 else 6) * STEPS_PER_DAY
                            min_start = min_context
                            max_start = window_steps - block_steps - min_context
                            mask_offset = rng.randint(min_start, max_start)
                        else:
                            mask_offset = (window_steps - block_steps) // 2
                        mask_start_time = window_start_time + timedelta(minutes=mask_offset * STEP_MINUTES)
                        mask_end_time = mask_start_time + timedelta(minutes=block_steps * STEP_MINUTES)
                        seed = rng.randrange(0, 2**32) if split == "train" else mask_config["seeds"][split]
                        records.append({
                            "example_id": f"{split}_{days}d_{window_number:05d}_{pattern['id']}_{block_days}d",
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
                            "parameter_codes": pattern["parameter_codes"],
                            "seed": seed,
                        })
        records.sort(key=lambda record: (record["window_days"], record["window_start_utc"], record["pattern_id"], record["masked_steps_per_channel"]))
        output_path = output_dir / f"{split}.jsonl"
        with output_path.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        mask_counts[split] = len(records)
        examples_per_split[split] = {"path": str(output_path.relative_to(root)), "example_count": len(records), "sha256": sha256(output_path)}

    result = {
        "mask_plan_id": mask_config["mask_plan_id"],
        "dataset_id": dataset_config["dataset_id"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "generated_candidate_v1",
        "source_dataset": dataset_manifest["output_csv"],
        "source_dataset_sha256": dataset_manifest["output_sha256"],
        "dataset_config": str((root / dataset_manifest["config"]).relative_to(root)),
        "mask_config": str(mask_config_path.relative_to(root)),
        "mask_config_sha256": sha256(mask_config_path),
        "full_window_candidates": window_counts,
        "examples_by_split": examples_per_split,
        "total_mask_examples": sum(mask_counts.values()),
        "source_values_modified": False,
        "model_training_performed": False,
        "notes": "Validation/test positions are centered and fixed; train positions use configured seeds. Repeated and overlapping windows are correlated, not independent observations.",
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
