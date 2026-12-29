#!/usr/bin/env python3
"""Validate generated blackout ranges against eligible rows in the source dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path

from pilot import parse_timestamp

STEP_MINUTES = 15


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/processed/masks_v1/manifest.json")
    parser.add_argument("--output", default="data/processed/masks_v1/validation.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    manifest_path = root / args.manifest
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dataset_manifest = json.loads((root / "data/processed/smith_creek_15min_v1.manifest.json").read_text(encoding="utf-8"))
    config = json.loads((root / "configs/data_engineering/smith_creek_dataset_v1.json").read_text(encoding="utf-8"))
    codes = list(config["channels"])
    starts = {}
    eligible_by_split = defaultdict(list)
    with (root / dataset_manifest["output_csv"]).open(newline="", encoding="utf-8") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            split = row["split"]
            starts.setdefault(split, index)
            if split in ("train", "validation", "test"):
                eligible_by_split[split].append(all(row[f"{code}_target_mask"] == "1" for code in codes))

    errors = []
    example_counts = Counter()
    window_starts = defaultdict(set)
    window_ends = defaultdict(dict)
    allowed_codes = set(codes)
    for split, file_info in manifest["examples_by_split"].items():
        path = root / file_info["path"]
        if sha256(path) != file_info["sha256"]:
            errors.append(f"JSONL checksum mismatch: {path}")
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                record = json.loads(line)
                example_counts[split] += 1
                codes_masked = record["parameter_codes"]
                if record["split"] != split or not set(codes_masked).issubset(allowed_codes):
                    errors.append(f"Split/channel mismatch: {path}:{line_number}")
                    break
                window_start = parse_timestamp(record["window_start_utc"])
                window_end = parse_timestamp(record["window_end_exclusive_utc"])
                mask_start = parse_timestamp(record["mask_start_utc"])
                mask_end = parse_timestamp(record["mask_end_exclusive_utc"])
                expected_window = timedelta(days=record["window_days"])
                expected_mask = timedelta(minutes=record["masked_steps_per_channel"] * STEP_MINUTES)
                if window_end - window_start != expected_window or mask_end - mask_start != expected_mask:
                    errors.append(f"Duration mismatch: {path}:{line_number}")
                    break
                if not (window_start <= mask_start < mask_end <= window_end):
                    errors.append(f"Mask falls outside its window: {path}:{line_number}")
                    break
                dataset_start = parse_timestamp(config["grid_start_utc"])
                global_start_index = int((window_start - dataset_start).total_seconds() // (STEP_MINUTES * 60))
                local_start = global_start_index - starts[split]
                window_steps = record["window_steps"]
                flags = eligible_by_split[split][local_start:local_start + window_steps]
                if len(flags) != window_steps or not all(flags):
                    errors.append(f"Window contains an ineligible target: {path}:{line_number}")
                    break
                mask_offset = int((mask_start - window_start).total_seconds() // (STEP_MINUTES * 60))
                if split == "train":
                    min_context = (1 if record["window_days"] == 7 else 6) * 96
                    if mask_offset < min_context or window_steps - mask_offset - record["masked_steps_per_channel"] < min_context:
                        errors.append(f"Train mask lacks required context: {path}:{line_number}")
                        break
                elif mask_offset != (window_steps - record["masked_steps_per_channel"]) // 2:
                    errors.append(f"Evaluation mask is not centered: {path}:{line_number}")
                    break
                if split != "train" and record["window_days"] == 7:
                    window_starts[split].add(window_start)
                    window_ends[split][window_start] = window_end
    for split, starts_set in window_starts.items():
        ordered = sorted(starts_set)
        for left, right in zip(ordered, ordered[1:]):
            if window_ends[split][left] > right:
                errors.append(f"7-day evaluation windows overlap in {split}")
                break
    expected_counts = {split: info["example_count"] for split, info in manifest["examples_by_split"].items()}
    if dict(example_counts) != expected_counts:
        errors.append("JSONL example counts do not match mask manifest")
    result = {
        "status": "passed" if not errors else "failed",
        "mask_plan_id": manifest["mask_plan_id"],
        "examples_checked": dict(example_counts),
        "errors": errors,
        "source_dataset_modified": False,
        "model_training_performed": False,
    }
    output_path = root / args.output
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
