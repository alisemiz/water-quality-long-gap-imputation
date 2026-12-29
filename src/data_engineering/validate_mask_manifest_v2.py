#!/usr/bin/env python3
"""Validate v2 target eligibility only inside synthetic blackout intervals."""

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
    parser.add_argument("--manifest", default="data/processed/masks_v2/manifest.json")
    parser.add_argument("--output", default="data/processed/masks_v2/validation.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    manifest_path = root / args.manifest
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dataset_manifest = json.loads((root / "data/processed/smith_creek_15min_v1.manifest.json").read_text(encoding="utf-8"))
    dataset_config = json.loads((root / dataset_manifest["config"]).read_text(encoding="utf-8"))
    mask_config_path = root / manifest["mask_config"]
    mask_config = json.loads(mask_config_path.read_text(encoding="utf-8"))
    codes = list(dataset_config["channels"])
    split_ranges = {item["name"]: item for item in dataset_config["chronological_splits_utc"]}
    eligible = defaultdict(lambda: defaultdict(list))
    observed = defaultdict(lambda: defaultdict(list))
    split_global_start = {}
    source_path = root / dataset_manifest["output_csv"]
    source_hash_before = sha256(source_path)
    with source_path.open(newline="", encoding="utf-8") as handle:
        for row_index, row in enumerate(csv.DictReader(handle)):
            split = row["split"]
            if split not in ("train", "validation", "test"):
                continue
            split_global_start.setdefault(split, row_index)
            for code in codes:
                eligible[split][code].append(row[f"{code}_target_mask"] == "1")
                observed[split][code].append(row[f"{code}_observed"] == "1")

    errors = []
    example_counts = Counter()
    context_unavailable = Counter()
    context_natural_missing = Counter()
    context_quality_excluded = Counter()
    evaluation_windows = defaultdict(dict)
    evaluation_clusters = defaultdict(list)
    seen_ids = set()
    if manifest.get("status") != "generated_candidate_v2":
        errors.append("Manifest status is not generated_candidate_v2")
    if manifest.get("eligibility_policy") != "masked_channels_target_eligible_inside_blackout":
        errors.append("Unexpected v2 eligibility policy")
    if manifest.get("source_dataset_sha256") != dataset_manifest["output_sha256"] or source_hash_before != dataset_manifest["output_sha256"]:
        errors.append("Source dataset hash mismatch")
    if sha256(mask_config_path) != manifest["mask_config_sha256"]:
        errors.append("Mask config SHA-256 mismatch")

    for split, file_info in manifest["examples_by_split"].items():
        path = root / file_info["path"]
        if sha256(path) != file_info["sha256"]:
            errors.append(f"JSONL checksum mismatch: {path}")
            continue
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                record = json.loads(line)
                example_id = record["example_id"]
                if example_id in seen_ids:
                    errors.append(f"Duplicate example id: {example_id}")
                    break
                seen_ids.add(example_id)
                example_counts[split] += 1
                masked_codes = record["parameter_codes"]
                if record["split"] != split or not set(masked_codes).issubset(codes):
                    errors.append(f"Split/channel mismatch: {path}:{line_number}")
                    break
                start = parse_timestamp(record["window_start_utc"])
                end = parse_timestamp(record["window_end_exclusive_utc"])
                mask_start = parse_timestamp(record["mask_start_utc"])
                mask_end = parse_timestamp(record["mask_end_exclusive_utc"])
                expected_start = parse_timestamp(split_ranges[split]["start"])
                expected_end = parse_timestamp(split_ranges[split]["end_exclusive"])
                if start < expected_start or end > expected_end:
                    errors.append(f"Window crosses split boundary: {path}:{line_number}")
                    break
                if end - start != timedelta(days=record["window_days"]):
                    errors.append(f"Window duration mismatch: {path}:{line_number}")
                    break
                if mask_end - mask_start != timedelta(minutes=record["masked_steps_per_channel"] * STEP_MINUTES):
                    errors.append(f"Mask duration mismatch: {path}:{line_number}")
                    break
                if not (start <= mask_start < mask_end <= end):
                    errors.append(f"Mask outside window: {path}:{line_number}")
                    break
                grid_start = parse_timestamp(dataset_config["grid_start_utc"])
                global_offset = (start - grid_start).total_seconds() / (STEP_MINUTES * 60)
                if not global_offset.is_integer():
                    errors.append(f"Window start off grid: {path}:{line_number}")
                    break
                local_start = int(global_offset) - split_global_start[split]
                window_steps = int(record["window_steps"])
                if local_start < 0 or local_start + window_steps > len(eligible[split][codes[0]]):
                    errors.append(f"Window outside source split array: {path}:{line_number}")
                    break
                mask_offset = int((mask_start - start).total_seconds() // (STEP_MINUTES * 60))
                mask_steps = int(record["masked_steps_per_channel"])
                mask_slice = slice(local_start + mask_offset, local_start + mask_offset + mask_steps)
                if not all(all(eligible[split][code][mask_slice]) for code in masked_codes):
                    errors.append(f"Masked targets are not all eligible: {path}:{line_number}")
                    break
                if split == "train":
                    min_context = (1 if record["window_days"] == 7 else 6) * 96
                    if mask_offset < min_context or window_steps - mask_offset - mask_steps < min_context:
                        errors.append(f"Train mask lacks context margin: {path}:{line_number}")
                        break
                elif mask_offset != (window_steps - mask_steps) // 2:
                    errors.append(f"Evaluation mask is not centered: {path}:{line_number}")
                    break

                context_ranges = [slice(local_start, local_start + mask_offset), slice(local_start + mask_offset + mask_steps, local_start + window_steps)]
                has_unavailable = False
                has_natural_missing = False
                has_quality_excluded = False
                for code in codes:
                    for region in context_ranges:
                        if any(not flag for flag in eligible[split][code][region]):
                            has_unavailable = True
                        if any(not flag for flag in observed[split][code][region]):
                            has_natural_missing = True
                        if any(obs and not ok for obs, ok in zip(observed[split][code][region], eligible[split][code][region])):
                            has_quality_excluded = True
                context_unavailable[split] += int(has_unavailable)
                context_natural_missing[split] += int(has_natural_missing)
                context_quality_excluded[split] += int(has_quality_excluded)

                if split != "train" and record["window_days"] == 7:
                    group = (split, record["pattern_id"], record["masked_steps_per_channel"])
                    evaluation_windows[group][start] = end
                if split != "train":
                    cluster_group = (split, record["window_days"], record["pattern_id"], record["masked_steps_per_channel"])
                    evaluation_clusters[cluster_group].append((mask_start, mask_end, record.get("overlap_cluster_id")))

    for group, windows in evaluation_windows.items():
        ordered_starts = sorted(windows)
        for left, right in zip(ordered_starts, ordered_starts[1:]):
            if windows[left] > right:
                errors.append(f"7-day evaluation windows overlap in group {group}")
                break
    for group, intervals in evaluation_clusters.items():
        split, days, pattern_id, mask_steps = group
        cluster_number = 0
        cluster_end = None
        for start, end, cluster_id in sorted(intervals):
            if cluster_end is None or start > cluster_end:
                cluster_number += 1
                cluster_end = end
            else:
                cluster_end = max(cluster_end, end)
            expected_id = f"{split}_{days}d_{pattern_id}_{mask_steps // 96}d_cluster_{cluster_number:03d}"
            if cluster_id != expected_id:
                errors.append(f"Evaluation overlap-cluster id mismatch in group {group}")
                break

    expected_counts = {split: info["example_count"] for split, info in manifest["examples_by_split"].items()}
    if dict(example_counts) != expected_counts:
        errors.append("JSONL example counts do not match manifest")
    source_hash_after = sha256(source_path)
    if source_hash_after != source_hash_before:
        errors.append("Source dataset changed during validation")
    result = {
        "status": "passed" if not errors else "failed",
        "mask_plan_id": manifest["mask_plan_id"],
        "examples_checked": dict(example_counts),
        "context_with_target_unavailability": dict(context_unavailable),
        "context_with_natural_missing": dict(context_natural_missing),
        "context_with_quality_excluded_values": dict(context_quality_excluded),
        "source_dataset_sha256": source_hash_after,
        "source_dataset_modified": source_hash_after != dataset_manifest["output_sha256"],
        "errors": errors,
        "model_training_performed": False,
    }
    output_path = root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
