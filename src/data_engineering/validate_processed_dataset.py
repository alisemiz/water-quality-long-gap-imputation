#!/usr/bin/env python3
"""Validate structural and quality-mask invariants of the processed wide CSV."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import timedelta
from pathlib import Path

from pilot import parse_timestamp


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/processed/smith_creek_15min_v1.manifest.json")
    parser.add_argument("--output", default="data/processed/smith_creek_15min_v1_validation.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    manifest_path = root / args.manifest
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data_path = root / manifest["output_csv"]
    config_path = root / manifest["config"]
    config = json.loads(config_path.read_text(encoding="utf-8"))
    codes = list(config["channels"])
    start = parse_timestamp(config["grid_start_utc"])
    interval = timedelta(minutes=config["reference_interval_minutes"])
    errors = []
    actual_sha256 = hashlib.sha256(data_path.read_bytes()).hexdigest()
    if actual_sha256 != manifest["output_sha256"]:
        errors.append("Processed CSV SHA-256 does not match the build manifest")
    split_counts = Counter()
    channel_counts = {code: Counter() for code in codes}
    expected_timestamp = start
    row_count = 0

    with data_path.open(newline="", encoding="utf-8") as handle:
        for row_count, row in enumerate(csv.DictReader(handle), start=1):
            timestamp = parse_timestamp(row["timestamp_utc"])
            if timestamp != expected_timestamp:
                errors.append(f"Grid discontinuity or unordered timestamp at row {row_count}: {row['timestamp_utc']}")
                break
            expected_timestamp += interval
            split_counts[row["split"]] += 1
            for code in codes:
                raw_value = row[f"{code}_value_raw"]
                observed = row[f"{code}_observed"] == "1"
                target_value = row[f"{code}_target_value"]
                target_mask = row[f"{code}_target_mask"] == "1"
                status = row[f"{code}_approval_status"]
                qualifier = row[f"{code}_qualifier"]
                channel_counts[code]["observed"] += int(observed)
                channel_counts[code]["target_eligible"] += int(target_mask)
                if bool(raw_value) and not observed:
                    errors.append(f"Raw value exists without a source observation at row {row_count}, parameter {code}")
                    break
                if not observed and (status or qualifier):
                    errors.append(f"Source quality metadata exists without an observation at row {row_count}, parameter {code}")
                    break
                if target_mask:
                    if not observed:
                        errors.append(f"Target mask is set without a source observation at row {row_count}, parameter {code}")
                        break
                    if status != config["quality_policy"]["target_eligible_approval_status"] or qualifier:
                        errors.append(f"Ineligible target mask at row {row_count}, parameter {code}")
                        break
                    if raw_value == "" or target_value == "":
                        errors.append(f"Target-eligible value is blank at row {row_count}, parameter {code}")
                        break
                    if target_value != raw_value:
                        errors.append(f"Target value differs from raw value at row {row_count}, parameter {code}")
                        break
                elif target_value:
                    errors.append(f"Target value without target mask at row {row_count}, parameter {code}")
                    break
            if errors:
                break

    if row_count != manifest["row_count"]:
        errors.append(f"Row count mismatch: expected {manifest['row_count']}, read {row_count}")
    for code in codes:
        for key in ("observed", "target_eligible"):
            if channel_counts[code][key] != manifest["per_channel_counts"][code][key]:
                errors.append(f"Manifest count mismatch for {code} {key}")
    if dict(split_counts) != manifest["split_row_counts"]:
        errors.append("Split row counts do not match the build manifest")

    result = {
        "dataset_id": manifest["dataset_id"],
        "status": "passed" if not errors else "failed",
        "rows_read": row_count,
        "split_row_counts": dict(split_counts),
        "channel_counts": {code: dict(counts) for code, counts in channel_counts.items()},
        "errors": errors,
        "synthetic_masks_present": False,
        "imputation_performed": False,
    }
    output_path = root / args.output
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
