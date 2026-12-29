#!/usr/bin/env python3
"""Create role-labeled multistation tables without changing candidate source tables."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from pilot import parse_timestamp


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-config", default="configs/data_engineering/station_split_multistation_v1.json")
    parser.add_argument("--output-dir", default="data/processed/multistation_candidate_v1")
    parser.add_argument("--manifest", default="data/processed/multistation_candidate_v1/manifest.json")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    split_config_path = root / args.split_config
    split_plan = json.loads(split_config_path.read_text(encoding="utf-8"))
    if split_plan.get("status") not in {"candidate_v1", "frozen_v1"}:
        parser.error("Split config status must be candidate_v1 or frozen_v1")
    built_status = "built_station_split_v1" if split_plan.get("status") == "frozen_v1" else "built_station_split_candidate_v1"

    role_names = ("train", "validation", "final_test")
    assignments: dict[str, dict] = {}
    for role in role_names:
        for station in split_plan["primary_split"][role]:
            station_id = station["station_id"]
            if station_id in assignments:
                parser.error(f"Station {station_id} appears in more than one primary split role")
            assignments[station_id] = {**station, "role": role}

    output_dir = root / args.output_dir
    station_output_dir = root / "configs" / "data_engineering" / "station_split_v1"
    output_dir.mkdir(parents=True, exist_ok=True)
    station_output_dir.mkdir(parents=True, exist_ok=True)
    station_manifests = []

    for station_id, assignment in assignments.items():
        source_manifest_path = root / assignment["source_dataset_manifest"]
        source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
        source_csv_path = root / source_manifest["output_csv"]
        source_config_path = root / source_manifest["config"]
        source_config = json.loads(source_config_path.read_text(encoding="utf-8"))

        if source_manifest.get("station_id") != station_id or source_config.get("station_id") != station_id:
            parser.error(f"Station ID mismatch for {station_id}: source manifest/config disagree")
        if source_manifest.get("reference_interval_minutes") != 15 or source_config.get("reference_interval_minutes") != 15:
            parser.error(f"Primary station {station_id} is not on the declared 15-minute reference interval")
        if sha256(source_csv_path) != source_manifest.get("output_sha256"):
            parser.error(f"Source candidate hash mismatch for {station_id}")
        codes = list(source_config["channels"])
        if codes != split_plan["target_channel_order"]:
            parser.error(f"Target channel order mismatch for {station_id}: {codes}")

        role = assignment["role"]
        csv_split = {"train": "train", "validation": "validation", "final_test": "test"}[role]
        output_path = output_dir / role / f"{station_id}.csv"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        counts = {code: Counter() for code in codes}
        row_count = 0
        expected_time = parse_timestamp(source_config["grid_start_utc"])
        step = timedelta(minutes=15)
        fieldnames = None

        with source_csv_path.open(newline="", encoding="utf-8") as source_handle:
            reader = csv.DictReader(source_handle)
            fieldnames = reader.fieldnames
            if not fieldnames or "split" not in fieldnames or "timestamp_utc" not in fieldnames:
                parser.error(f"Source candidate has no split/timestamp fields: {station_id}")
            with output_path.open("w", newline="", encoding="utf-8") as output_handle:
                writer = csv.DictWriter(output_handle, fieldnames=fieldnames)
                writer.writeheader()
                for row in reader:
                    timestamp = parse_timestamp(row["timestamp_utc"])
                    if timestamp != expected_time:
                        parser.error(f"Source grid is not continuous for {station_id} at row {row_count + 1}")
                    expected_time += step
                    row["split"] = csv_split
                    writer.writerow(row)
                    row_count += 1
                    for code in codes:
                        counts[code]["observed"] += int(row[f"{code}_observed"] == "1")
                        counts[code]["target_eligible"] += int(row[f"{code}_target_mask"] == "1")

        if row_count != source_manifest.get("row_count"):
            parser.error(f"Source row count mismatch for {station_id}: {row_count}")
        if expected_time != parse_timestamp(source_config["grid_end_exclusive_utc"]):
            parser.error(f"Source grid end mismatch for {station_id}")

        split_dataset_id = f"{station_id.lower().replace('-', '_')}_multistation_v1"
        station_config = dict(source_config)
        station_config.update({
            "dataset_id": split_dataset_id,
            "status": "frozen_v1" if split_plan.get("status") == "frozen_v1" else "candidate_v1",
            "station_role": role,
            "station_class": assignment["station_class"],
            "source_candidate_config": str(source_config_path.relative_to(root)),
            "chronological_splits_utc": [{
                "name": csv_split,
                "start": source_config["grid_start_utc"],
                "end_exclusive": source_config["grid_end_exclusive_utc"],
            }],
            "synthetic_masks_generated": False,
            "model_training_performed": False,
            "freeze_note": "Station-ID group split only. The entire selected candidate window is assigned to this station role; original candidate tables remain unchanged.",
        })
        split_config_file = station_output_dir / f"{station_id.lower().replace('-', '_')}_multistation_v1.json"
        split_config_file.write_text(json.dumps(station_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        split_manifest = {
            "dataset_id": split_dataset_id,
            "station_id": station_id,
            "station_name": assignment["station_name"],
            "state": assignment["state"],
            "station_role": role,
            "station_class": assignment["station_class"],
            "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": built_status,
            "config": str(split_config_file.relative_to(root)),
            "source_candidate_manifest": str(source_manifest_path.relative_to(root)),
            "source_candidate_csv": str(source_csv_path.relative_to(root)),
            "source_candidate_sha256": source_manifest["output_sha256"],
            "source_audit": source_manifest.get("source_audit"),
            "output_csv": str(output_path.relative_to(root)),
            "output_sha256": sha256(output_path),
            "row_count": row_count,
            "reference_interval_minutes": 15,
            "window_utc": source_manifest.get("window_utc"),
            "split_row_counts": {csv_split: row_count},
            "per_channel_counts": {code: dict(value) for code, value in counts.items()},
            "synthetic_masks_generated": False,
            "imputation_performed": False,
            "model_training_performed": False,
        }
        station_manifest_path = output_path.with_suffix(".manifest.json")
        station_manifest_path.write_text(json.dumps(split_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        station_manifests.append({
            "station_id": station_id,
            "station_name": assignment["station_name"],
            "state": assignment["state"],
            "role": role,
            "station_class": assignment["station_class"],
            "dataset_manifest": str(station_manifest_path.relative_to(root)),
            "output_csv": str(output_path.relative_to(root)),
            "source_candidate_sha256": source_manifest["output_sha256"],
            "output_sha256": split_manifest["output_sha256"],
            "row_count": row_count,
            "target_eligible_counts_by_parameter": {
                code: counts[code]["target_eligible"] for code in codes
            },
        })

    result = {
        "split_id": split_plan["split_id"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": built_status,
        "split_config": str(split_config_path.relative_to(root)),
        "core_station_ids": split_plan["primary_split"]["core_station_ids"],
        "core_station_count": len(split_plan["primary_split"]["core_station_ids"]),
        "station_count_by_role": {
            role: sum(item["role"] == role for item in station_manifests) for role in role_names
        },
        "stations": station_manifests,
        "challenge_stations": split_plan.get("challenge_stations", []),
        "excluded_stations": split_plan.get("excluded_stations", []),
        "model_training_performed": False,
        "notes": "Station role is the outer split unit. Source candidate tables are unchanged; role-labeled copies are separate and hash-linked to their source candidates.",
    }
    manifest_path = root / args.manifest
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "core_station_count": result["core_station_count"],
        "station_count_by_role": result["station_count_by_role"],
        "manifest": str(manifest_path.relative_to(root)),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
