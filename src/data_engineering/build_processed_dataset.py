#!/usr/bin/env python3
"""Build a wide 15-minute dataset while preserving raw observations and flags."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from pilot import parse_timestamp


def iso_utc(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def split_for(timestamp: datetime, splits: list[dict]) -> str:
    for split in splits:
        start = parse_timestamp(split["start"])
        end = parse_timestamp(split["end_exclusive"])
        if start <= timestamp < end:
            return split["name"]
    return "unassigned"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data_engineering/smith_creek_dataset_v1.json")
    parser.add_argument("--audit", default="data/interim/stations/USGS-01632900/analysis/archive_boundary_audit.json")
    parser.add_argument("--output", default="data/processed/smith_creek_15min_v1.csv")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    config_path = root / args.config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    audit_path = root / args.audit
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("status") != "passed":
        parser.error("Archive integrity audit must pass before dataset build")
    if audit["station"] != config["station_id"]:
        parser.error("Dataset config and archive audit station IDs differ")

    start = parse_timestamp(config["grid_start_utc"])
    end = parse_timestamp(config["grid_end_exclusive_utc"])
    step_seconds = config["reference_interval_minutes"] * 60
    expected_steps = int((end - start).total_seconds() // step_seconds)
    if start + timedelta(seconds=expected_steps * step_seconds) != end:
        parser.error("Grid end must align exactly with the configured interval")
    codes = list(config["channels"])
    configured_series_ids: dict[str, list[str] | None] = {}
    selected_series_filters: dict[str, set[str] | None] = {}
    for code in codes:
        channel_config = config["channels"][code]
        series_ids = channel_config.get("time_series_ids")
        if series_ids is None and channel_config.get("time_series_id"):
            series_ids = [channel_config["time_series_id"]]
        elif isinstance(series_ids, str):
            series_ids = [series_ids]
        if series_ids is not None and (not isinstance(series_ids, list) or not series_ids or any(not item for item in series_ids)):
            parser.error(f"Channel {code} time_series_ids must be a non-empty list of IDs when configured")
        configured_series_ids[code] = series_ids
        selected_series_filters[code] = set(series_ids) if series_ids is not None else None
    splits = config["chronological_splits_utc"]

    fieldnames = ["timestamp_utc", "split"]
    for code in codes:
        fieldnames.extend([
            f"{code}_value_raw", f"{code}_observed", f"{code}_approval_status",
            f"{code}_qualifier", f"{code}_target_value", f"{code}_target_mask",
        ])
    output_path = root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    per_channel = {code: Counter() for code in codes}
    selected_series_ids = {code: set() for code in codes}
    excluded_series_ids = {code: set() for code in codes}
    excluded_series_records = Counter()
    split_counts = Counter()
    chunk_reports = []

    with output_path.open("w", newline="", encoding="utf-8") as output_handle:
        writer = csv.DictWriter(output_handle, fieldnames=fieldnames)
        writer.writeheader()
        for chunk in audit["chunks"]:
            manifest_path = Path(chunk["manifest"])
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            chunk_start = parse_timestamp(manifest["requested_window_utc"]["start"])
            chunk_end = parse_timestamp(manifest["requested_window_utc"]["end"])
            index = max(0, int((chunk_start - start).total_seconds() // step_seconds))
            stop_index = min(
                expected_steps,
                max(0, int((chunk_end - start).total_seconds() // step_seconds) + 1),
            )
            if stop_index <= index:
                chunk_reports.append({
                    "manifest": str(manifest_path),
                    "grid_rows": 0,
                    "source_records": manifest.get("record_count", 0),
                    "outside_configured_grid": True,
                })
                continue
            csv_path = root / manifest["derived_outputs"]["normalized_long_csv"]
            observations = {code: {} for code in codes}
            with csv_path.open(newline="", encoding="utf-8") as source_handle:
                for row in csv.DictReader(source_handle):
                    code = row["parameter_code"]
                    if code not in observations or not row["time_utc"]:
                        continue
                    allowed_series = selected_series_filters[code]
                    series_id = row.get("time_series_id") or "(missing)"
                    if allowed_series is not None and series_id not in allowed_series:
                        excluded_series_records[code] += 1
                        excluded_series_ids[code].add(series_id)
                        continue
                    timestamp = parse_timestamp(row["time_utc"])
                    key = iso_utc(timestamp)
                    if key in observations[code]:
                        previous_series = observations[code][key].get("time_series_id") or "(missing)"
                        raise ValueError(
                            f"Duplicate selected source timestamp for {code}: {key}; "
                            f"series {previous_series!r} and {series_id!r}. "
                            "Resolve the series selection explicitly before building the wide dataset."
                        )
                    observations[code][key] = row
                    selected_series_ids[code].add(series_id)

            chunk_rows = 0
            for grid_index in range(index, stop_index):
                timestamp = start + timedelta(seconds=grid_index * step_seconds)
                row_out = {"timestamp_utc": iso_utc(timestamp), "split": split_for(timestamp, splits)}
                split_counts[row_out["split"]] += 1
                for code in codes:
                    source_row = observations[code].get(row_out["timestamp_utc"])
                    usable = bool(
                        source_row
                        and source_row["value"] not in ("", None)
                        and source_row["approval_status"] == config["quality_policy"]["target_eligible_approval_status"]
                        and not source_row["qualifier"]
                    )
                    row_out[f"{code}_value_raw"] = source_row["value"] if source_row else ""
                    row_out[f"{code}_observed"] = int(source_row is not None)
                    row_out[f"{code}_approval_status"] = source_row["approval_status"] if source_row else ""
                    row_out[f"{code}_qualifier"] = source_row["qualifier"] if source_row else ""
                    row_out[f"{code}_target_value"] = source_row["value"] if usable else ""
                    row_out[f"{code}_target_mask"] = int(usable)
                    per_channel[code]["observed"] += int(source_row is not None)
                    per_channel[code]["target_eligible"] += int(usable)
                    per_channel[code]["excluded_quality_or_missing"] += int(not usable)
                writer.writerow(row_out)
                chunk_rows += 1
            chunk_reports.append({"manifest": str(manifest_path), "grid_rows": chunk_rows, "source_records": manifest.get("record_count", 0)})

    digest = hashlib.sha256(output_path.read_bytes()).hexdigest()
    result_manifest = {
        "dataset_id": config["dataset_id"],
        "station_id": config["station_id"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "built_candidate_v1",
        "config": str(config_path.relative_to(root)),
        "source_audit": str(audit_path.relative_to(root)),
        "source_chunks": chunk_reports,
        "output_csv": str(output_path.relative_to(root)),
        "output_sha256": digest,
        "row_count": expected_steps,
        "reference_interval_minutes": config["reference_interval_minutes"],
        "window_utc": {"start": config["grid_start_utc"], "end_exclusive": config["grid_end_exclusive_utc"]},
        "split_row_counts": dict(split_counts),
        "per_channel_counts": {code: dict(counts) for code, counts in per_channel.items()},
        "series_selection": {
            code: {
                "configured_time_series_ids": config["channels"][code].get("time_series_ids")
                or configured_series_ids[code],
                "observed_selected_time_series_ids": sorted(selected_series_ids[code]),
                "excluded_source_record_count": excluded_series_records[code],
                "excluded_time_series_ids": sorted(excluded_series_ids[code]),
            }
            for code in codes
        },
        "synthetic_masks_generated": False,
        "imputation_performed": False,
        "model_training_performed": False,
        "notes": "Raw values/status/qualifiers and target eligibility are separate. This candidate retains the full grid and does not impute natural gaps.",
    }
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(result_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": result_manifest["status"], "rows": expected_steps, "sha256": digest, "output": str(output_path), "manifest": str(manifest_path), "per_channel_counts": result_manifest["per_channel_counts"], "split_row_counts": result_manifest["split_row_counts"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
