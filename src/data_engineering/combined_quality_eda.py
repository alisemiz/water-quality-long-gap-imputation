#!/usr/bin/env python3
"""Summarize approval status, qualifiers, and natural gaps across archive chunks."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from pilot import PARAMETERS, parse_timestamp
from dataset_scope import load_dataset_scope, row_in_scope


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", default="data/interim/stations/USGS-01632900/analysis/archive_boundary_audit.json")
    parser.add_argument("--output", default="data/interim/stations/USGS-01632900/analysis/combined_quality_eda.json")
    parser.add_argument("--long-gap-hours", type=float, default=6.0)
    parser.add_argument("--dataset-config", help="Optional station dataset config that limits EDA to its grid and source series.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    audit = json.loads((root / args.audit).read_text(encoding="utf-8"))
    if audit.get("status") != "passed":
        parser.error("Archive boundary audit must pass before combined EDA")
    scope = load_dataset_scope(root, args.dataset_config)

    per_code = {
        code: {
            "row_count": 0,
            "min_time_utc": None,
            "max_time_utc": None,
            "approval_status_counts": Counter(),
            "qualifier_counts": Counter(),
            "monthly_status_counts": defaultdict(Counter),
            "status_periods": [],
            "_active_status": None,
            "_active_start": None,
            "_active_end": None,
            "_active_count": 0,
            "_previous_time": None,
            "duplicate_timestamp_count": 0,
            "out_of_order_timestamp_count": 0,
            "off_grid_count": 0,
            "gap_counts": Counter(),
            "long_gaps": [],
        }
        for code in PARAMETERS
    }
    total_rows = 0
    chunk_inputs = []
    for chunk in audit["chunks"]:
        manifest_path = Path(chunk["manifest"])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        csv_path = root / manifest["derived_outputs"]["normalized_long_csv"]
        chunk_inputs.append({"manifest": str(manifest_path), "csv": str(csv_path)})
        with csv_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                code = row["parameter_code"]
                if code not in per_code:
                    continue
                if not row_in_scope(row, code, scope):
                    continue
                stat = per_code[code]
                timestamp = parse_timestamp(row["time_utc"])
                stamp = timestamp.isoformat()
                status = row["approval_status"] or "(missing)"
                qualifier = row["qualifier"] or "(none)"
                stat["row_count"] += 1
                total_rows += 1
                stat["min_time_utc"] = stamp if stat["min_time_utc"] is None else stat["min_time_utc"]
                stat["max_time_utc"] = stamp
                stat["approval_status_counts"][status] += 1
                stat["qualifier_counts"][qualifier] += 1
                stat["monthly_status_counts"][timestamp.strftime("%Y-%m")][status] += 1
                if stat["_previous_time"] == timestamp:
                    stat["duplicate_timestamp_count"] += 1
                elif stat["_previous_time"] is not None and timestamp < stat["_previous_time"]:
                    stat["out_of_order_timestamp_count"] += 1
                if timestamp.minute % 15 or timestamp.second or timestamp.microsecond:
                    stat["off_grid_count"] += 1

                if stat["_active_status"] is None:
                    stat["_active_status"] = status
                    stat["_active_start"] = stamp
                    stat["_active_count"] = 1
                elif status == stat["_active_status"]:
                    stat["_active_count"] += 1
                else:
                    stat["status_periods"].append({
                        "status": stat["_active_status"],
                        "first_timestamp_utc": stat["_active_start"],
                        "last_timestamp_utc": stat["_active_end"],
                        "record_count": stat["_active_count"],
                    })
                    stat["_active_status"] = status
                    stat["_active_start"] = stamp
                    stat["_active_count"] = 1
                stat["_active_end"] = stamp

                previous = stat["_previous_time"]
                if previous is not None:
                    elapsed_minutes = (timestamp - previous).total_seconds() / 60
                    if elapsed_minutes > 90:
                        stat["gap_counts"][">90min"] += 1
                        if elapsed_minutes >= 6 * 60:
                            stat["gap_counts"][">=6h"] += 1
                        if elapsed_minutes >= 24 * 60:
                            stat["gap_counts"][">=24h"] += 1
                        if elapsed_minutes >= 72 * 60:
                            stat["gap_counts"][">=72h"] += 1
                        if elapsed_minutes >= 7 * 24 * 60:
                            stat["gap_counts"][">=7d"] += 1
                        if elapsed_minutes >= args.long_gap_hours * 60:
                            stat["long_gaps"].append({
                                "last_observation_before_gap_utc": previous.isoformat(),
                                "first_observation_after_gap_utc": timestamp.isoformat(),
                                "elapsed_hours": round(elapsed_minutes / 60, 3),
                                "missing_15min_steps": max(0, round(elapsed_minutes / 15) - 1),
                            })
                stat["_previous_time"] = timestamp

    result_codes = {}
    for code, stat in per_code.items():
        if stat["_active_status"] is not None:
            stat["status_periods"].append({
                "status": stat["_active_status"],
                "first_timestamp_utc": stat["_active_start"],
                "last_timestamp_utc": stat["_active_end"],
                "record_count": stat["_active_count"],
            })
        long_gaps = sorted(stat["long_gaps"], key=lambda gap: gap["elapsed_hours"], reverse=True)
        result_codes[code] = {
            "row_count": stat["row_count"],
            "min_time_utc": stat["min_time_utc"],
            "max_time_utc": stat["max_time_utc"],
            "duplicate_timestamp_count": stat["duplicate_timestamp_count"],
            "out_of_order_timestamp_count": stat["out_of_order_timestamp_count"],
            "off_15min_grid_count": stat["off_grid_count"],
            "approval_status_counts": dict(stat["approval_status_counts"]),
            "qualifier_counts": dict(stat["qualifier_counts"]),
            "status_periods": stat["status_periods"],
            "monthly_status_counts": {month: dict(counts) for month, counts in sorted(stat["monthly_status_counts"].items())},
            "natural_gap_counts": dict(stat["gap_counts"]),
            "long_gap_count": len(long_gaps),
            "longest_gaps": long_gaps[:20],
        }

    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "station": audit["station"],
        "window_utc": audit["window_utc"],
        "dataset_scope": None if scope is None else {
            "config": scope["config_path"],
            "grid_start_utc": scope["config"]["grid_start_utc"],
            "grid_end_exclusive_utc": scope["config"]["grid_end_exclusive_utc"],
            "series_filters": {code: sorted(ids) if ids is not None else None for code, ids in scope["series_filters"].items()},
        },
        "chunk_count": audit["chunk_count"],
        "input_record_count": total_rows,
        "long_gap_threshold_hours": args.long_gap_hours,
        "parameters": result_codes,
        "inputs": chunk_inputs,
        "notes": "Descriptive EDA only. No observations were imputed, removed, or relabeled.",
    }
    output_path = root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    concise = {
        "output": str(output_path),
        "input_record_count": total_rows,
        "parameters": {
            code: {
                "status_counts": stat["approval_status_counts"],
                "qualifier_counts": stat["qualifier_counts"],
                "long_gap_count": stat["long_gap_count"],
                "longest_gap_hours": stat["longest_gaps"][0]["elapsed_hours"] if stat["longest_gaps"] else 0,
            }
            for code, stat in result_codes.items()
        },
    }
    print(json.dumps(concise, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
