#!/usr/bin/env python3
"""Inspect cross-channel context around selected extremes and natural outages."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path

from pilot import PARAMETERS, parse_timestamp


EXTREMES = {
    "temperature_peak_2026": "2026-07-04T00:45:00Z",
    "conductance_peak_2026": "2026-02-11T09:45:00Z",
    "dissolved_oxygen_peak_2018": "2018-01-07T18:15:00Z",
    "ph_peak_2018": "2018-04-06T22:00:00Z",
    "turbidity_peak_2025": "2025-07-17T03:30:00Z",
    "turbidity_peak_2025_07_02": "2025-07-02T01:00:00Z",
}

GAPS = {
    "conductance_gap_2024_jan": ("2024-01-03T16:15:00Z", "2024-01-17T17:15:00Z"),
    "turbidity_gap_2025_nov": ("2025-11-01T17:15:00Z", "2025-11-18T16:30:00Z"),
    "common_gap_2018_jan": ("2018-01-09T16:15:00Z", "2018-01-13T17:00:00Z"),
    "turbidity_gap_2024_aug": ("2024-08-11T05:00:00Z", "2024-08-20T18:15:00Z"),
    "turbidity_gap_2025_sep": ("2025-09-11T01:00:00Z", "2025-09-17T15:45:00Z"),
}


def describe(rows: list[dict]) -> dict:
    values = [row["value"] for row in rows]
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "first_timestamp_utc": rows[0]["time_utc"],
        "last_timestamp_utc": rows[-1]["time_utc"],
        "min": min(values),
        "median": statistics.median(values),
        "max": max(values),
        "approval_status_counts": dict(Counter(row["approval_status"] for row in rows)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", default="data/interim/stations/USGS-01632900/analysis/archive_boundary_audit.json")
    parser.add_argument("--output", default="data/interim/stations/USGS-01632900/analysis/event_context_eda.json")
    parser.add_argument("--context-hours", type=float, default=6)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    audit = json.loads((root / args.audit).read_text(encoding="utf-8"))
    if audit.get("status") != "passed":
        parser.error("Archive boundary audit must pass first")

    extreme_times = {name: parse_timestamp(value) for name, value in EXTREMES.items()}
    gap_times = {name: (parse_timestamp(pair[0]), parse_timestamp(pair[1])) for name, pair in GAPS.items()}
    hours = timedelta(hours=args.context_hours)
    event_rows = {name: defaultdict(list) for name in EXTREMES}
    gap_rows = {name: {"before": defaultdict(list), "after": defaultdict(list)} for name in GAPS}
    exact_rows = {name: defaultdict(list) for name in EXTREMES}

    for chunk in audit["chunks"]:
        manifest = json.loads(Path(chunk["manifest"]).read_text(encoding="utf-8"))
        csv_path = root / manifest["derived_outputs"]["normalized_long_csv"]
        with csv_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                code = row["parameter_code"]
                if code not in PARAMETERS or not row["value"]:
                    continue
                stamp = parse_timestamp(row["time_utc"])
                item = {"time_utc": stamp.isoformat(), "value": float(row["value"]), "approval_status": row["approval_status"], "qualifier": row["qualifier"]}
                for name, event_time in extreme_times.items():
                    if abs((stamp - event_time).total_seconds()) <= hours.total_seconds():
                        event_rows[name][code].append(item)
                    if stamp == event_time:
                        exact_rows[name][code].append(item)
                for name, (last_before, first_after) in gap_times.items():
                    if last_before - hours <= stamp <= last_before:
                        gap_rows[name]["before"][code].append(item)
                    if first_after <= stamp <= first_after + hours:
                        gap_rows[name]["after"][code].append(item)

    result = {
        "station": audit["station"],
        "context_hours": args.context_hours,
        "extremes": {},
        "natural_gaps": {},
        "notes": "Context summaries are descriptive; no event is labeled as sensor failure or removed as an outlier.",
    }
    for name, event_time in extreme_times.items():
        result["extremes"][name] = {
            "center_time_utc": event_time.isoformat(),
            "exact_timestamp_by_parameter": {code: exact_rows[name][code] for code in PARAMETERS},
            "six_hour_context_by_parameter": {code: describe(sorted(event_rows[name][code], key=lambda row: row["time_utc"])) for code in PARAMETERS},
        }
    for name, (last_before, first_after) in gap_times.items():
        result["natural_gaps"][name] = {
            "last_observation_before_utc": last_before.isoformat(),
            "first_observation_after_utc": first_after.isoformat(),
            "elapsed_hours": (first_after - last_before).total_seconds() / 3600,
            "before_context_by_parameter": {code: describe(sorted(gap_rows[name]["before"][code], key=lambda row: row["time_utc"])) for code in PARAMETERS},
            "after_context_by_parameter": {code: describe(sorted(gap_rows[name]["after"][code], key=lambda row: row["time_utc"])) for code in PARAMETERS},
        }
    output_path = root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output_path), "extreme_events": len(EXTREMES), "natural_gaps": len(GAPS)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
