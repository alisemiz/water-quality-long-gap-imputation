#!/usr/bin/env python3
"""Measure all-channel observed and Approved coverage on the 15-minute grid."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from pilot import PARAMETERS, parse_timestamp


def window_counts(runs: list[int], hours: int, step_minutes: int) -> dict:
    length = hours * 60 // step_minutes
    day_stride = 24 * 60 // step_minutes
    return {
        "overlapping_windows_stride_1": sum(max(0, run - length + 1) for run in runs),
        "windows_stride_1_day": sum(max(0, (run - length) // day_stride + 1) for run in runs),
        "non_overlapping_windows": sum(run // length for run in runs),
    }


def run_lengths(mask: bytearray, expected: int) -> list[int]:
    runs: list[int] = []
    current = 0
    for index in range(expected):
        if mask[index]:
            current += 1
        elif current:
            runs.append(current)
            current = 0
    if current:
        runs.append(current)
    return runs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", default="data/interim/stations/USGS-01632900/analysis/archive_boundary_audit.json")
    parser.add_argument("--output", default="data/interim/stations/USGS-01632900/analysis/aligned_coverage_eda.json")
    parser.add_argument("--interval-minutes", type=int, default=15)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    audit = json.loads((root / args.audit).read_text(encoding="utf-8"))
    if audit.get("status") != "passed":
        parser.error("Archive boundary audit must pass before aligned coverage EDA")
    if args.interval_minutes <= 0:
        parser.error("--interval-minutes must be positive")

    start = parse_timestamp(audit["window_utc"]["start"])
    end = parse_timestamp(audit["window_utc"]["end"])
    interval_seconds = args.interval_minutes * 60
    expected = int((end - start).total_seconds() // interval_seconds) + 1
    observed_mask = bytearray(expected)
    approved_mask = bytearray(expected)
    bit_by_code = {code: 1 << index for index, code in enumerate(PARAMETERS)}
    per_parameter = {code: Counter() for code in PARAMETERS}
    out_of_grid: Counter[str] = Counter()

    for chunk in audit["chunks"]:
        manifest_path = Path(chunk["manifest"])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        csv_path = root / manifest["derived_outputs"]["normalized_long_csv"]
        with csv_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                code = row["parameter_code"]
                if code not in bit_by_code or not row["time_utc"]:
                    continue
                timestamp = parse_timestamp(row["time_utc"])
                offset = (timestamp - start).total_seconds()
                if offset < 0 or offset % interval_seconds:
                    out_of_grid[code] += 1
                    continue
                index = int(offset // interval_seconds)
                if index >= expected:
                    out_of_grid[code] += 1
                    continue
                bit = bit_by_code[code]
                observed_mask[index] |= bit
                per_parameter[code]["observed"] += 1
                if row["approval_status"] == "Approved":
                    approved_mask[index] |= bit
                    per_parameter[code]["approved"] += 1
                elif row["approval_status"] == "Provisional":
                    per_parameter[code]["provisional"] += 1
                else:
                    per_parameter[code][row["approval_status"] or "(missing)"] += 1

    all_channels_bitmask = (1 << len(PARAMETERS)) - 1
    complete = bytearray(1 if mask == all_channels_bitmask else 0 for mask in observed_mask)
    approved_complete = bytearray(1 if mask == all_channels_bitmask else 0 for mask in approved_mask)
    complete_runs = run_lengths(complete, expected)
    approved_runs = run_lengths(approved_complete, expected)
    monthly = {}
    for index in range(expected):
        timestamp = start + timedelta(seconds=index * interval_seconds)
        month = timestamp.strftime("%Y-%m")
        bucket = monthly.setdefault(month, {"expected_grid_steps": 0, "all_five_observed": 0, "all_five_approved": 0})
        bucket["expected_grid_steps"] += 1
        if complete[index]:
            bucket["all_five_observed"] += 1
        if approved_complete[index]:
            bucket["all_five_approved"] += 1

    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "station": audit["station"],
        "window_utc": audit["window_utc"],
        "reference_interval_minutes": args.interval_minutes,
        "expected_grid_steps": expected,
        "all_five_observed_steps": sum(complete),
        "all_five_observed_fraction": sum(complete) / expected,
        "all_five_approved_steps": sum(approved_complete),
        "all_five_approved_fraction": sum(approved_complete) / expected,
        "all_five_observed_longest_run_steps": max(complete_runs, default=0),
        "all_five_approved_longest_run_steps": max(approved_runs, default=0),
        "all_five_observed_complete_windows": {
            f"{hours}_hours": window_counts(complete_runs, hours, args.interval_minutes)
            for hours in (24, 72, 168, 720)
        },
        "all_five_approved_complete_windows": {
            f"{hours}_hours": window_counts(approved_runs, hours, args.interval_minutes)
            for hours in (24, 72, 168, 720)
        },
        "per_parameter_counts": {code: dict(counts) for code, counts in per_parameter.items()},
        "off_grid_observations": dict(out_of_grid),
        "monthly_coverage": monthly,
        "notes": "Diagnostic only. No values were imputed, removed, or changed; masks are not generated here.",
    }
    output_path = root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(output_path),
        "expected_grid_steps": expected,
        "all_five_observed_steps": result["all_five_observed_steps"],
        "all_five_observed_fraction": result["all_five_observed_fraction"],
        "all_five_approved_steps": result["all_five_approved_steps"],
        "all_five_approved_fraction": result["all_five_approved_fraction"],
        "longest_approved_run_steps": result["all_five_approved_longest_run_steps"],
        "approved_windows": result["all_five_approved_complete_windows"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
