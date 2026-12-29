#!/usr/bin/env python3
"""Offline coverage and complete-window EDA for one normalized archive chunk."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from pilot import PARAMETERS, parse_timestamp


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Path to the completed raw archive manifest")
    parser.add_argument("--interval-minutes", type=int, default=15, help="Reference grid from pilot EDA")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        parser.error("Archive manifest must have status=complete")
    outputs = manifest.get("derived_outputs", {})
    csv_path = root / outputs["normalized_long_csv"]
    start = parse_timestamp(manifest["requested_window_utc"]["start"])
    end = parse_timestamp(manifest["requested_window_utc"]["end"])
    interval_seconds = args.interval_minutes * 60
    if interval_seconds <= 0:
        parser.error("--interval-minutes must be positive")

    observed = {code: set() for code in PARAMETERS}
    statuses = {code: Counter() for code in PARAMETERS}
    qualifiers = {code: Counter() for code in PARAMETERS}
    off_grid = Counter()
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            code = row["parameter_code"]
            if code not in observed or not row["time_utc"]:
                continue
            timestamp = parse_timestamp(row["time_utc"])
            observed[code].add(timestamp)
            statuses[code][row["approval_status"] or "(missing)"] += 1
            qualifiers[code][row["qualifier"] or "(none)"] += 1
            offset = (timestamp - start).total_seconds()
            if offset < 0 or offset % interval_seconds != 0:
                off_grid[code] += 1

    step_count = int((end - start).total_seconds() // interval_seconds) + 1
    expected = [start + timedelta(seconds=index * interval_seconds) for index in range(step_count)]
    expected_set = set(expected)
    observed_on_grid = {code: observed[code].intersection(expected_set) for code in PARAMETERS}
    exact_common = set.intersection(*(observed[code] for code in PARAMETERS))
    exact_union = set.union(*(observed[code] for code in PARAMETERS))
    full_runs: list[int] = []
    current_run = 0
    for timestamp in expected:
        if all(timestamp in observed_on_grid[code] for code in PARAMETERS):
            current_run += 1
        elif current_run:
            full_runs.append(current_run)
            current_run = 0
    if current_run:
        full_runs.append(current_run)

    contiguous_windows = {}
    day_stride_steps = int(24 * 60 / args.interval_minutes)
    for hours in (24, 72, 168, 720):
        length = int(hours * 60 / args.interval_minutes)
        contiguous_windows[f"{hours}_hours"] = {
            "overlapping_windows_stride_1": sum(max(0, run - length + 1) for run in full_runs),
            "windows_stride_1_day": sum(max(0, (run - length) // day_stride_steps + 1) for run in full_runs),
            "non_overlapping_windows": sum(run // length for run in full_runs),
        }

    result = {
        "station": manifest["station"],
        "archive_window_utc": manifest["requested_window_utc"],
        "reference_interval_minutes": args.interval_minutes,
        "expected_grid_timestamps": step_count,
        "per_parameter": {
            code: {
                "unique_observed_timestamps": len(observed[code]),
                "observed_on_reference_grid": len(observed_on_grid[code]),
                "missing_expected_grid_steps": step_count - len(observed_on_grid[code]),
                "coverage_fraction": len(observed_on_grid[code]) / step_count if step_count else 0,
                "off_grid_observation_count": off_grid[code],
                "approval_status_counts": statuses[code],
                "qualifier_counts": qualifiers[code],
            }
            for code in PARAMETERS
        },
        "exact_five_channel_common_timestamps": len(exact_common),
        "union_timestamps": len(exact_union),
        "five_channel_fraction_of_expected_grid": len(exact_common) / step_count if step_count else 0,
        "five_channel_fraction_of_observed_union": len(exact_common) / len(exact_union) if exact_union else 0,
        "longest_contiguous_five_channel_run_steps": max(full_runs, default=0),
        "longest_contiguous_five_channel_run_hours": max(full_runs, default=0) * args.interval_minutes / 60,
        "complete_window_counts": contiguous_windows,
        "notes": "Coverage/window calculations are diagnostic only. Raw timestamps and natural missing steps are not altered or imputed.",
    }
    out_path = Path(outputs["summary_csv"]).parent / f"{Path(outputs['normalized_long_csv']).stem}_training_eda.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(out_path), "expected_grid_timestamps": step_count, "five_channel_fraction_of_expected_grid": result["five_channel_fraction_of_expected_grid"], "longest_complete_run_hours": result["longest_contiguous_five_channel_run_hours"], "complete_windows": contiguous_windows}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
