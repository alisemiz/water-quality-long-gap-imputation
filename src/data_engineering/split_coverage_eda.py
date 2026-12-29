#!/usr/bin/env python3
"""Compare chronological split candidates by fully observed Approved windows."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from pilot import PARAMETERS, parse_timestamp

STEP_MINUTES = 15
WINDOW_STEPS = 7 * 24 * 60 // STEP_MINUTES
DAY_STEPS = 24 * 60 // STEP_MINUTES
WINDOW_DAYS = (1, 3, 7, 14, 30)


def runs_in_range(mask: bytearray, start: int, end: int) -> list[int]:
    runs = []
    current = 0
    for index in range(start, end):
        if mask[index]:
            current += 1
        elif current:
            runs.append(current)
            current = 0
    if current:
        runs.append(current)
    return runs


def window_summary(mask: bytearray, start: int, end: int) -> dict:
    runs = runs_in_range(mask, start, end)
    return {
        "approved_complete_steps": sum(runs),
        "longest_contiguous_run_steps": max(runs, default=0),
        "complete_windows_by_length": {
            f"{days}_days": {
                "windows_stride_15min": sum(max(0, run - days * DAY_STEPS + 1) for run in runs),
                "windows_stride_1day": sum(max(0, (run - days * DAY_STEPS) // DAY_STEPS + 1) for run in runs),
                "non_overlapping_windows": sum(run // (days * DAY_STEPS) for run in runs),
            }
            for days in WINDOW_DAYS
        },
        "seven_day_windows_stride_15min": sum(max(0, run - WINDOW_STEPS + 1) for run in runs),
        "seven_day_windows_stride_1day": sum(max(0, (run - WINDOW_STEPS) // DAY_STEPS + 1) for run in runs),
        "seven_day_non_overlapping_windows": sum(run // WINDOW_STEPS for run in runs),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", default="data/interim/stations/USGS-01632900/analysis/archive_boundary_audit.json")
    parser.add_argument("--output", default="data/interim/stations/USGS-01632900/analysis/split_coverage_eda.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    audit = json.loads((root / args.audit).read_text(encoding="utf-8"))
    if audit.get("status") != "passed":
        parser.error("Archive boundary audit must pass before split EDA")
    start = parse_timestamp(audit["window_utc"]["start"])
    end = parse_timestamp(audit["window_utc"]["end"])
    step_seconds = STEP_MINUTES * 60
    total_steps = int((end - start).total_seconds() // step_seconds) + 1
    approved_masks = bytearray(total_steps)
    channel_bits = {code: 1 << index for index, code in enumerate(PARAMETERS)}

    for chunk in audit["chunks"]:
        manifest = json.loads(Path(chunk["manifest"]).read_text(encoding="utf-8"))
        csv_path = root / manifest["derived_outputs"]["normalized_long_csv"]
        with csv_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                code = row["parameter_code"]
                if code not in channel_bits or row["approval_status"] != "Approved":
                    continue
                stamp = parse_timestamp(row["time_utc"])
                offset = (stamp - start).total_seconds()
                if offset < 0 or offset % step_seconds:
                    continue
                index = int(offset // step_seconds)
                if index < total_steps:
                    approved_masks[index] |= channel_bits[code]
    full_mask = (1 << len(PARAMETERS)) - 1
    complete = bytearray(1 if value == full_mask else 0 for value in approved_masks)
    approved_indices = [index for index, value in enumerate(complete) if value]
    if not approved_indices:
        raise ValueError("No fully Approved grid steps found")
    approved_end = approved_indices[-1] + 1

    frac_a = int(approved_end * 0.70)
    frac_b = int(approved_end * 0.85)
    calendar_a = int((parse_timestamp("2023-01-01T00:00:00Z") - start).total_seconds() // step_seconds)
    calendar_b = int((parse_timestamp("2025-01-01T00:00:00Z") - start).total_seconds() // step_seconds)
    scenarios = {
        "chronological_70_15_15": [
            ("train", 0, frac_a), ("validation", frac_a, frac_b), ("test", frac_b, approved_end),
        ],
        "calendar_years_train_2017_2022_val_2023_2024_test_2025_to_approved_end": [
            ("train", 0, calendar_a), ("validation", calendar_a, calendar_b), ("test", calendar_b, approved_end),
        ],
    }
    output_scenarios = {}
    for name, partitions in scenarios.items():
        output_scenarios[name] = {}
        for part_name, part_start, part_end in partitions:
            part_start = max(0, min(total_steps, part_start))
            part_end = max(part_start, min(approved_end, part_end))
            part = window_summary(complete, part_start, part_end)
            part["start_utc"] = (start + timedelta(seconds=part_start * step_seconds)).isoformat()
            part["end_exclusive_utc"] = (start + timedelta(seconds=part_end * step_seconds)).isoformat()
            part["calendar_days"] = (part_end - part_start) / DAY_STEPS
            output_scenarios[name][part_name] = part

    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "station": audit["station"],
        "reference_interval_minutes": STEP_MINUTES,
        "approved_fully_observed_last_step_utc": (start + timedelta(seconds=approved_end * step_seconds) - timedelta(seconds=step_seconds)).isoformat(),
        "split_method": "Candidate windows must be fully Approved and entirely inside one partition. Windows crossing a partition boundary are excluded.",
        "scenarios": output_scenarios,
        "notes": "Counts are diagnostics. A window may overlap another window within its partition; no synthetic masks are generated.",
    }
    output_path = root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
