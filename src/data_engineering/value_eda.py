#!/usr/bin/env python3
"""Summarize approved, unqualified sensor values by channel, season, and year."""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from pilot import PARAMETERS, parse_timestamp
from dataset_scope import load_dataset_scope, row_in_scope


def quantile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def describe(values: list[float]) -> dict:
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "min": min(values),
        "p01": quantile(values, 0.01),
        "p05": quantile(values, 0.05),
        "p25": quantile(values, 0.25),
        "median": statistics.median(values),
        "mean": statistics.fmean(values),
        "std_population": statistics.pstdev(values),
        "p75": quantile(values, 0.75),
        "p95": quantile(values, 0.95),
        "p99": quantile(values, 0.99),
        "max": max(values),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", default="data/interim/stations/USGS-01632900/analysis/archive_boundary_audit.json")
    parser.add_argument("--output", default="data/interim/stations/USGS-01632900/analysis/value_eda.json")
    parser.add_argument("--dataset-config", help="Optional station dataset config that limits EDA to its grid and source series.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    audit = json.loads((root / args.audit).read_text(encoding="utf-8"))
    if audit.get("status") != "passed":
        parser.error("Archive boundary audit must pass before value EDA")
    scope = load_dataset_scope(root, args.dataset_config)

    values = {code: [] for code in PARAMETERS}
    groups = {code: {"season": defaultdict(list), "year": defaultdict(list)} for code in PARAMETERS}
    qualified_counts = defaultdict(int)
    qualified_values = defaultdict(list)
    negative_counts = defaultdict(int)
    negative_value_counts = {code: defaultdict(int) for code in PARAMETERS}
    extrema = {code: {"low": [], "high": []} for code in PARAMETERS}
    for chunk in audit["chunks"]:
        manifest = json.loads(Path(chunk["manifest"]).read_text(encoding="utf-8"))
        csv_path = root / manifest["derived_outputs"]["normalized_long_csv"]
        with csv_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                code = row["parameter_code"]
                if code not in values or not row["value"] or not row_in_scope(row, code, scope):
                    continue
                value = float(row["value"])
                qualifier = row["qualifier"] or "(none)"
                if row["approval_status"] != "Approved" or qualifier != "(none)":
                    qualified_counts[(code, row["approval_status"] or "(missing)", qualifier)] += 1
                    qualified_values[(code, qualifier)].append(value)
                    continue
                timestamp = parse_timestamp(row["time_utc"])
                values[code].append(value)
                if value < 0:
                    negative_counts[code] += 1
                    negative_value_counts[code][str(value)] += 1
                month = timestamp.month
                season = "winter" if month in (12, 1, 2) else "spring" if month in (3, 4, 5) else "summer" if month in (6, 7, 8) else "autumn"
                groups[code]["season"][season].append(value)
                groups[code]["year"][str(timestamp.year)].append(value)
                low_heap = extrema[code]["low"]
                high_heap = extrema[code]["high"]
                low_item = (-value, row["time_utc"])
                high_item = (value, row["time_utc"])
                if len(low_heap) < 10:
                    heapq.heappush(low_heap, low_item)
                elif value < -low_heap[0][0]:
                    heapq.heapreplace(low_heap, low_item)
                if len(high_heap) < 10:
                    heapq.heappush(high_heap, high_item)
                elif value > high_heap[0][0]:
                    heapq.heapreplace(high_heap, high_item)

    result = {"created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "station": audit["station"], "window_utc": audit["window_utc"], "dataset_scope": None if scope is None else {"config": scope["config_path"], "grid_start_utc": scope["config"]["grid_start_utc"], "grid_end_exclusive_utc": scope["config"]["grid_end_exclusive_utc"], "series_filters": {code: sorted(ids) if ids is not None else None for code, ids in scope["series_filters"].items()}}, "selection": "approval_status=Approved and qualifier=(none)", "parameters": {}}
    for code in PARAMETERS:
        low = [{"time_utc": timestamp, "value": -negative_value} for negative_value, timestamp in sorted(extrema[code]["low"], reverse=True)]
        high = [{"time_utc": timestamp, "value": value} for value, timestamp in sorted(extrema[code]["high"], reverse=True)]
        result["parameters"][code] = {
            "unit": audit["units_by_parameter"][code][0],
            "overall": describe(values[code]),
            "negative_value_observations": {
                "count": negative_counts[code],
                "fraction_of_selected_values": negative_counts[code] / len(values[code]) if values[code] else 0.0,
                "counts_by_value": dict(sorted(negative_value_counts[code].items(), key=lambda item: float(item[0]))),
                "interpretation": "Observed values retained as reported; negative values are review candidates, not automatically removed or clipped.",
            },
            "seasonal": {season: describe(group) for season, group in groups[code]["season"].items()},
            "annual": {year: describe(group) for year, group in sorted(groups[code]["year"].items())},
            "lowest_ten_observed_values": low,
            "highest_ten_observed_values": high,
            "flagged_observation_counts": {f"{status} | {qualifier}": count for (pcode, status, qualifier), count in qualified_counts.items() if pcode == code},
            "flagged_value_summaries": {qualifier: describe(group) for (pcode, qualifier), group in qualified_values.items() if pcode == code},
        }
    result["notes"] = "Extremes are observed-value candidates for review, not automatic outliers. No values were removed or transformed."
    output_path = root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output_path), "parameters": {code: {"count": item["overall"]["count"], "min": item["overall"]["min"], "median": item["overall"]["median"], "max": item["overall"]["max"]} for code, item in result["parameters"].items()}}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
