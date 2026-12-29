#!/usr/bin/env python3
"""Summarize unique blackout intervals and overlap clusters for v2 evaluation."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pilot import parse_timestamp


def summarize(intervals: set[tuple[datetime, datetime]], include_largest: bool = False) -> dict:
    ordered = sorted(intervals)
    clusters = []
    for start, end in ordered:
        if not clusters or start > clusters[-1]["end"]:
            clusters.append({"start": start, "end": end, "interval_count": 1})
        else:
            clusters[-1]["end"] = max(clusters[-1]["end"], end)
            clusters[-1]["interval_count"] += 1
    union_days = 0.0
    output_clusters = []
    for cluster in clusters:
        days = (cluster["end"] - cluster["start"]).total_seconds() / 86400
        union_days += days
        output_clusters.append({
            "start_utc": cluster["start"].isoformat().replace("+00:00", "Z"),
            "end_exclusive_utc": cluster["end"].isoformat().replace("+00:00", "Z"),
            "unique_interval_count": cluster["interval_count"],
            "union_duration_days": round(days, 3),
        })
    result = {
        "unique_blackout_intervals": len(ordered),
        "overlap_clusters": len(clusters),
        "total_union_blackout_days": round(union_days, 3),
        "median_intervals_per_cluster": float(np.median([item["unique_interval_count"] for item in output_clusters])) if output_clusters else 0.0,
    }
    if include_largest:
        result["largest_clusters"] = sorted(output_clusters, key=lambda item: (-item["unique_interval_count"], item["start_utc"]))[:5]
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/processed/masks_v2/manifest.json")
    parser.add_argument("--output", default="data/interim/stations/USGS-01632900/analysis/v2_evaluation_independence.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    manifest = json.loads((root / args.manifest).read_text(encoding="utf-8"))
    split_results = {}

    for split in ("validation", "test"):
        records = []
        file_info = manifest["examples_by_split"][split]
        with (root / file_info["path"]).open(encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
        scenario_groups = defaultdict(set)
        family_groups = defaultdict(set)
        example_counts = defaultdict(int)
        unique_window_starts = defaultdict(set)
        for record in records:
            window_days = int(record["window_days"])
            mask_days = int(record["masked_steps_per_channel"]) // 96
            pattern = record["pattern_id"]
            start = parse_timestamp(record["mask_start_utc"])
            end = parse_timestamp(record["mask_end_exclusive_utc"])
            key = f"{window_days}d/{pattern}/{mask_days}d"
            scenario_groups[key].add((start, end))
            family_groups[f"{window_days}d"].add((start, end))
            example_counts[key] += 1
            unique_window_starts[key].add(record["window_start_utc"])

        split_results[split] = {
            "manifest_example_count": len(records),
            "by_scenario": {
                key: {
                    "manifest_examples": example_counts[key],
                    "unique_window_starts": len(unique_window_starts[key]),
                    **summarize(intervals),
                }
                for key, intervals in sorted(scenario_groups.items())
            },
            "by_window_family": {
                key: summarize(intervals, include_largest=True)
                for key, intervals in sorted(family_groups.items())
            },
        }

    result = {
        "status": "diagnostic",
        "mask_plan_id": manifest["mask_plan_id"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "clustering_rule": "Blackout intervals with overlap or direct adjacency are merged; each distinct start/end pair is counted once regardless of channel pattern.",
        "independence_warning": "Overlap clusters are temporal coverage summaries, not formal statistical independence guarantees.",
        "splits": split_results,
        "source_values_modified": False,
        "model_training_performed": False,
    }
    output_path = root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
