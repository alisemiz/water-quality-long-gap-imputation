#!/usr/bin/env python3
"""Summarize exact joint channel-unavailability patterns for selected splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import timedelta, timezone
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
    parser.add_argument("--dataset-manifest", required=True)
    parser.add_argument("--splits", default="train")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    manifest_path = root / args.dataset_manifest
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config_path = root / manifest["config"]
    config = json.loads(config_path.read_text(encoding="utf-8"))
    csv_path = root / manifest["output_csv"]
    selected_splits = {item.strip() for item in args.splits.split(",") if item.strip()}
    if not selected_splits:
        parser.error("At least one split must be selected")

    codes = list(config["channels"])
    step = timedelta(minutes=int(config["reference_interval_minutes"]))
    station = manifest["station_id"]
    stats: dict[tuple[str, tuple[str, ...]], dict] = {}
    events: list[dict] = []
    active: dict | None = None
    selected_rows = 0

    def close_episode(end_exclusive, right_censored: bool) -> None:
        nonlocal active
        if active is None:
            return
        duration_steps = active["steps"]
        duration_minutes = duration_steps * int(step.total_seconds() // 60)
        event = {
            "station_id": station,
            "split": active["split"],
            "pattern_id": "+".join(active["channels"]),
            "channels_unavailable": ";".join(active["channels"]),
            "start_utc": active["start"].isoformat(timespec="seconds").replace("+00:00", "Z"),
            "end_exclusive_utc": end_exclusive.isoformat(timespec="seconds").replace("+00:00", "Z"),
            "duration_steps": duration_steps,
            "duration_minutes": duration_minutes,
            "duration_hours": duration_minutes / 60,
            "left_censored": active["left_censored"],
            "right_censored": right_censored,
        }
        events.append(event)
        key = (active["split"], tuple(active["channels"]))
        summary = stats.setdefault(key, {
            "episode_count": 0,
            "total_unavailable_steps": 0,
            "total_unavailable_hours": 0.0,
            "duration_steps": [],
            "left_censored_episode_count": 0,
            "right_censored_episode_count": 0,
            "cause_step_counts": Counter(),
        })
        summary["episode_count"] += 1
        summary["total_unavailable_steps"] += duration_steps
        summary["total_unavailable_hours"] += duration_minutes / 60
        summary["duration_steps"].append(duration_steps)
        summary["left_censored_episode_count"] += int(active["left_censored"])
        summary["right_censored_episode_count"] += int(right_censored)
        for cause, count in active["causes"].items():
            summary["cause_step_counts"][cause] += count
        active = None

    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            split = row["split"]
            timestamp = parse_timestamp(row["timestamp_utc"])
            if split not in selected_splits:
                close_episode(timestamp, right_censored=True)
                continue
            selected_rows += 1
            unavailable = tuple(code for code in codes if row[f"{code}_target_mask"] != "1")
            if not unavailable:
                close_episode(timestamp, right_censored=False)
                continue

            causes = Counter()
            for code in unavailable:
                cause = "natural_missing" if row[f"{code}_observed"] != "1" else "quality_excluded"
                causes[f"{cause}:{code}"] += 1

            if active and active["split"] == split and active["channels"] == unavailable:
                active["steps"] += 1
                active["causes"].update(causes)
            else:
                close_episode(timestamp, right_censored=False)
                active = {
                    "split": split,
                    "channels": unavailable,
                    "start": timestamp,
                    "steps": 1,
                    "causes": causes,
                    "left_censored": selected_rows == 1,
                }
        if active:
            last_timestamp = parse_timestamp(row["timestamp_utc"])
            close_episode(last_timestamp + step, right_censored=True)

    patterns = {}
    for (split, channels), summary in sorted(stats.items()):
        pattern_id = "+".join(channels)
        item = dict(summary)
        values = sorted(item.pop("duration_steps"))
        item["min_episode_steps"] = values[0] if values else None
        item["median_episode_steps"] = values[len(values) // 2] if values else None
        item["max_episode_steps"] = values[-1] if values else None
        item["cause_step_counts"] = dict(sorted(item["cause_step_counts"].items()))
        patterns.setdefault(split, {})[pattern_id] = {
            "channels_unavailable": list(channels),
            **item,
        }

    output_path = root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    event_path = output_path.with_name(output_path.stem + "_events.csv")
    event_fields = [
        "station_id", "split", "pattern_id", "channels_unavailable", "start_utc",
        "end_exclusive_utc", "duration_steps", "duration_minutes", "duration_hours",
        "left_censored", "right_censored",
    ]
    with event_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=event_fields)
        writer.writeheader()
        writer.writerows(events)

    result = {
        "analysis_id": "joint_gap_eda_v1",
        "created_at_utc": __import__("datetime").datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "station_id": station,
        "dataset_id": manifest["dataset_id"],
        "dataset_manifest": str(manifest_path.relative_to(root)),
        "dataset_csv": str(csv_path.relative_to(root)),
        "dataset_csv_sha256": sha256(csv_path),
        "selected_splits": sorted(selected_splits),
        "selected_row_count": selected_rows,
        "reference_interval_minutes": int(config["reference_interval_minutes"]),
        "channel_order": codes,
        "joint_unavailability_patterns": patterns,
        "event_file": str(event_path.relative_to(root)),
        "notes": [
            "Each episode is a contiguous run with the exact same set of target-ineligible channels.",
            "Per-channel cause step counts distinguish absent source observations from observed but quality-excluded records.",
            "Natural target-unavailable spans are descriptive context, not labeled ground truth for imputation.",
            "No interpolation, imputation, smoothing, clipping, or row removal is performed.",
        ],
    }
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "complete",
        "station_id": station,
        "selected_rows": selected_rows,
        "pattern_count": sum(len(value) for value in patterns.values()),
        "episode_count": len(events),
        "output": str(output_path.relative_to(root)),
        "event_file": str(event_path.relative_to(root)),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
