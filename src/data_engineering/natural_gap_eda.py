#!/usr/bin/env python3
"""Describe contiguous natural target-unavailability episodes without imputing data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import timedelta, timezone
from pathlib import Path

from pilot import parse_timestamp


GAP_BUCKETS_HOURS = [
    (1, "up_to_1h"),
    (6, "1h_to_6h"),
    (24, "6h_to_24h"),
    (72, "1d_to_3d"),
    (168, "3d_to_7d"),
    (336, "7d_to_14d"),
    (720, "14d_to_30d"),
    (math.inf, "over_30d"),
]


def percentile(values: list[int], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    # Nearest-rank percentile, reported as a step count (no interpolation across episodes).
    rank = max(1, math.ceil(p * len(ordered)))
    return float(ordered[rank - 1])


def iso_utc(value) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def gap_event(station: str, code: str, kind: str, start, steps: int, step_minutes: int, split: str) -> dict:
    hours = steps * step_minutes / 60
    bucket = next(name for bound, name in GAP_BUCKETS_HOURS if hours <= bound)
    return {
        "station_id": station,
        "parameter_code": code,
        "gap_type": kind,
        "split": split,
        "start_utc": iso_utc(start),
        "end_exclusive_utc": iso_utc(start + timedelta(minutes=steps * step_minutes)),
        "duration_steps": steps,
        "duration_minutes": steps * step_minutes,
        "duration_hours": hours,
        "duration_bucket": bucket,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-manifest", default="data/processed/smith_creek_15min_v1.manifest.json")
    parser.add_argument("--splits", default="train,validation", help="Comma-separated splits used for descriptive EDA; default excludes test")
    parser.add_argument("--output", help="Optional output JSON path; defaults beside the station analysis artifacts")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    dataset_manifest_path = root / args.dataset_manifest
    manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    config_path = root / manifest["config"]
    config = json.loads(config_path.read_text(encoding="utf-8"))
    data_path = root / manifest["output_csv"]
    selected_splits = {split.strip() for split in args.splits.split(",") if split.strip()}
    if not selected_splits:
        parser.error("At least one split must be selected")

    codes = list(config["channels"])
    step_minutes = int(config["reference_interval_minutes"])
    station = manifest["station_id"]
    digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
    summaries: dict[str, dict] = {}
    event_rows: list[dict] = []
    event_buckets: defaultdict = defaultdict(Counter)
    duration_steps: defaultdict = defaultdict(list)
    per_channel = {
        code: {
            "rows": 0,
            "source_observed": 0,
            "target_eligible": 0,
            "natural_missing_steps": 0,
            "quality_excluded_steps": 0,
        }
        for code in codes
    }
    active = {
        code: {
            "combined": None,
            "cause": None,
        }
        for code in codes
    }

    def close_gap(code: str, kind: str, state: dict, at_index: int, at_time, split: str) -> None:
        current = state[kind]
        if current is None:
            return
        event = gap_event(station, code, current["type"], current["start"], at_index - current["index"], step_minutes, current["split"])
        # The close timestamp is the first target-eligible slot (or selected-split boundary).
        event["end_exclusive_utc"] = iso_utc(at_time)
        event["duration_steps"] = at_index - current["index"]
        event["duration_minutes"] = event["duration_steps"] * step_minutes
        event["duration_hours"] = event["duration_minutes"] / 60
        event["duration_bucket"] = next(name for bound, name in GAP_BUCKETS_HOURS if event["duration_hours"] <= bound)
        # Counters were provisionally incremented by gap_event; correct in case the run was
        # clipped at a split edge, where at_index is still the true number of observed steps.
        event_buckets[(code, current["type"], current["split"])][event["duration_bucket"]] += 1
        duration_steps[(code, current["type"], current["split"])].append(event["duration_steps"])
        event_rows.append(event)
        state[kind] = None

    with data_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row_index, row in enumerate(reader):
            split = row["split"]
            if split not in selected_splits:
                for code in codes:
                    state = active[code]
                    # Close any episode at an excluded split boundary; excluded rows do not
                    # contribute to the selected-split EDA distribution.
                    previous_start = state["combined"]
                    if previous_start is not None:
                        close_gap(code, "combined", state, row_index, parse_timestamp(row["timestamp_utc"]), previous_start["split"])
                    cause_start = state["cause"]
                    if cause_start is not None:
                        close_gap(code, "cause", state, row_index, parse_timestamp(row["timestamp_utc"]), cause_start["split"])
                continue

            timestamp = parse_timestamp(row["timestamp_utc"])
            for code in codes:
                state = active[code]
                for kind in ("combined", "cause"):
                    current = state[kind]
                    if current is not None and current["split"] != split:
                        close_gap(code, kind, state, row_index, timestamp, current["split"])
                observed = row[f"{code}_observed"] == "1"
                eligible = row[f"{code}_target_mask"] == "1"
                counts = per_channel[code]
                counts["rows"] += 1
                counts["source_observed"] += int(observed)
                counts["target_eligible"] += int(eligible)
                if not observed:
                    counts["natural_missing_steps"] += 1
                elif not eligible:
                    counts["quality_excluded_steps"] += 1

                cause_type = "natural_missing" if not observed else "quality_excluded" if not eligible else None
                combined = state["combined"]
                if not eligible and combined is None:
                    state["combined"] = {"type": "target_unavailable", "start": timestamp, "index": row_index, "split": split}
                elif eligible and combined is not None:
                    close_gap(code, "combined", state, row_index, timestamp, split)

                cause = state["cause"]
                if cause_type is None:
                    if cause is not None:
                        close_gap(code, "cause", state, row_index, timestamp, split)
                elif cause is None:
                    state["cause"] = {"type": cause_type, "start": timestamp, "index": row_index, "split": split}
                elif cause["type"] != cause_type:
                    close_gap(code, "cause", state, row_index, timestamp, split)
                    state["cause"] = {"type": cause_type, "start": timestamp, "index": row_index, "split": split}

    # Close episodes that remain unavailable at end-of-file. The processed table's final time
    # is a true endpoint for the dataset but a censored endpoint for gap-duration summaries.
    final_time = parse_timestamp(config["grid_end_exclusive_utc"])
    for code in codes:
        state = active[code]
        for kind in ("combined", "cause"):
            if state[kind] is not None:
                current = state[kind]
                event = gap_event(station, code, current["type"], current["start"], 0, step_minutes, current["split"])
                event["end_exclusive_utc"] = iso_utc(final_time)
                # Censored runs are kept in the event file but excluded from duration quantiles.
                event["duration_steps"] = None
                event["duration_minutes"] = None
                event["duration_hours"] = None
                event["duration_bucket"] = "right_censored_at_dataset_end"
                event_rows.append(event)
                state[kind] = None

    # Recompute summaries from uncensored event rows; avoid counting censored endpoint gaps.
    for code in codes:
        summaries[code] = {
            **per_channel[code],
            "target_unavailable_fraction": (
                (per_channel[code]["rows"] - per_channel[code]["target_eligible"]) / per_channel[code]["rows"]
                if per_channel[code]["rows"] else None
            ),
            "gap_types": {},
        }
        for kind in ("target_unavailable", "natural_missing", "quality_excluded"):
            splits = {}
            for split in sorted(selected_splits):
                values = duration_steps.get((code, kind, split), [])
                bucket_counts = event_buckets.get((code, kind, split), Counter())
                if values or bucket_counts:
                    splits[split] = {
                        "event_count": len(values),
                        "total_steps": sum(values),
                        "duration_minutes_quantiles": {
                            "p25": percentile(values, 0.25) * step_minutes if values else None,
                            "p50": percentile(values, 0.50) * step_minutes if values else None,
                            "p75": percentile(values, 0.75) * step_minutes if values else None,
                            "p90": percentile(values, 0.90) * step_minutes if values else None,
                            "p95": percentile(values, 0.95) * step_minutes if values else None,
                            "max": max(values) * step_minutes if values else None,
                        },
                        "duration_bucket_event_counts": dict(bucket_counts),
                    }
            summaries[code]["gap_types"][kind] = splits

    report = {
        "analysis_id": "natural_gap_eda_v1",
        "created_at_utc": __import__("datetime").datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "station_id": station,
        "dataset_id": manifest["dataset_id"],
        "dataset_manifest": str(dataset_manifest_path.relative_to(root)),
        "dataset_csv": str(data_path.relative_to(root)),
        "dataset_csv_sha256": digest,
        "selected_splits": sorted(selected_splits),
        "reference_interval_minutes": step_minutes,
        "channel_order": codes,
        "quality_policy": config.get("quality_policy", {}),
        "bucket_definition_hours": [
            {"upper_bound_hours_inclusive": bound if math.isfinite(bound) else None, "label": label}
            for bound, label in GAP_BUCKETS_HOURS
        ],
        "per_channel": summaries,
        "event_file": None,
        "method_notes": [
            "A target-unavailability episode is a contiguous run where the target mask is false; natural absence and quality-excluded source records are summarized separately.",
            "These are descriptive source gaps, not labeled truth for imputations.",
            "The final episode at the processed data boundary is right-censored and excluded from duration quantiles.",
            "Default analysis uses train and validation only, leaving the chronological test split out of duration-policy selection.",
            "No interpolation, imputation, smoothing, clipping, or row removal is performed.",
        ],
    }
    analysis_dir = root / "data" / "interim" / "stations" / station / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    output_path = root / args.output if args.output else analysis_dir / "natural_gap_eda_v1.json"
    event_path = output_path.with_name(output_path.stem + "_events.csv")
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    event_fields = [
        "station_id", "parameter_code", "gap_type", "split", "start_utc", "end_exclusive_utc",
        "duration_steps", "duration_minutes", "duration_hours", "duration_bucket",
    ]
    with event_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=event_fields)
        writer.writeheader()
        writer.writerows(sorted(event_rows, key=lambda item: (item["parameter_code"], item["start_utc"], item["gap_type"])))
    report["event_file"] = str(event_path.relative_to(root))
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": "complete",
        "station_id": station,
        "splits": sorted(selected_splits),
        "dataset_sha256": digest,
        "output": str(output_path),
        "event_file": str(event_path),
        "per_channel": {
            code: {
                "eligible": summaries[code]["target_eligible"],
                "natural_missing": summaries[code]["natural_missing_steps"],
                "quality_excluded": summaries[code]["quality_excluded_steps"],
                "unavailable_gap_count": sum(
                    summaries[code]["gap_types"]["target_unavailable"].get(split, {}).get("event_count", 0)
                    for split in selected_splits
                ),
            }
            for code in codes
        },
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
