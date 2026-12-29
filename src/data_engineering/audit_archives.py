#!/usr/bin/env python3
"""Check completed archive chunk boundaries and channel consistency offline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pilot import PARAMETERS, parse_timestamp


def parse_json_field(value: str) -> Any:
    return json.loads(value) if value else {}


def load_chunk(manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError(f"Archive is not complete: {manifest_path}")
    root = Path(__file__).resolve().parents[2]
    summary_path = root / manifest["derived_outputs"]["summary_csv"]
    with summary_path.open(newline="", encoding="utf-8") as handle:
        rows = {row["parameter_code"]: row for row in csv.DictReader(handle)}
    missing = sorted(set(PARAMETERS) - set(rows))
    if missing:
        raise ValueError(f"Missing parameter summaries in {summary_path}: {missing}")
    return {"manifest_path": str(manifest_path), "manifest": manifest, "summary": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", default="data/raw/usgs/USGS-01632900/observations")
    parser.add_argument("--output", default="data/interim/stations/USGS-01632900/analysis/archive_boundary_audit.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    manifest_dir = (root / args.manifest_dir).resolve()
    manifest_paths = sorted(manifest_dir.glob("archive_*/manifest.json"))
    if not manifest_paths:
        parser.error(f"No archive manifests found under {manifest_dir}")

    chunks = [load_chunk(path) for path in manifest_paths]
    chunks.sort(key=lambda item: parse_timestamp(item["manifest"]["requested_window_utc"]["start"]))
    station_ids = {item["manifest"]["station"] for item in chunks}
    if len(station_ids) != 1:
        raise ValueError(f"Archive chunks contain multiple stations: {sorted(station_ids)}")

    errors: list[str] = []
    warnings: list[str] = []
    chunk_reports = []
    for index, chunk in enumerate(chunks):
        manifest = chunk["manifest"]
        start = parse_timestamp(manifest["requested_window_utc"]["start"])
        end = parse_timestamp(manifest["requested_window_utc"]["end"])
        report = {
            "manifest": chunk["manifest_path"],
            "window_utc": manifest["requested_window_utc"],
            "record_count": manifest.get("record_count"),
            "raw_page_count": len(manifest.get("pages", [])),
            "parameters": {},
        }
        raw_dir = Path(chunk["manifest_path"]).parent
        for page in manifest.get("pages", []):
            raw_path = raw_dir / page["file"]
            if not raw_path.is_file():
                errors.append(f"Raw response page is missing: {raw_path}")
                continue
            digest = hashlib.sha256(raw_path.read_bytes()).hexdigest()
            if digest != page.get("sha256"):
                errors.append(f"Raw response checksum mismatch: {raw_path}")
        if index:
            previous = chunks[index - 1]["manifest"]
            previous_end = parse_timestamp(previous["requested_window_utc"]["end"])
            if start <= previous_end:
                errors.append(f"Requested windows overlap or are unordered: {previous['requested_window_utc']} -> {manifest['requested_window_utc']}")
        for code in PARAMETERS:
            row = chunk["summary"][code]
            first = parse_timestamp(row["first_timestamp_utc"]) if row["first_timestamp_utc"] else None
            last = parse_timestamp(row["last_timestamp_utc"]) if row["last_timestamp_utc"] else None
            duplicate_within_series = int(row.get("duplicate_within_series_count", row["duplicate_timestamp_count"]))
            concurrent_series_timestamps = int(row.get("concurrent_series_timestamp_count", 0))
            if duplicate_within_series:
                errors.append(
                    f"{manifest['requested_window_utc']} parameter {code} has "
                    f"{duplicate_within_series} duplicate records within the same time series"
                )
            if concurrent_series_timestamps:
                warnings.append(
                    f"{manifest['requested_window_utc']} parameter {code} has "
                    f"{concurrent_series_timestamps} timestamps shared by multiple time series; "
                    "select or explicitly model the series before building a single-channel target"
                )
            if first and first < start or last and last > end:
                errors.append(f"{manifest['requested_window_utc']} parameter {code} has an observation outside its requested window")
            report["parameters"][code] = {
                "record_count": int(row["record_count"]),
                "first_timestamp_utc": row["first_timestamp_utc"],
                "last_timestamp_utc": row["last_timestamp_utc"],
                "duplicate_timestamp_count": int(row["duplicate_timestamp_count"]),
                "duplicate_within_series_count": duplicate_within_series,
                "concurrent_series_timestamp_count": concurrent_series_timestamps,
                "concurrent_series_extra_observation_count": int(row.get("concurrent_series_extra_observation_count", 0)),
                "time_series_ids": parse_json_field(row["time_series_ids"]),
                "units": parse_json_field(row["unit_counts"]),
                "approval_status_counts": parse_json_field(row["approval_status_counts"]),
            }
            if index and first:
                previous_row = chunks[index - 1]["summary"][code]
                previous_last = parse_timestamp(previous_row["last_timestamp_utc"]) if previous_row["last_timestamp_utc"] else None
                if previous_last and first <= previous_last:
                    errors.append(f"Cross-chunk timestamp overlap for parameter {code}: {previous_last.isoformat()} >= {first.isoformat()}")
                elif previous_last and (first - previous_last).total_seconds() != 900:
                    warnings.append(f"Cross-chunk cadence boundary for parameter {code} is {(first - previous_last).total_seconds() / 60:g} minutes")
        chunk_reports.append(report)

    series_by_parameter = {}
    units_by_parameter = {}
    total_records = 0
    for code in PARAMETERS:
        series = set()
        units = set()
        for chunk in chunks:
            row = chunk["summary"][code]
            series.update(parse_json_field(row["time_series_ids"]))
            units.update(parse_json_field(row["unit_counts"]))
        series_by_parameter[code] = sorted(series)
        units_by_parameter[code] = sorted(units)
        if len(series) != 1:
            warnings.append(f"Parameter {code} uses {len(series)} time-series IDs across chunks: {sorted(series)}")
        if len(units) != 1:
            errors.append(f"Parameter {code} has inconsistent units across chunks: {sorted(units)}")
    total_records = sum(int(chunk["manifest"].get("record_count", 0)) for chunk in chunks)
    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "station": next(iter(station_ids)),
        "chunk_count": len(chunks),
        "record_count": total_records,
        "window_utc": {
            "start": chunks[0]["manifest"]["requested_window_utc"]["start"],
            "end": chunks[-1]["manifest"]["requested_window_utc"]["end"],
        },
        "series_ids_by_parameter": series_by_parameter,
        "units_by_parameter": units_by_parameter,
        "status": "passed" if not errors else "attention_required",
        "errors": errors,
        "warnings": warnings,
        "chunks": chunk_reports,
        "notes": "Offline archive audit; source values and timestamps were not changed or combined.",
    }
    output_path = root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "chunks": result["chunk_count"], "records": total_records, "errors": errors, "warnings": warnings, "output": str(output_path)}, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
