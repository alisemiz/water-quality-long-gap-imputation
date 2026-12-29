#!/usr/bin/env python3
"""Download one bounded USGS continuous-data archive chunk with resumable raw pages."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

from pilot import BASE_URL, PARAMETERS, SITE_ID, parse_timestamp, percentile, request_json, utc_now

LIMIT = 50000
COMPACT_PROPERTIES = (
    "time",
    "value",
    "unit_of_measure",
    "approval_status",
    "qualifier",
    "last_modified",
    "method_category",
    "time_series_id",
    "statistic_id",
)
USER_FIELDS = [
    "monitoring_location_id", "parameter_code", "time_raw", "time_utc", "value",
    "unit_of_measure", "approval_status", "qualifier", "last_modified",
    "method_category", "time_series_id", "source_page",
]


def parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"Archive range requires timezone-aware UTC: {value}")
    return parsed.astimezone(timezone.utc)


def add_manifest_page(manifest: dict, entry: dict) -> None:
    existing = {(page.get("parameter_code"), page.get("file")): i for i, page in enumerate(manifest["pages"])}
    key = (entry["parameter_code"], entry["file"])
    if key in existing:
        manifest["pages"][existing[key]] = entry
    else:
        manifest["pages"].append(entry)


def normalize_feature(feature: dict, site_id: str, parameter: str, source_page: str) -> dict:
    props = feature.get("properties", {})
    time_raw = props.get("time") or ""
    value = props.get("value")
    try:
        number = float(value) if value is not None else None
    except (TypeError, ValueError):
        number = None
    return {
        "monitoring_location_id": props.get("monitoring_location_id", site_id),
        "parameter_code": props.get("parameter_code", parameter),
        "time_raw": time_raw,
        "time_utc": parse_timestamp(time_raw).isoformat() if time_raw else "",
        "value": number if number is not None else "",
        "unit_of_measure": props.get("unit_of_measure", ""),
        "approval_status": props.get("approval_status", ""),
        "qualifier": json.dumps(props.get("qualifier"), ensure_ascii=False) if props.get("qualifier") is not None else "",
        "last_modified": props.get("last_modified", ""),
        "method_category": props.get("method_category", ""),
        "time_series_id": props.get("time_series_id", ""),
        "source_page": source_page,
    }


def fetch_parameter(
    site_id: str,
    code: str,
    start: str,
    end: str,
    raw_dir: Path,
    manifest: dict,
    compact_properties: bool = False,
) -> tuple[list[dict], list[dict], bool]:
    params = {
        "monitoring_location_id": site_id,
        "parameter_code": code,
        "datetime": f"{start}/{end}",
        "limit": str(LIMIT),
        "f": "json",
    }
    if compact_properties:
        params["properties"] = ",".join(COMPACT_PROPERTIES)
    next_url = f"{BASE_URL}/collections/continuous/items?{urlencode(params)}"
    old_pages = {
        page.get("file"): page
        for page in manifest.get("pages", [])
        if page.get("parameter_code") == code
    }
    rows: list[dict] = []
    pages: list[dict] = []
    made_network_request = False
    page_number = 0

    while next_url:
        page_number += 1
        suffix = "_compact" if compact_properties else ""
        filename = f"parameter_{code}_page_{page_number:04d}{suffix}.json"
        raw_path = raw_dir / filename
        reused_saved_page = raw_path.exists()
        if reused_saved_page:
            body = raw_path.read_bytes()
            previous = old_pages.get(filename, {})
            response_meta = {
                "status": previous.get("http_status", 200),
                "content_type": previous.get("content_type", "cached_saved_response"),
                "content_encoding": previous.get("content_encoding", "identity"),
                "wire_bytes": previous.get("wire_bytes"),
                "decoded_bytes": previous.get("decoded_bytes", len(body)),
                "rate_limit_limit": previous.get("rate_limit_limit"),
                "rate_limit_remaining": previous.get("rate_limit_remaining"),
            }
        else:
            body, response_meta = request_json(next_url)
            raw_path.write_bytes(body)
            made_network_request = True
        payload = json.loads(body)
        page_features = payload.get("features", [])
        page_entry = {
            "parameter_code": code,
            "file": filename,
            "request_url": next_url,
            "http_status": response_meta["status"],
            "content_type": response_meta["content_type"],
            "content_encoding": response_meta.get("content_encoding", "identity"),
            "wire_bytes": response_meta.get("wire_bytes", len(body)),
            "decoded_bytes": response_meta.get("decoded_bytes", len(body)),
            "rate_limit_limit": response_meta.get("rate_limit_limit"),
            "rate_limit_remaining": response_meta.get("rate_limit_remaining"),
            "feature_count": len(page_features),
            "sha256": hashlib.sha256(body).hexdigest(),
            "api_timestamp": payload.get("timeStamp"),
            "reused_saved_page": reused_saved_page,
        }
        pages.append(page_entry)
        add_manifest_page(manifest, page_entry)
        manifest["parameter_progress"][code] = {"pages_complete": page_number, "records_seen": sum(page["feature_count"] for page in pages)}
        manifest_path = raw_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        rows.extend(normalize_feature(feature, site_id, code, filename) for feature in page_features)
        next_url = next((link.get("href") for link in payload.get("links", []) if link.get("rel") == "next"), None)
        if next_url:
            time.sleep(0.15)
    return rows, pages, made_network_request


def summarize_parameter(code: str, rows: list[dict]) -> tuple[dict, set[datetime]]:
    times = [parse_timestamp(row["time_raw"]) for row in rows if row["time_raw"]]
    distinct = set(times)
    ordered = sorted(distinct)
    deltas = [(right - left).total_seconds() for left, right in zip(ordered, ordered[1:])]
    timestamp_series: dict[str, set[str]] = {}
    within_series_counts: Counter[tuple[str, str]] = Counter()
    for row in rows:
        timestamp = row.get("time_utc") or ""
        if not timestamp:
            continue
        series_id = row.get("time_series_id") or "(missing)"
        timestamp_series.setdefault(timestamp, set()).add(series_id)
        within_series_counts[(series_id, timestamp)] += 1
    duplicate_within_series = sum(count - 1 for count in within_series_counts.values() if count > 1)
    concurrent_series_timestamps = sum(len(series_ids) > 1 for series_ids in timestamp_series.values())
    concurrent_series_observations = sum(len(series_ids) - 1 for series_ids in timestamp_series.values() if len(series_ids) > 1)
    values = [float(row["value"]) for row in rows if row["value"] not in ("", None)]
    statuses = Counter(row["approval_status"] or "(missing)" for row in rows)
    qualifiers = Counter(row["qualifier"] or "(none)" for row in rows)
    units = Counter(row["unit_of_measure"] or "(missing)" for row in rows)
    median_gap = statistics.median(deltas) if deltas else None
    summary = {
        "parameter_code": code,
        "record_count": len(rows),
        "numeric_value_count": len(values),
        "null_value_count": len(rows) - len(values),
        "distinct_timestamp_count": len(distinct),
        "duplicate_timestamp_count": len(times) - len(distinct),
        "duplicate_within_series_count": duplicate_within_series,
        "concurrent_series_timestamp_count": concurrent_series_timestamps,
        "concurrent_series_extra_observation_count": concurrent_series_observations,
        "time_series_ids": json.dumps(sorted({row["time_series_id"] for row in rows if row["time_series_id"]}), ensure_ascii=False),
        "unit_counts": json.dumps(units, ensure_ascii=False),
        "first_timestamp_utc": min(times).isoformat() if times else "",
        "last_timestamp_utc": max(times).isoformat() if times else "",
        "interval_count": len(deltas),
        "interval_min_minutes": min(deltas) / 60 if deltas else "",
        "interval_median_minutes": median_gap / 60 if median_gap else "",
        "interval_p90_minutes": percentile(deltas, 0.90) / 60 if deltas else "",
        "interval_max_minutes": max(deltas) / 60 if deltas else "",
        "gaps_over_1_5x_median": sum(gap > 1.5 * median_gap for gap in deltas) if median_gap else 0,
        "value_min": min(values) if values else "",
        "value_p25": percentile(values, 0.25) if values else "",
        "value_median": statistics.median(values) if values else "",
        "value_p75": percentile(values, 0.75) if values else "",
        "value_max": max(values) if values else "",
        "approval_status_counts": json.dumps(statuses, ensure_ascii=False),
        "qualifier_counts": json.dumps(qualifiers, ensure_ascii=False),
    }
    return summary, distinct


def calculate_overlap(timestamp_sets: dict[str, set[datetime]]) -> dict:
    exact_common = set.intersection(*(timestamp_sets[code] for code in PARAMETERS))
    exact_union = set.union(*(timestamp_sets[code] for code in PARAMETERS))
    grid_seconds = 15 * 60
    grid_sets = {
        code: {datetime.fromtimestamp(round(t.timestamp() / grid_seconds) * grid_seconds, tz=timezone.utc) for t in timestamps}
        for code, timestamps in timestamp_sets.items()
    }
    grid_common = set.intersection(*(grid_sets[code] for code in PARAMETERS))
    grid_union = set.union(*(grid_sets[code] for code in PARAMETERS))
    return {
        "exact_common_timestamps": len(exact_common),
        "union_timestamps": len(exact_union),
        "common_fraction_of_union": len(exact_common) / len(exact_union) if exact_union else 0,
        "nearest_15min_grid_common_timestamps": len(grid_common),
        "nearest_15min_grid_union_timestamps": len(grid_union),
        "nearest_15min_grid_common_fraction_of_union": len(grid_common) / len(grid_union) if grid_union else 0,
        "nearest_15min_grid_collisions_by_parameter": {code: len(timestamp_sets[code]) - len(grid_sets[code]) for code in PARAMETERS},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", default=SITE_ID)
    parser.add_argument("--start", required=True, help="RFC3339 UTC timestamp, e.g. 2017-09-08T00:00:00Z")
    parser.add_argument("--end", required=True, help="RFC3339 UTC timestamp, e.g. 2020-09-07T23:59:59Z")
    parser.add_argument(
        "--compact-properties",
        action="store_true",
        help="Omit per-row station and parameter IDs that are already fixed by each request; keep the other observation and quality fields.",
    )
    args = parser.parse_args()

    start_dt, end_dt = parse_utc(args.start), parse_utc(args.end)
    if end_dt <= start_dt:
        parser.error("--end must be later than --start")
    if (end_dt - start_dt).total_seconds() > 1096 * 24 * 60 * 60:
        parser.error("USGS archive chunks must be no longer than 3 years")

    root = Path(__file__).resolve().parents[2]
    start_day, end_day = start_dt.date().isoformat(), end_dt.date().isoformat()
    chunk = f"archive_{start_day}_{end_day}"
    raw_dir = root / "data" / "raw" / "usgs" / args.site / "observations" / chunk
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = raw_dir / "manifest.json"
    old_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if args.compact_properties and old_manifest and not old_manifest.get("response_property_projection"):
        parser.error(
            "This archive chunk already has pages from the full-property query. "
            "Resume it without --compact-properties to preserve the original pagination chain."
        )
    manifest = {
        "source": "USGS Water Data API v1",
        "station": args.site,
        "status": "in_progress",
        "requested_window_utc": {"start": args.start, "end": args.end},
        "retrieved_at_utc": old_manifest.get("retrieved_at_utc", utc_now()),
        "last_run_started_at_utc": utc_now(),
        "parameters": list(PARAMETERS),
        "pages": old_manifest.get("pages", []),
        "parameter_progress": old_manifest.get("parameter_progress", {}),
        "record_counts_by_parameter": old_manifest.get("record_counts_by_parameter", {}),
        "notes": "Raw response pages are immutable. A rerun reuses saved pages and fetches only absent pages.",
    }
    if args.compact_properties:
        manifest["response_property_projection"] = {
            "requested_properties": list(COMPACT_PROPERTIES),
            "omitted_properties": ["monitoring_location_id", "parameter_code"],
            "reason": "Both omitted properties are fixed by the request and are restored during normalization from the station and parameter arguments.",
        }
    interim = root / "data" / "interim" / "stations" / args.site / "archive"
    interim.mkdir(parents=True, exist_ok=True)
    output_stem = f"archive_{args.site}_{start_day}_{end_day}"
    partial_path = interim / f"{output_stem}.csv.partial"
    final_path = interim / f"{output_stem}.csv"
    summary_path = interim / f"{output_stem}_summary.csv"
    overlap_path = interim / f"{output_stem}_overlap.json"
    summaries: list[dict] = []
    timestamp_sets: dict[str, set[datetime]] = {}
    failure: Exception | None = None

    try:
        with partial_path.open("w", newline="", encoding="utf-8") as output_handle:
            writer = csv.DictWriter(output_handle, fieldnames=USER_FIELDS)
            writer.writeheader()
            for code in PARAMETERS:
                rows, pages, made_network_request = fetch_parameter(
                    args.site,
                    code,
                    args.start,
                    args.end,
                    raw_dir,
                    manifest,
                    compact_properties=args.compact_properties,
                )
                rows.sort(key=lambda row: row["time_utc"])
                writer.writerows(rows)
                summary, timestamps = summarize_parameter(code, rows)
                summaries.append(summary)
                timestamp_sets[code] = timestamps
                manifest["record_counts_by_parameter"][code] = len(rows)
                manifest["parameter_progress"][code] = {"status": "complete", "page_count": len(pages), "record_count": len(rows)}
                manifest["pages"] = [page for page in manifest["pages"] if page.get("parameter_code") != code] + pages
                manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
                if code != PARAMETERS[-1] and made_network_request:
                    time.sleep(1)
    except Exception as exc:
        failure = exc

    if failure is not None:
        manifest["status"] = "failed"
        manifest["failed_at_utc"] = utc_now()
        manifest["error"] = f"{type(failure).__name__}: {failure}"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"status": "failed", "error": manifest["error"], "manifest": str(manifest_path), "partial_csv": str(partial_path)}, ensure_ascii=False))
        return 1

    os.replace(partial_path, final_path)
    overlap = calculate_overlap(timestamp_sets)
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    overlap_path.write_text(json.dumps(overlap, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest["status"] = "complete"
    manifest["completed_at_utc"] = utc_now()
    manifest["record_count"] = sum(manifest["record_counts_by_parameter"].values())
    manifest["derived_outputs"] = {
        "normalized_long_csv": str(final_path.relative_to(root)),
        "summary_csv": str(summary_path.relative_to(root)),
        "overlap_json": str(overlap_path.relative_to(root)),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", "station": args.site, "window_utc": manifest["requested_window_utc"], "record_count": manifest["record_count"], "overlap": overlap, "summary_csv": str(summary_path), "manifest": str(manifest_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
