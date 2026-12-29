#!/usr/bin/env python3
"""Download a small USGS continuous-data pilot and produce a conservative EDA summary."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

BASE_URL = "https://api.waterdata.usgs.gov/ogcapi/v1"
SITE_ID = "USGS-01632900"
PARAMETERS = ("00010", "00095", "00300", "00400", "63680")
USER_AGENT = "CEVRE_PRO-data-pilot/0.1 (research data inventory)"


class USGSRateLimitError(RuntimeError):
    """Actionable stop when the endpoint quota has been exhausted."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_timestamp(value: str) -> datetime:
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError(f"Timestamp has no timezone: {value}")
    return stamp.astimezone(timezone.utc)


def request_json(url: str) -> tuple[bytes, dict]:
    headers = {
        "Accept": "application/geo+json, application/json",
        "Accept-Encoding": "gzip",
        "User-Agent": USER_AGENT,
    }
    api_key = os.environ.get("USGS_API_KEY")
    if api_key:
        headers["X-Api-Key"] = api_key
    request = Request(url, headers=headers)
    for attempt in range(5):
        try:
            with urlopen(request, timeout=60) as response:
                wire_body = response.read()
                content_encoding = (response.headers.get("Content-Encoding") or "identity").lower()
                body = gzip.decompress(wire_body) if content_encoding == "gzip" else wire_body
                return body, {
                    "status": response.status,
                    "content_type": response.headers.get("Content-Type"),
                    "content_encoding": content_encoding,
                    "wire_bytes": len(wire_body),
                    "decoded_bytes": len(body),
                    "rate_limit_limit": response.headers.get("X-RateLimit-Limit"),
                    "rate_limit_remaining": response.headers.get("X-RateLimit-Remaining"),
                }
        except HTTPError as exc:
            if exc.code == 429:
                retry_after = exc.headers.get("Retry-After", "unspecified")
                limit = exc.headers.get("X-RateLimit-Limit", "unknown")
                remaining = exc.headers.get("X-RateLimit-Remaining", "unknown")
                raise USGSRateLimitError(
                    "USGS API rate limit reached (HTTP 429); "
                    f"Retry-After={retry_after}, limit={limit}, remaining={remaining}. "
                    "Set a valid USGS_API_KEY in the local environment or wait for the quota window to reset; rerun the resumable request afterward."
                ) from exc
            raise
        except (URLError, TimeoutError, ConnectionError, IncompleteRead):
            # The endpoint/proxy can intermittently close TLS connections,
            # return a truncated response, or time out while reading a page.
            # Retry a bounded number of times; completed raw pages remain
            # available if the request still fails.
            if attempt == 4:
                raise
            time.sleep(min(10 * (2 ** attempt), 120))


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = round((len(ordered) - 1) * fraction)
    return ordered[index]


def fetch_parameter(site_id: str, code: str, start: str, end: str, raw_dir: Path) -> tuple[list[dict], list[dict]]:
    params = {
        "monitoring_location_id": site_id,
        "parameter_code": code,
        "datetime": f"{start}/{end}",
        "limit": "10000",
        "f": "json",
    }
    next_url = f"{BASE_URL}/collections/continuous/items?{urlencode(params)}"
    features: list[dict] = []
    pages: list[dict] = []
    page_number = 0

    while next_url:
        page_number += 1
        filename = f"parameter_{code}_page_{page_number:04d}.json"
        raw_path = raw_dir / filename
        if raw_path.exists():
            # Resume a partially completed window without re-requesting immutable raw pages.
            body = raw_path.read_bytes()
            response_meta = {
                "status": 200,
                "content_type": "cached_saved_response",
                "content_encoding": "identity",
                "wire_bytes": None,
                "decoded_bytes": len(body),
            }
        else:
            body, response_meta = request_json(next_url)
            raw_path.write_bytes(body)
        payload = json.loads(body)
        page_features = payload.get("features", [])
        features.extend({**feature, "_source_page": filename} for feature in page_features)
        pages.append({
            "file": filename,
            "request_url": next_url,
            "http_status": response_meta["status"],
            "content_type": response_meta["content_type"],
            "content_encoding": response_meta.get("content_encoding", "identity"),
            "wire_bytes": response_meta.get("wire_bytes"),
            "decoded_bytes": response_meta.get("decoded_bytes", len(body)),
            "feature_count": len(page_features),
            "sha256": hashlib.sha256(body).hexdigest(),
            "api_timestamp": payload.get("timeStamp"),
        })
        next_link = next(
            (link.get("href") for link in payload.get("links", []) if link.get("rel") == "next"),
            None,
        )
        next_url = next_link
        if next_url:
            time.sleep(0.15)

    return features, pages


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict]) -> tuple[list[dict], dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["parameter_code"]].append(row)

    summaries: list[dict] = []
    timestamp_sets: dict[str, set[datetime]] = {}
    for code in PARAMETERS:
        records = grouped.get(code, [])
        times = [parse_timestamp(row["time_raw"]) for row in records if row["time_raw"]]
        timestamp_sets[code] = set(times)
        deltas = [
            (right - left).total_seconds()
            for left, right in zip(sorted(times), sorted(times)[1:])
        ]
        values = [float(row["value"]) for row in records if row["value"] not in ("", None)]
        statuses = Counter(row["approval_status"] or "(missing)" for row in records)
        qualifiers = Counter(row["qualifier"] or "(none)" for row in records)
        median_gap = statistics.median(deltas) if deltas else None
        long_gap_count = sum(gap > 1.5 * median_gap for gap in deltas) if median_gap else 0
        summaries.append({
            "parameter_code": code,
            "records": len(records),
            "numeric_values": len(values),
            "null_values": len(records) - len(values),
            "duplicate_timestamps": len(times) - len(set(times)),
            "first_timestamp_utc": min(times).isoformat() if times else "",
            "last_timestamp_utc": max(times).isoformat() if times else "",
            "interval_count": len(deltas),
            "interval_min_minutes": min(deltas) / 60 if deltas else "",
            "interval_median_minutes": median_gap / 60 if median_gap else "",
            "interval_p90_minutes": percentile(deltas, 0.90) / 60 if deltas else "",
            "interval_max_minutes": max(deltas) / 60 if deltas else "",
            "gaps_over_1_5x_median": long_gap_count,
            "value_min": min(values) if values else "",
            "value_p25": percentile(values, 0.25) if values else "",
            "value_median": statistics.median(values) if values else "",
            "value_p75": percentile(values, 0.75) if values else "",
            "value_max": max(values) if values else "",
            "approval_status_counts": json.dumps(statuses, ensure_ascii=False),
            "qualifier_counts": json.dumps(qualifiers, ensure_ascii=False),
        })

    common = set.intersection(*(timestamp_sets[code] for code in PARAMETERS)) if PARAMETERS else set()
    union = set.union(*(timestamp_sets[code] for code in PARAMETERS)) if PARAMETERS else set()
    grid_seconds = 15 * 60
    grid_sets: dict[str, set[datetime]] = {}
    grid_collisions: dict[str, int] = {}
    max_grid_offset_seconds: dict[str, float] = {}
    for code, timestamps in timestamp_sets.items():
        aligned = {
            datetime.fromtimestamp(round(timestamp.timestamp() / grid_seconds) * grid_seconds, tz=timezone.utc)
            for timestamp in timestamps
        }
        grid_sets[code] = aligned
        grid_collisions[code] = len(timestamps) - len(aligned)
        max_grid_offset_seconds[code] = max(
            (abs((timestamp - datetime.fromtimestamp(round(timestamp.timestamp() / grid_seconds) * grid_seconds, tz=timezone.utc)).total_seconds()) for timestamp in timestamps),
            default=0.0,
        )
    grid_common = set.intersection(*(grid_sets[code] for code in PARAMETERS)) if PARAMETERS else set()
    grid_union = set.union(*(grid_sets[code] for code in PARAMETERS)) if PARAMETERS else set()
    overlap = {
        "exact_common_timestamps": len(common),
        "union_timestamps": len(union),
        "common_fraction_of_union": (len(common) / len(union)) if union else 0,
        "nearest_15min_grid_common_timestamps": len(grid_common),
        "nearest_15min_grid_union_timestamps": len(grid_union),
        "nearest_15min_grid_common_fraction_of_union": (len(grid_common) / len(grid_union)) if grid_union else 0,
        "nearest_15min_grid_collisions_by_parameter": grid_collisions,
        "nearest_15min_grid_max_offset_seconds_by_parameter": max_grid_offset_seconds,
    }
    return summaries, overlap


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2024-07-01")
    parser.add_argument("--end", default="2024-07-31")
    parser.add_argument("--site", default=SITE_ID, help="USGS monitoring location id")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    site_id = args.site
    # Smith Creek's historical pilot folder predates multi-station slugs.
    # Keep its legacy path stable; every other site gets an explicit separator.
    site_slug = "" if site_id == SITE_ID else f"{site_id}_"
    window = f"pilot_{site_slug}{args.start}_{args.end}"
    raw_dir = root / "data" / "raw" / "usgs" / site_id / "observations" / window
    raw_dir.mkdir(parents=True, exist_ok=True)
    retrieved_at = utc_now()
    all_rows: list[dict] = []
    manifest = {
        "source": "USGS Water Data API v1",
        "station": site_id,
        "status": "in_progress",
        "requested_window": {"start": args.start, "end": args.end},
        "retrieved_at_utc": retrieved_at,
        "parameters": list(PARAMETERS),
        "pages": [],
        "notes": "Raw response pages are saved unchanged. No resampling, filtering, or imputation is applied.",
    }

    try:
        for code in PARAMETERS:
            features, pages = fetch_parameter(site_id, code, args.start, args.end, raw_dir)
            manifest["pages"].extend([{"parameter_code": code, **page} for page in pages])
            for feature in features:
                props = feature.get("properties", {})
                time_raw = props.get("time")
                time_utc = parse_timestamp(time_raw).isoformat() if time_raw else ""
                value = props.get("value")
                try:
                    value_number = float(value) if value is not None else None
                except (TypeError, ValueError):
                    value_number = None
                all_rows.append({
                    "monitoring_location_id": props.get("monitoring_location_id", site_id),
                    "parameter_code": props.get("parameter_code", code),
                    "time_raw": time_raw or "",
                    "time_utc": time_utc,
                    "value": value_number if value_number is not None else "",
                    "unit_of_measure": props.get("unit_of_measure", ""),
                    "approval_status": props.get("approval_status", ""),
                    "qualifier": json.dumps(props.get("qualifier"), ensure_ascii=False) if props.get("qualifier") is not None else "",
                    "last_modified": props.get("last_modified", ""),
                    "method_category": props.get("method_category", ""),
                    "time_series_id": props.get("time_series_id", ""),
                    "source_page": feature.get("_source_page", ""),
                })
            # Keep the five independent channel requests gentle on the public API.
            if code != PARAMETERS[-1] and any(page["content_type"] != "cached_saved_response" for page in pages):
                time.sleep(1)
    except (HTTPError, URLError, TimeoutError, ValueError, json.JSONDecodeError, USGSRateLimitError) as exc:
        manifest["status"] = "failed"
        manifest["failed_at_utc"] = utc_now()
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["partial_record_count"] = len(all_rows)
        (raw_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"USGS pilot download failed: {exc}", file=sys.stderr)
        return 1

    manifest["status"] = "complete"
    manifest["completed_at_utc"] = utc_now()
    manifest["record_count"] = len(all_rows)
    manifest_path = raw_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    interim_dir = root / "data" / "interim" / "stations" / site_id / "pilots"
    data_path = interim_dir / f"{window}.csv"
    fields = [
        "monitoring_location_id", "parameter_code", "time_raw", "time_utc", "value",
        "unit_of_measure", "approval_status", "qualifier", "last_modified",
        "method_category", "time_series_id", "source_page",
    ]
    all_rows.sort(key=lambda row: (row["parameter_code"], row["time_utc"]))
    write_csv(data_path, all_rows, fields)

    summaries, overlap = summarize(all_rows)
    summary_path = interim_dir / f"{window}_summary.csv"
    write_csv(summary_path, summaries, list(summaries[0].keys()))
    overlap_path = interim_dir / f"{window}_overlap.json"
    overlap_path.write_text(json.dumps(overlap, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "raw_dir": str(raw_dir),
        "manifest": str(manifest_path),
        "normalized_long_csv": str(data_path),
        "summary_csv": str(summary_path),
        "overlap_json": str(overlap_path),
        "record_count": len(all_rows),
        "overlap": overlap,
        "summaries": summaries,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

