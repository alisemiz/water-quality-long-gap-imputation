#!/usr/bin/env python3
"""Inventory USGS continuous-series metadata for candidate comparison stations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

METADATA_URL = "https://api.waterdata.usgs.gov/ogcapi/v0"
PARAMETERS = ("00010", "00095", "00300", "00400", "63680")
DEFAULT_STATES = ("Arizona", "Wisconsin", "Louisiana", "Virginia")


def fetch(url: str) -> bytes:
    headers = {"Accept": "application/geo+json, application/json", "User-Agent": "CEVRE_PRO-station-inventory/0.1"}
    api_key = os.environ.get("USGS_API_KEY")
    if api_key:
        headers["X-Api-Key"] = api_key
    request = Request(url, headers=headers)
    try:
        with urlopen(request, timeout=60) as response:
            return response.read()
    except HTTPError as exc:
        if exc.code == 429:
            retry_after = exc.headers.get("Retry-After", "unspecified")
            limit = exc.headers.get("X-RateLimit-Limit", "unknown")
            remaining = exc.headers.get("X-RateLimit-Remaining", "unknown")
            raise RuntimeError(
                "USGS metadata API rate limit reached (HTTP 429); "
                f"Retry-After={retry_after}, limit={limit}, remaining={remaining}. "
                "Set USGS_API_KEY in the local environment or wait for quota reset, then rerun; saved response pages are reused."
            ) from exc
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", nargs="+", default=DEFAULT_STATES)
    parser.add_argument("--limit", type=int, default=10000)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    raw_root = root / "data" / "raw" / "usgs" / "station_search"
    records: list[dict] = []
    page_manifest: list[dict] = []

    for state in args.states:
        for parameter in PARAMETERS:
            query = {
                "state_name": state,
                "parameter_code": parameter,
                "limit": str(args.limit),
                "f": "json",
            }
            next_url = f"{METADATA_URL}/collections/time-series-metadata/items?{urlencode(query)}"
            page_number = 0
            while next_url:
                page_number += 1
                folder = raw_root / state.lower().replace(" ", "_")
                folder.mkdir(parents=True, exist_ok=True)
                filename = f"parameter_{parameter}_page_{page_number:04d}.json"
                raw_path = folder / filename
                # Reuse immutable saved response pages on reruns; this also avoids repeated API calls.
                body = raw_path.read_bytes() if raw_path.exists() else fetch(next_url)
                payload = json.loads(body)
                if not raw_path.exists():
                    raw_path.write_bytes(body)
                features = payload.get("features", [])
                page_manifest.append({
                    "state": state,
                    "parameter_code": parameter,
                    "file": str((folder / filename).relative_to(root)),
                    "request_url": next_url,
                    "http_status": 200,
                    "feature_count": len(features),
                    "sha256": hashlib.sha256(body).hexdigest(),
                    "api_timestamp": payload.get("timeStamp"),
                })
                for feature in features:
                    props = feature.get("properties", {})
                    if props.get("computation_period_identifier") != "Points" or props.get("computation_identifier") != "Instantaneous":
                        continue
                    records.append({
                        "state": state,
                        "monitoring_location_id": props.get("monitoring_location_id", ""),
                        "monitoring_location_name": props.get("monitoring_location_name", ""),
                        "parameter_code": props.get("parameter_code", parameter),
                        "time_series_id": props.get("id", ""),
                        "unit_of_measure": props.get("unit_of_measure", ""),
                        "begin_api": props.get("begin", ""),
                        "end_api": props.get("end", ""),
                        "data_gap_interval": props.get("data_gap_interval", ""),
                    })
                next_url = next((link.get("href") for link in payload.get("links", []) if link.get("rel") == "next"), None)
                if next_url:
                    time.sleep(0.15)

    by_station: dict[tuple[str, str], list[dict]] = {}
    for row in records:
        by_station.setdefault((row["state"], row["monitoring_location_id"]), []).append(row)
    candidate_rows: list[dict] = []
    for (state, station_id), series in sorted(by_station.items()):
        codes = {row["parameter_code"] for row in series}
        candidate_rows.append({
            "state": state,
            "monitoring_location_id": station_id,
            "monitoring_location_name": series[0]["monitoring_location_name"],
            "target_channel_count": len(codes.intersection(PARAMETERS)),
            "target_parameter_codes": ";".join(code for code in PARAMETERS if code in codes),
            "series_count": len(series),
            "earliest_begin_api": min((row["begin_api"] for row in series if row["begin_api"]), default=""),
            "latest_end_api": max((row["end_api"] for row in series if row["end_api"]), default=""),
        })
    candidate_rows.sort(key=lambda row: (-row["target_channel_count"], -row["series_count"], row["state"], row["monitoring_location_id"]))

    out_dir = root / "data" / "interim" / "station_inventory"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "station_candidates.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(candidate_rows[0]) if candidate_rows else ["state", "monitoring_location_id"])
        writer.writeheader()
        writer.writerows(candidate_rows)
    with (out_dir / "station_candidate_series.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["state", "monitoring_location_id", "monitoring_location_name", "parameter_code", "time_series_id", "unit_of_measure", "begin_api", "end_api", "data_gap_interval"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    manifest = {"source": "USGS Water Data API v0 time-series-metadata (state filter not exposed in v1 metadata queryables during this inventory; observations remain on v1)", "states": args.states, "parameters": list(PARAMETERS), "retrieved_at_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(), "metadata_time_field_note": "begin/end strings are retained as returned; do not assume the timestamp offset is UTC without independent confirmation.", "pages": page_manifest, "continuous_series_filter": {"computation_period_identifier": "Points", "computation_identifier": "Instantaneous"}, "candidate_count": len(candidate_rows)}
    (out_dir / "station_candidates_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"candidate_count": len(candidate_rows), "full_five_channel_sites": sum(row["target_channel_count"] == len(PARAMETERS) for row in candidate_rows), "top_candidates": [row for row in candidate_rows if row["target_channel_count"] >= 4][:20], "outputs": [str(out_dir / name) for name in ("station_candidates.csv", "station_candidate_series.csv", "station_candidates_manifest.json")]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
