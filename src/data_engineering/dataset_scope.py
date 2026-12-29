"""Shared time-window and time-series filters for station-specific EDA."""

from __future__ import annotations

import json
from pathlib import Path

from pilot import parse_timestamp


def load_dataset_scope(root: Path, config_relative_path: str | None) -> dict | None:
    if not config_relative_path:
        return None
    config_path = root / config_relative_path
    config = json.loads(config_path.read_text(encoding="utf-8"))
    filters = {}
    for code, channel in config["channels"].items():
        ids = channel.get("time_series_ids")
        if ids is None and channel.get("time_series_id"):
            ids = [channel["time_series_id"]]
        elif isinstance(ids, str):
            ids = [ids]
        filters[code] = set(ids) if ids is not None else None
    return {
        "config": config,
        "config_path": str(config_path.relative_to(root)),
        "start": parse_timestamp(config["grid_start_utc"]),
        "end": parse_timestamp(config["grid_end_exclusive_utc"]),
        "series_filters": filters,
    }


def row_in_scope(row: dict[str, str], code: str, scope: dict | None) -> bool:
    if scope is None:
        return True
    timestamp_text = row.get("time_utc") or row.get("time_raw")
    if not timestamp_text:
        return False
    timestamp = parse_timestamp(timestamp_text)
    if timestamp < scope["start"] or timestamp >= scope["end"]:
        return False
    allowed_ids = scope["series_filters"].get(code)
    return allowed_ids is None or (row.get("time_series_id") or "(missing)") in allowed_ids
