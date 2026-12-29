#!/usr/bin/env python3
"""Recompute timestamp-overlap diagnostics from saved normalized pilot CSVs, offline."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from pilot import summarize


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    interim = root / "data" / "interim" / "stations"
    processed = 0
    for csv_path in sorted(interim.glob("*/pilots/pilot_*.csv")):
        if csv_path.stem.endswith("_summary") or csv_path.stem.endswith("_overlap"):
            continue
        with csv_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            continue
        _, overlap = summarize(rows)
        output_path = csv_path.parent / f"{csv_path.stem}_overlap.json"
        output_path.write_text(json.dumps(overlap, ensure_ascii=False, indent=2), encoding="utf-8")
        processed += 1
    print(json.dumps({"processed_pilot_csvs": processed, "search_directory": str(interim), "output_directories": "per-station pilots folders"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
