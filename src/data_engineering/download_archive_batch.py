#!/usr/bin/env python3
"""Download configured multi-station archives in resumable, bounded chunks."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from download_archive import LIMIT, main as download_archive_main
from pilot import parse_timestamp

MAX_CHUNK_DAYS = 1096


def iso_utc(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def chunk_windows(start: datetime, end: datetime, calendar_year_chunks: bool = False):
    cursor = start
    while cursor <= end:
        if calendar_year_chunks:
            next_year = datetime(cursor.year + 1, 1, 1, tzinfo=timezone.utc)
            chunk_end = min(next_year - timedelta(seconds=1), end)
        else:
            chunk_end = min(cursor + timedelta(days=MAX_CHUNK_DAYS) - timedelta(seconds=1), end)
        yield cursor, chunk_end
        cursor = chunk_end + timedelta(seconds=1)


def parse_year_range(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"(\d{4})-(\d{4})", value)
    if not match:
        raise argparse.ArgumentTypeError("Year range must use START-END format, e.g. 2014-2019")
    start_year, end_year = map(int, match.groups())
    if end_year < start_year:
        raise argparse.ArgumentTypeError("Year range end must be greater than or equal to start")
    return start_year, end_year


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


@contextmanager
def exclusive_chunk_lock(root: Path, station_id: str, start_day: str, end_day: str):
    """Prevent two batch processes from mutating the same station-year chunk."""
    lock_dir = root / "data" / "interim" / "station_inventory" / "archive_batch_locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f"{station_id}_{start_day}_{end_day}.lock"
    handle = lock_path.open("a+b")
    acquired = False
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(
                    f"Archive chunk {station_id} {start_day}..{end_day} is already owned by another worker"
                ) from exc
        else:
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError(
                    f"Archive chunk {station_id} {start_day}..{end_day} is already owned by another worker"
                ) from exc
        acquired = True
        yield lock_path
    finally:
        if acquired:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def load_completed_chunk(manifest_path: Path, root: Path, station_id: str, start: str, end: str) -> dict | None:
    """Return a complete cached chunk only when its manifest and outputs match."""
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    expected_window = {"start": start, "end": end}
    if (
        manifest.get("status") != "complete"
        or manifest.get("station") != station_id
        or manifest.get("requested_window_utc") != expected_window
        or not manifest.get("pages")
    ):
        return None
    if any(not (manifest_path.parent / page.get("file", "")).is_file() for page in manifest["pages"]):
        return None
    outputs = manifest.get("derived_outputs", {})
    required_outputs = ("normalized_long_csv", "summary_csv", "overlap_json")
    if any(not outputs.get(key) or not (root / Path(outputs[key])).is_file() for key in required_outputs):
        return None
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", default="configs/data_engineering/multistation_archive_queue_v1.json")
    parser.add_argument("--stations", nargs="+", help="Optional subset of configured USGS station IDs")
    parser.add_argument(
        "--calendar-year-chunks",
        action="store_true",
        help="Split each selected station archive into non-overlapping UTC calendar-year windows",
    )
    parser.add_argument(
        "--year-range",
        type=parse_year_range,
        metavar="START-END",
        help="Process only calendar-year chunks in the inclusive year range; use disjoint ranges for parallel workers.",
    )
    parser.add_argument(
        "--compact-properties",
        action="store_true",
        help="Request only observation and quality fields; per-row station/parameter IDs are restored during normalization.",
    )
    parser.add_argument("--continue-on-error", action="store_true", help="Continue after non-rate-limit chunk failures")
    args = parser.parse_args()

    if args.year_range and not args.calendar_year_chunks:
        parser.error("--year-range requires --calendar-year-chunks")

    if not os.environ.get("USGS_API_KEY", "").strip():
        parser.error("USGS_API_KEY is not set in this process; no archive requests were made")

    root = Path(__file__).resolve().parents[2]
    queue_path = root / args.queue
    queue = json.loads(queue_path.read_text(encoding="utf-8"))
    stations = queue.get("station_archive_candidates", [])
    if args.stations:
        requested = set(args.stations)
        known = {station["station_id"] for station in stations}
        unknown = sorted(requested - known)
        if unknown:
            parser.error(f"Station IDs are not in the queue: {unknown}")
        stations = [station for station in stations if station["station_id"] in requested]
    if not stations:
        parser.error("No station archive candidates selected")

    run_started = datetime.now(timezone.utc)
    report_path = (
        root / "data" / "interim" / "station_inventory" / "archive_batches"
        / f"multistation_archive_batch_v1_{run_started.strftime('%Y%m%dT%H%M%S%fZ')}_{os.getpid()}.json"
    )
    report = {
        "batch_id": queue["queue_id"],
        "status": "in_progress",
        "started_at_utc": iso_utc(run_started),
        "queue_config": str(Path(args.queue).as_posix()),
        "chunking_policy": "calendar_year" if args.calendar_year_chunks else f"max_{MAX_CHUNK_DAYS}_days",
        "year_range_filter": (
            {"start_year": args.year_range[0], "end_year": args.year_range[1]}
            if args.year_range else None
        ),
        "compact_properties_requested": args.compact_properties,
        "exclusive_chunk_locking": True,
        "requested_page_limit": LIMIT,
        "selected_station_ids": [station["station_id"] for station in stations],
        "model_training_performed": False,
        "chunks": [],
    }
    write_report(report_path, report)

    stop_reason: str | None = None
    for station in stations:
        if not re.fullmatch(r"USGS-\d{8}", station["station_id"]):
            parser.error(f"Invalid USGS station ID in queue: {station['station_id']}")
        start = parse_timestamp(station["start_utc"])
        end = parse_timestamp(station["end_utc"])
        if end <= start:
            parser.error(f"Invalid time range for {station['station_id']}")

        for chunk_start, chunk_end in chunk_windows(start, end, args.calendar_year_chunks):
            if args.year_range and not (args.year_range[0] <= chunk_start.year <= args.year_range[1]):
                continue
            chunk_start_text, chunk_end_text = iso_utc(chunk_start), iso_utc(chunk_end)
            start_day, end_day = chunk_start.date().isoformat(), chunk_end.date().isoformat()
            manifest_path = (
                root / "data" / "raw" / "usgs" / station["station_id"] / "observations"
                / f"archive_{start_day}_{end_day}" / "manifest.json"
            )
            cached_manifest = load_completed_chunk(
                manifest_path, root, station["station_id"], chunk_start_text, chunk_end_text
            )
            if cached_manifest is not None:
                report["chunks"].append({
                    "station_id": station["station_id"],
                    "candidate_group": station.get("candidate_group"),
                    "window_utc": {"start": chunk_start_text, "end": chunk_end_text},
                    "status": "complete",
                    "record_count": cached_manifest.get("record_count"),
                    "raw_page_count": len(cached_manifest.get("pages", [])),
                    "manifest": str(manifest_path.relative_to(root).as_posix()),
                    "error": None,
                    "reused_completed_chunk": True,
                })
                write_report(report_path, report)
                print(
                    f"{station['station_id']} {start_day}..{end_day} complete "
                    f"records={cached_manifest.get('record_count')} "
                    f"pages={len(cached_manifest.get('pages', []))} reused_completed_chunk=true",
                    flush=True,
                )
                continue
            old_argv = sys.argv
            sys.argv = [
                "download_archive.py",
                "--site", station["station_id"],
                "--start", chunk_start_text,
                "--end", chunk_end_text,
            ]
            if args.compact_properties:
                sys.argv.append("--compact-properties")
            try:
                with exclusive_chunk_lock(root, station["station_id"], start_day, end_day):
                    exit_code = download_archive_main()
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
                    chunk_status = "complete" if exit_code == 0 and manifest.get("status") == "complete" else "failed"
                    error = manifest.get("error")
            except Exception as exc:
                exit_code = 1
                chunk_status = "failed"
                error = f"{type(exc).__name__}: {exc}"
                manifest = {}
            finally:
                sys.argv = old_argv

            report["chunks"].append({
                "station_id": station["station_id"],
                "candidate_group": station.get("candidate_group"),
                "window_utc": {"start": chunk_start_text, "end": chunk_end_text},
                "status": chunk_status,
                "record_count": manifest.get("record_count"),
                "raw_page_count": len(manifest.get("pages", [])),
                "manifest": str(manifest_path.relative_to(root).as_posix()),
                "error": error,
            })
            write_report(report_path, report)
            print(
                f"{station['station_id']} {start_day}..{end_day} {chunk_status} "
                f"records={manifest.get('record_count')} pages={len(manifest.get('pages', []))} "
                f"error={error or ''}",
                flush=True,
            )

            if chunk_status != "complete":
                error_text = str(error or "").lower()
                if "http 429" in error_text or "rate limit" in error_text:
                    stop_reason = "blocked_http_429"
                    break
                if not args.continue_on_error:
                    stop_reason = "failed_chunk"
                    break
        if stop_reason:
            break

    report["completed_at_utc"] = iso_utc(datetime.now(timezone.utc))
    report["status"] = stop_reason or (
        "complete" if all(chunk["status"] == "complete" for chunk in report["chunks"])
        else "completed_with_failures"
    )
    report["failure_count"] = sum(chunk["status"] != "complete" for chunk in report["chunks"])
    report["output_path"] = str(report_path.relative_to(root).as_posix())
    write_report(report_path, report)
    print(json.dumps({
        "status": report["status"],
        "chunks_attempted": len(report["chunks"]),
        "failure_count": report["failure_count"],
        "report": report["output_path"],
    }, ensure_ascii=False))
    return 1 if report["failure_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
