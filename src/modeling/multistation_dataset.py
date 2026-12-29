"""Read-only loader for the frozen multistation V1 mask benchmark.

This module intentionally uses only the Python standard library. It keeps the
frozen data-engineering artifacts unchanged and does not choose a model or a
scaler. Final-test files are blocked unless a caller opts in explicitly.
"""

from __future__ import annotations

import argparse
import array
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from typing import Mapping


CHANNEL_CODES = ("00010", "00095", "00300", "00400", "63680")
ROLE_TO_MASK_SPLIT = {"train": "train", "validation": "validation", "final_test": "test"}
ROLE_TO_CSV_SPLIT = {"train": "train", "validation": "validation", "final_test": "test"}
NAN = float("nan")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"Timestamp must include a timezone: {value!r}")
    return parsed.astimezone(timezone.utc)


def _normalized_path(value: str) -> str:
    return value.replace("/", "\\").casefold()


def resolve_project_path(root: Path, relative_path: str | Path) -> Path:
    """Resolve manifest paths across Windows and POSIX without allowing root escape."""
    normalized = str(relative_path).replace("\\", "/")
    relative = PurePosixPath(normalized)
    if (
        not relative.parts
        or relative.is_absolute()
        or ".." in relative.parts
        or ":" in relative.parts[0]
    ):
        raise ValueError(f"Expected a project-relative path, got {relative_path!r}")
    return root.joinpath(*relative.parts)


def _json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read JSON artifact {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _flag(value: str, *, field: str, row_index: int) -> int:
    if value not in {"0", "1"}:
        raise ValueError(f"Invalid {field}={value!r} at row {row_index}")
    return int(value)


@dataclass(frozen=True)
class ModelInputs:
    """Fields allowed to reach a model forward pass, flattened time-major."""

    shape: tuple[int, int]
    channel_codes: tuple[str, ...]
    values_raw: array.array
    input_mask: bytearray
    artificial_mask: bytearray
    natural_missing_mask: bytearray
    quality_excluded_mask: bytearray


@dataclass(frozen=True)
class MaskedExample:
    """A model input plus a separate, blackout-only target/loss view."""

    metadata: Mapping[str, object]
    model_inputs: ModelInputs
    loss_targets_raw: array.array
    loss_mask: bytearray


@dataclass(frozen=True)
class _StationSeries:
    station_id: str
    station_role: str
    station_class: str
    dataset_id: str
    source_csv: str
    source_csv_sha256: str
    grid_start_utc: datetime
    interval_minutes: int
    row_count: int
    targets_by_channel: tuple[array.array, ...]
    eligible_by_channel: tuple[bytearray, ...]
    observed_by_channel: tuple[bytearray, ...]
    examples: tuple[dict, ...]


class MultistationMaskedDataset:
    """Load one semantic role from the frozen multistation V1 manifests.

    ``role`` is one of ``train``, ``validation`` or ``final_test``. The final
    test requires explicit access, a final-freeze manifest and a non-empty
    reason so an accidental ``test`` alias cannot silently open California data.
    """

    def __init__(
        self,
        root: Path,
        role: str,
        *,
        split_manifest_rel: str = "data/processed/multistation_v1/manifest.json",
        split_validation_rel: str = "data/processed/multistation_v1/split_validation.json",
        mask_manifest_rel: str = "data/processed/masks_multistation_v1/manifest.json",
        allow_final_test: bool = False,
        final_test_access_reason: str | None = None,
        final_freeze_manifest_rel: str | None = None,
    ) -> None:
        if role not in ROLE_TO_MASK_SPLIT:
            raise ValueError(f"Unsupported role {role!r}; use train, validation or final_test")
        if role == "final_test" and (
            not allow_final_test
            or not (final_test_access_reason or "").strip()
            or not (final_freeze_manifest_rel or "").strip()
        ):
            raise PermissionError(
                "Final-test data are sealed. After all decisions are frozen, pass "
                "allow_final_test=True, a final_freeze_manifest_rel and a documented final_test_access_reason."
            )

        self.root = root.resolve()
        self.role = role
        self.mask_split = ROLE_TO_MASK_SPLIT[role]
        split_manifest_path = resolve_project_path(self.root, split_manifest_rel)
        split_validation_path = resolve_project_path(self.root, split_validation_rel)
        mask_manifest_path = resolve_project_path(self.root, mask_manifest_rel)
        self.split_manifest = _json(split_manifest_path)
        split_validation = _json(split_validation_path)
        self.split_config = _json(resolve_project_path(self.root, self.split_manifest["split_config"]))
        self.mask_manifest = _json(mask_manifest_path)
        self.mask_config_path = resolve_project_path(self.root, self.mask_manifest["mask_config"])
        self.mask_config = _json(self.mask_config_path)

        if self.split_manifest.get("status") != "built_station_split_v1":
            raise ValueError("Station split manifest is not the frozen V1 build")
        if split_validation.get("status") != "passed":
            raise ValueError("Station split validation did not pass")
        if split_validation.get("split_config_status") != "frozen_v1":
            raise ValueError("Station split config is not frozen_v1")
        if self.split_config.get("status") != "frozen_v1":
            raise ValueError("Station split config file is not frozen_v1")
        if self.split_config.get("split_id") != self.split_manifest.get("split_id"):
            raise ValueError("Station split config and manifest IDs differ")
        if self.mask_manifest.get("status") != "generated_multistation_masks_v1":
            raise ValueError("Mask manifest is not the generated multistation V1 package")
        if self.mask_config.get("status") != "frozen_v1":
            raise ValueError("Mask config is not frozen_v1")
        if self.mask_manifest.get("split_id") != self.split_manifest.get("split_id"):
            raise ValueError("Mask and station split IDs differ")
        if self.mask_manifest.get("mask_plan_id") != self.mask_config.get("mask_plan_id"):
            raise ValueError("Mask manifest and mask config IDs differ")
        if self.mask_manifest.get("mask_config_sha256") != sha256(self.mask_config_path):
            raise ValueError("Frozen mask config SHA-256 mismatch")

        self.final_freeze_manifest_sha256 = None
        if role == "final_test":
            self.final_freeze_manifest_sha256 = self._validate_final_freeze_manifest(
                final_freeze_manifest_rel=final_freeze_manifest_rel,
                access_reason=final_test_access_reason,
                split_manifest_path=split_manifest_path,
                mask_manifest_path=mask_manifest_path,
            )

        configured_codes = tuple(self.split_config.get("target_channel_order", ()))
        if configured_codes != CHANNEL_CODES:
            raise ValueError(f"Unexpected frozen channel order: {configured_codes!r}")
        if int(self.split_config.get("reference_interval_minutes", -1)) != 15:
            raise ValueError("Expected the frozen 15-minute reference grid")

        station_entries = [
            entry for entry in self.split_manifest.get("stations", []) if entry.get("role") == role
        ]
        if not station_entries:
            raise ValueError(f"No stations are assigned to role {role!r}")
        if len({entry.get("station_id") for entry in station_entries}) != len(station_entries):
            raise ValueError(f"Duplicate station assignment in role {role!r}")

        outputs_by_station: dict[str, list[dict]] = {}
        for output in self.mask_manifest.get("station_outputs", []):
            outputs_by_station.setdefault(output.get("station_id", ""), []).append(output)

        self.stations: dict[str, _StationSeries] = {}
        self.examples: list[tuple[str, dict]] = []
        for entry in station_entries:
            station_id = entry["station_id"]
            outputs = outputs_by_station.get(station_id, [])
            if len(outputs) != 1:
                raise ValueError(f"Expected exactly one mask JSONL for {station_id}; found {len(outputs)}")
            output = outputs[0]
            if output.get("station_role") != role:
                raise ValueError(f"Mask manifest role mismatch for {station_id}")
            if output.get("source_csv_sha256") != entry.get("output_sha256"):
                raise ValueError(f"Mask/source CSV hash mismatch for {station_id}")

            dataset_manifest_path = resolve_project_path(self.root, entry["dataset_manifest"])
            dataset_manifest = _json(dataset_manifest_path)
            if dataset_manifest.get("station_id") != station_id:
                raise ValueError(f"Station ID mismatch in local manifest for {station_id}")
            if dataset_manifest.get("station_role") != role:
                raise ValueError(f"Station role mismatch in local manifest for {station_id}")
            if dataset_manifest.get("status") != "built_station_split_v1":
                raise ValueError(f"Unexpected local dataset manifest status for {station_id}")
            for key in ("dataset_id", "output_csv", "output_sha256", "row_count"):
                if entry.get(key) is not None and dataset_manifest.get(key) != entry.get(key):
                    raise ValueError(f"Global/local manifest mismatch for {station_id}: {key}")

            config_path = resolve_project_path(self.root, dataset_manifest["config"])
            station_config = _json(config_path)
            if station_config.get("status") != "frozen_v1":
                raise ValueError(f"Station config is not frozen_v1 for {station_id}")
            if station_config.get("station_id") != station_id or station_config.get("station_role") != role:
                raise ValueError(f"Station config identity mismatch for {station_id}")
            codes = tuple(station_config.get("channels", {}).keys())
            if codes != CHANNEL_CODES:
                raise ValueError(f"Channel order mismatch in station config for {station_id}: {codes!r}")
            interval_minutes = int(station_config.get("reference_interval_minutes", -1))
            if interval_minutes != 15:
                raise ValueError(f"Unexpected reference interval for {station_id}: {interval_minutes}")

            csv_path = resolve_project_path(self.root, dataset_manifest["output_csv"])
            source_hash = dataset_manifest["output_sha256"]
            if sha256(csv_path) != source_hash:
                raise ValueError(f"Source CSV SHA-256 mismatch for {station_id}")
            if not _normalized_path(output.get("path", "")).endswith(".jsonl"):
                raise ValueError(f"Invalid mask JSONL path for {station_id}")
            if output.get("source_csv") is not None and _normalized_path(output["source_csv"]) != _normalized_path(entry["output_csv"]):
                # Current V1 station_outputs records the source hash and path in each JSONL record.
                # Keep this check optional for the manifest-level summary, which omits source_csv.
                raise ValueError(f"Mask manifest source path mismatch for {station_id}")

            station = self._load_station_csv(
                station_id=station_id,
                role=role,
                station_class=entry["station_class"],
                dataset_id=dataset_manifest["dataset_id"],
                csv_rel=dataset_manifest["output_csv"],
                csv_path=csv_path,
                source_hash=source_hash,
                row_count=int(dataset_manifest["row_count"]),
                config=station_config,
                expected_counts=entry.get("target_eligible_counts_by_parameter", {}),
            )
            station = self._load_station_masks(
                station=station,
                output=output,
                expected_split=self.mask_split,
            )
            self.stations[station_id] = station
            self.examples.extend((station_id, record) for record in station.examples)

        expected_role_count = self.mask_manifest.get("example_count_by_split", {}).get(self.mask_split)
        if expected_role_count is None or len(self.examples) != int(expected_role_count):
            raise ValueError(
                f"Role example count mismatch: manifest={expected_role_count}, loaded={len(self.examples)}"
            )

    def _validate_final_freeze_manifest(
        self,
        *,
        final_freeze_manifest_rel: str | None,
        access_reason: str | None,
        split_manifest_path: Path,
        mask_manifest_path: Path,
    ) -> str:
        if not final_freeze_manifest_rel:
            raise PermissionError("A final decision freeze manifest is required to open final-test data")
        try:
            freeze_path = resolve_project_path(self.root, final_freeze_manifest_rel)
        except ValueError as exc:
            raise PermissionError("Final freeze manifest path must stay inside the project root") from exc
        try:
            freeze = _json(freeze_path)
        except ValueError as exc:
            raise PermissionError(f"Could not validate final decision freeze manifest: {exc}") from exc
        if freeze.get("status") != "frozen_for_final_test":
            raise PermissionError("Final decision freeze manifest is not frozen_for_final_test")
        if freeze.get("split_id") != self.split_manifest.get("split_id"):
            raise PermissionError("Final freeze manifest references a different station split")
        if freeze.get("mask_plan_id") != self.mask_manifest.get("mask_plan_id"):
            raise PermissionError("Final freeze manifest references a different mask plan")
        if freeze.get("split_manifest_sha256") != sha256(split_manifest_path):
            raise PermissionError("Final freeze manifest split hash does not match")
        if freeze.get("mask_manifest_sha256") != sha256(mask_manifest_path):
            raise PermissionError("Final freeze manifest mask hash does not match")
        if freeze.get("mask_config_sha256") != self.mask_manifest.get("mask_config_sha256"):
            raise PermissionError("Final freeze manifest mask config hash does not match")
        if freeze.get("final_test_access_reason") != (access_reason or "").strip():
            raise PermissionError("Final freeze manifest access reason does not match the caller")
        if not isinstance(freeze.get("frozen_at_utc"), str) or not freeze["frozen_at_utc"].strip():
            raise PermissionError("Final freeze manifest must include frozen_at_utc")

        required_artifacts = {"model_checkpoint", "model_config", "scaler_decision", "scoring_protocol", "validation_reports"}
        artifacts = freeze.get("frozen_artifacts")
        if not isinstance(artifacts, dict) or not required_artifacts.issubset(artifacts):
            raise PermissionError("Final freeze manifest must hash the checkpoint, config, scaler, scoring protocol and validation reports")
        for artifact_name in required_artifacts:
            artifact = artifacts[artifact_name]
            if not isinstance(artifact, dict) or not artifact.get("path") or not artifact.get("sha256"):
                raise PermissionError(f"Final freeze manifest has an incomplete {artifact_name} entry")
            try:
                artifact_path = resolve_project_path(self.root, artifact["path"])
            except ValueError as exc:
                raise PermissionError(f"Frozen artifact path must stay inside the project root: {artifact_name}") from exc
            if len(artifact["sha256"]) != 64:
                raise PermissionError(f"Frozen artifact SHA-256 has invalid length: {artifact_name}")
            try:
                actual_hash = sha256(artifact_path)
            except OSError as exc:
                raise PermissionError(f"Frozen artifact is unavailable: {artifact_name}") from exc
            if actual_hash != artifact["sha256"]:
                raise PermissionError(f"Frozen artifact hash mismatch: {artifact_name}")
        return sha256(freeze_path)

    @staticmethod
    def _expected_columns() -> list[str]:
        columns = ["timestamp_utc", "split"]
        for code in CHANNEL_CODES:
            columns.extend(
                [
                    f"{code}_value_raw",
                    f"{code}_observed",
                    f"{code}_approval_status",
                    f"{code}_qualifier",
                    f"{code}_target_value",
                    f"{code}_target_mask",
                ]
            )
        return columns

    def _load_station_csv(
        self,
        *,
        station_id: str,
        role: str,
        station_class: str,
        dataset_id: str,
        csv_rel: str,
        csv_path: Path,
        source_hash: str,
        row_count: int,
        config: dict,
        expected_counts: Mapping[str, int],
    ) -> _StationSeries:
        grid_start = parse_utc(config["grid_start_utc"])
        grid_end = parse_utc(config["grid_end_exclusive_utc"])
        expected_end = grid_start + timedelta(minutes=row_count * 15)
        if grid_end != expected_end:
            raise ValueError(f"Grid bounds do not match row count for {station_id}")

        targets = [array.array("d") for _ in CHANNEL_CODES]
        eligible = [bytearray() for _ in CHANNEL_CODES]
        observed = [bytearray() for _ in CHANNEL_CODES]
        counts = [0 for _ in CHANNEL_CODES]
        expected_split = ROLE_TO_CSV_SPLIT[role]
        rows_read = 0
        with csv_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != self._expected_columns():
                raise ValueError(f"Unexpected CSV schema for {station_id}: {reader.fieldnames!r}")
            for row_index, row in enumerate(reader):
                if row_index >= row_count:
                    raise ValueError(f"CSV has more rows than manifest for {station_id}")
                timestamp = parse_utc(row["timestamp_utc"])
                expected_timestamp = grid_start + timedelta(minutes=row_index * 15)
                if timestamp != expected_timestamp:
                    raise ValueError(
                        f"Timestamp/grid mismatch for {station_id} at row {row_index}: "
                        f"{row['timestamp_utc']} != {expected_timestamp.isoformat()}"
                    )
                if row["split"] != expected_split:
                    raise ValueError(
                        f"CSV split label mismatch for {station_id}: {row['split']!r} != {expected_split!r}"
                    )

                for channel_index, code in enumerate(CHANNEL_CODES):
                    is_observed = _flag(row[f"{code}_observed"], field=f"{code}_observed", row_index=row_index)
                    is_eligible = _flag(row[f"{code}_target_mask"], field=f"{code}_target_mask", row_index=row_index)
                    target_text = row[f"{code}_target_value"]
                    if is_eligible:
                        if not is_observed:
                            raise ValueError(f"Eligible target is not observed at {station_id} row {row_index} {code}")
                        if row[f"{code}_approval_status"] != "Approved" or row[f"{code}_qualifier"] != "":
                            raise ValueError(f"Eligible target violates quality policy at {station_id} row {row_index} {code}")
                        raw_text = row[f"{code}_value_raw"]
                        if not raw_text or not target_text:
                            raise ValueError(f"Eligible target is blank at {station_id} row {row_index} {code}")
                        try:
                            raw_value = float(raw_text)
                            target_value = float(target_text)
                        except ValueError as exc:
                            raise ValueError(f"Eligible target is nonnumeric at {station_id} row {row_index} {code}") from exc
                        if not math.isfinite(raw_value) or not math.isfinite(target_value) or raw_value != target_value:
                            raise ValueError(f"Raw/target value mismatch at {station_id} row {row_index} {code}")
                        targets[channel_index].append(target_value)
                        counts[channel_index] += 1
                    else:
                        if target_text != "":
                            raise ValueError(f"Ineligible target has a value at {station_id} row {row_index} {code}")
                        targets[channel_index].append(NAN)
                    eligible[channel_index].append(is_eligible)
                    observed[channel_index].append(is_observed)
                rows_read = row_index + 1

        if rows_read != row_count:
            raise ValueError(f"CSV row count mismatch for {station_id}: expected {row_count}, read {rows_read}")
        for index, code in enumerate(CHANNEL_CODES):
            if code in expected_counts and counts[index] != int(expected_counts[code]):
                raise ValueError(
                    f"Eligible count mismatch for {station_id} {code}: "
                    f"manifest={expected_counts[code]}, CSV={counts[index]}"
                )

        return _StationSeries(
            station_id=station_id,
            station_role=role,
            station_class=station_class,
            dataset_id=dataset_id,
            source_csv=csv_rel,
            source_csv_sha256=source_hash,
            grid_start_utc=grid_start,
            interval_minutes=15,
            row_count=row_count,
            targets_by_channel=tuple(targets),
            eligible_by_channel=tuple(eligible),
            observed_by_channel=tuple(observed),
            examples=(),
        )

    def _load_station_masks(self, *, station: _StationSeries, output: dict, expected_split: str) -> _StationSeries:
        mask_path = resolve_project_path(self.root, output["path"])
        if sha256(mask_path) != output.get("sha256"):
            raise ValueError(f"Mask JSONL SHA-256 mismatch for {station.station_id}")
        expected_count = int(output.get("example_count", -1))
        grid_start = station.grid_start_utc
        family_by_id = {item["id"]: item for item in self.mask_config["window_families"]}
        pattern_by_id = {item["id"]: item["parameter_codes"] for item in self.mask_config["mask_patterns"]}
        interval_seconds = station.interval_minutes * 60
        seen_ids: set[str] = set()
        examples: list[dict] = []
        intervals_by_task: dict[tuple[str, str, int], list[tuple[int, int]]] = {}

        with mask_path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL {mask_path} line {line_number}") from exc
                self._validate_mask_record(
                    record=record,
                    station=station,
                    expected_split=expected_split,
                    grid_start=grid_start,
                    interval_seconds=interval_seconds,
                    family_by_id=family_by_id,
                    pattern_by_id=pattern_by_id,
                    intervals_by_task=intervals_by_task,
                )
                example_id = record.get("example_id")
                if not example_id or example_id in seen_ids:
                    raise ValueError(f"Missing or duplicate example_id in {mask_path} line {line_number}")
                seen_ids.add(example_id)
                examples.append(record)
        if len(examples) != expected_count:
            raise ValueError(
                f"Mask example count mismatch for {station.station_id}: expected {expected_count}, read {len(examples)}"
            )
        for key, intervals in intervals_by_task.items():
            ordered = sorted(intervals)
            for previous, current in zip(ordered, ordered[1:]):
                if current[0] < previous[1]:
                    raise ValueError(f"Overlapping windows for {station.station_id} task {key}")
        return _StationSeries(**{**station.__dict__, "examples": tuple(examples)})

    def _validate_mask_record(
        self,
        *,
        record: dict,
        station: _StationSeries,
        expected_split: str,
        grid_start: datetime,
        interval_seconds: int,
        family_by_id: Mapping[str, dict],
        pattern_by_id: Mapping[str, list[str]],
        intervals_by_task: dict[tuple[str, str, int], list[tuple[int, int]]],
    ) -> None:
        expected_values = {
            "station_id": station.station_id,
            "station_role": station.station_role,
            "split": expected_split,
            "dataset_id": station.dataset_id,
            "source_csv_sha256": station.source_csv_sha256,
        }
        for key, expected in expected_values.items():
            if record.get(key) != expected:
                raise ValueError(f"Mask record {record.get('example_id')} has invalid {key}")
        if _normalized_path(str(record.get("source_csv", ""))) != _normalized_path(station.source_csv):
            raise ValueError(f"Mask record {record.get('example_id')} has invalid source_csv")

        family_id = record.get("window_family")
        pattern_id = record.get("pattern_id")
        if family_id not in family_by_id or pattern_id not in pattern_by_id:
            raise ValueError(f"Mask record {record.get('example_id')} uses an unknown task")
        family = family_by_id[family_id]
        codes = record.get("parameter_codes")
        if codes != pattern_by_id[pattern_id] or any(code not in CHANNEL_CODES for code in codes):
            raise ValueError(f"Mask record {record.get('example_id')} has invalid channel pattern")

        window_minutes = int(record.get("window_minutes", -1))
        window_steps = int(record.get("window_steps", -1))
        duration_minutes = int(record.get("mask_duration_minutes", -1))
        block_steps = int(record.get("masked_steps_per_channel", -1))
        if window_minutes != int(family["window_minutes"]) or window_steps * 15 != window_minutes:
            raise ValueError(f"Mask record {record.get('example_id')} has inconsistent window duration")
        if duration_minutes not in [int(value) for value in family["block_minutes"]] or block_steps * 15 != duration_minutes:
            raise ValueError(f"Mask record {record.get('example_id')} has inconsistent blackout duration")

        start_time = parse_utc(record["window_start_utc"])
        end_time = parse_utc(record["window_end_exclusive_utc"])
        mask_start = parse_utc(record["mask_start_utc"])
        mask_end = parse_utc(record["mask_end_exclusive_utc"])
        start_delta = (start_time - grid_start).total_seconds()
        mask_delta = (mask_start - grid_start).total_seconds()
        if start_delta < 0 or start_delta % interval_seconds or mask_delta < 0 or mask_delta % interval_seconds:
            raise ValueError(f"Mask record {record.get('example_id')} is off the source grid")
        start_index = int(start_delta // interval_seconds)
        mask_index = int(mask_delta // interval_seconds)
        mask_offset = mask_index - start_index
        if end_time - start_time != timedelta(minutes=window_minutes):
            raise ValueError(f"Mask record {record.get('example_id')} has invalid exclusive window end")
        if mask_end - mask_start != timedelta(minutes=duration_minutes):
            raise ValueError(f"Mask record {record.get('example_id')} has invalid exclusive blackout end")
        if start_index + window_steps > station.row_count:
            raise ValueError(f"Mask record {record.get('example_id')} lies outside its source CSV")

        context_steps = int(family["min_context_minutes_each_side"]) // 15
        if mask_offset < context_steps or window_steps - mask_offset - block_steps < context_steps:
            raise ValueError(f"Mask record {record.get('example_id')} lacks required context")
        if station.station_role != "train" and mask_offset != (window_steps - block_steps) // 2:
            raise ValueError(f"Heldout mask {record.get('example_id')} is not centered")
        if station.station_role == "train" and record.get("overlap_cluster_id") is not None:
            raise ValueError(f"Train mask {record.get('example_id')} has an evaluation cluster ID")
        if station.station_role != "train" and not record.get("overlap_cluster_id"):
            raise ValueError(f"Heldout mask {record.get('example_id')} lacks a cluster ID")

        for code in codes:
            channel_index = CHANNEL_CODES.index(code)
            eligible = station.eligible_by_channel[channel_index]
            if sum(eligible[mask_index : mask_index + block_steps]) != block_steps:
                raise ValueError(f"Mask record {record.get('example_id')} covers an ineligible target ({code})")
        task_key = (family_id, pattern_id, duration_minutes)
        intervals_by_task.setdefault(task_key, []).append((start_index, start_index + window_steps))

    def __len__(self) -> int:
        return len(self.examples)

    def iter_loss_cells(self, index: int):
        """Yield only hidden, eligible targets for scoring; never builds a full window."""

        station_id, record = self.examples[index]
        station = self.stations[station_id]
        mask_start = parse_utc(record["mask_start_utc"])
        delta = (mask_start - station.grid_start_utc).total_seconds()
        step_seconds = station.interval_minutes * 60
        if delta < 0 or delta % step_seconds:
            raise ValueError(f"Mask start is off-grid: {record['example_id']}")
        mask_start_index = int(delta // step_seconds)
        block_steps = int(record["masked_steps_per_channel"])
        selected = set(record["parameter_codes"])
        for offset in range(block_steps):
            row_index = mask_start_index + offset
            timestamp = (mask_start + timedelta(seconds=offset * step_seconds)).isoformat(timespec="seconds")
            timestamp = timestamp.replace("+00:00", "Z")
            for channel_index, code in enumerate(CHANNEL_CODES):
                if code not in selected:
                    continue
                if not station.eligible_by_channel[channel_index][row_index]:
                    raise ValueError(f"Scoring target is ineligible: {record['example_id']} {code}")
                target = station.targets_by_channel[channel_index][row_index]
                if not math.isfinite(target):
                    raise ValueError(f"Scoring target is nonfinite: {record['example_id']} {code}")
                yield {
                    "station_id": station_id,
                    "example_id": record["example_id"],
                    "timestamp_utc": timestamp,
                    "parameter_code": code,
                    "target": target,
                }

    def model_inputs_at(self, index: int) -> ModelInputs:
        """Build only the model-visible view without reading blackout values."""

        station_id, record = self.examples[index]
        station = self.stations[station_id]
        start_time = parse_utc(record["window_start_utc"])
        start_delta = (start_time - station.grid_start_utc).total_seconds()
        start_index = int(start_delta // (station.interval_minutes * 60))
        window_steps = int(record["window_steps"])
        cells = window_steps * len(CHANNEL_CODES)
        input_values = array.array("d", [NAN]) * cells
        input_mask = bytearray(cells)
        artificial_mask = bytearray(cells)
        natural_missing = bytearray(cells)
        quality_excluded = bytearray(cells)

        mask_start_time = parse_utc(record["mask_start_utc"])
        mask_delta = (mask_start_time - station.grid_start_utc).total_seconds()
        mask_start_index = int(mask_delta // (station.interval_minutes * 60))
        mask_offset = mask_start_index - start_index
        mask_end = mask_offset + int(record["masked_steps_per_channel"])
        selected_channels = {CHANNEL_CODES.index(code) for code in record["parameter_codes"]}

        for time_index in range(window_steps):
            row_index = start_index + time_index
            for channel_index in range(len(CHANNEL_CODES)):
                flat_index = time_index * len(CHANNEL_CODES) + channel_index
                is_eligible = station.eligible_by_channel[channel_index][row_index]
                is_observed = station.observed_by_channel[channel_index][row_index]
                is_artificial = channel_index in selected_channels and mask_offset <= time_index < mask_end
                if is_eligible and not is_artificial:
                    input_values[flat_index] = station.targets_by_channel[channel_index][row_index]
                    input_mask[flat_index] = 1
                if is_artificial:
                    artificial_mask[flat_index] = 1
                natural_missing[flat_index] = int(not is_observed)
                quality_excluded[flat_index] = int(is_observed and not is_eligible)

        return ModelInputs(
            shape=(window_steps, len(CHANNEL_CODES)),
            channel_codes=CHANNEL_CODES,
            values_raw=input_values,
            input_mask=input_mask,
            artificial_mask=artificial_mask,
            natural_missing_mask=natural_missing,
            quality_excluded_mask=quality_excluded,
        )

    def loss_targets_at(self, index: int) -> tuple[array.array, bytearray]:
        """Build the blackout-only target view; call after validation forward."""

        station_id, record = self.examples[index]
        station = self.stations[station_id]
        start_time = parse_utc(record["window_start_utc"])
        start_delta = (start_time - station.grid_start_utc).total_seconds()
        start_index = int(start_delta // (station.interval_minutes * 60))
        window_steps = int(record["window_steps"])
        cells = window_steps * len(CHANNEL_CODES)
        loss_targets = array.array("d", [NAN]) * cells
        loss_mask = bytearray(cells)

        mask_start_time = parse_utc(record["mask_start_utc"])
        mask_delta = (mask_start_time - station.grid_start_utc).total_seconds()
        mask_start_index = int(mask_delta // (station.interval_minutes * 60))
        mask_offset = mask_start_index - start_index
        mask_end = mask_offset + int(record["masked_steps_per_channel"])
        selected_channels = {CHANNEL_CODES.index(code) for code in record["parameter_codes"]}

        for time_index in range(mask_offset, mask_end):
            row_index = start_index + time_index
            for channel_index in selected_channels:
                if not station.eligible_by_channel[channel_index][row_index]:
                    raise ValueError(f"Ineligible target reached the loss view: {record['example_id']}")
                flat_index = time_index * len(CHANNEL_CODES) + channel_index
                loss_targets[flat_index] = station.targets_by_channel[channel_index][row_index]
                loss_mask[flat_index] = 1
        return loss_targets, loss_mask

    def __getitem__(self, index: int) -> MaskedExample:
        station_id, record = self.examples[index]
        station = self.stations[station_id]
        start_time = parse_utc(record["window_start_utc"])
        start_delta = (start_time - station.grid_start_utc).total_seconds()
        start_index = int(start_delta // (station.interval_minutes * 60))
        window_steps = int(record["window_steps"])
        cells = window_steps * len(CHANNEL_CODES)
        input_values = array.array("d", [NAN]) * cells
        loss_targets = array.array("d", [NAN]) * cells
        input_mask = bytearray(cells)
        artificial_mask = bytearray(cells)
        natural_missing = bytearray(cells)
        quality_excluded = bytearray(cells)
        loss_mask = bytearray(cells)

        mask_start_time = parse_utc(record["mask_start_utc"])
        mask_delta = (mask_start_time - station.grid_start_utc).total_seconds()
        mask_start_index = int(mask_delta // (station.interval_minutes * 60))
        mask_offset = mask_start_index - start_index
        mask_end = mask_offset + int(record["masked_steps_per_channel"])
        selected_channels = {CHANNEL_CODES.index(code) for code in record["parameter_codes"]}

        for time_index in range(window_steps):
            row_index = start_index + time_index
            for channel_index in range(len(CHANNEL_CODES)):
                flat_index = time_index * len(CHANNEL_CODES) + channel_index
                is_eligible = station.eligible_by_channel[channel_index][row_index]
                is_observed = station.observed_by_channel[channel_index][row_index]
                is_artificial = channel_index in selected_channels and mask_offset <= time_index < mask_end
                value = station.targets_by_channel[channel_index][row_index]
                if is_eligible and not is_artificial:
                    input_values[flat_index] = value
                    input_mask[flat_index] = 1
                if is_artificial:
                    artificial_mask[flat_index] = 1
                    if not is_eligible:
                        raise ValueError(f"Ineligible target reached the loss view: {record['example_id']}")
                    loss_targets[flat_index] = value
                    loss_mask[flat_index] = 1
                natural_missing[flat_index] = int(not is_observed)
                quality_excluded[flat_index] = int(is_observed and not is_eligible)

        model_inputs = ModelInputs(
            shape=(window_steps, len(CHANNEL_CODES)),
            channel_codes=CHANNEL_CODES,
            values_raw=input_values,
            input_mask=input_mask,
            artificial_mask=artificial_mask,
            natural_missing_mask=natural_missing,
            quality_excluded_mask=quality_excluded,
        )
        return MaskedExample(
            metadata=record,
            model_inputs=model_inputs,
            loss_targets_raw=loss_targets,
            loss_mask=loss_mask,
        )


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--role", choices=("train", "validation"), required=True)
    parser.add_argument("--sample-index", type=int, default=0)
    args = parser.parse_args()
    dataset = MultistationMaskedDataset(args.root, args.role)
    if not 0 <= args.sample_index < len(dataset):
        parser.error(f"sample-index must be between 0 and {len(dataset) - 1}")
    sample = dataset[args.sample_index]
    print(
        json.dumps(
            {
                "status": "loaded",
                "role": args.role,
                "station_count": len(dataset.stations),
                "example_count": len(dataset),
                "sample_index": args.sample_index,
                "example_id": sample.metadata["example_id"],
                "station_id": sample.metadata["station_id"],
                "shape": sample.model_inputs.shape,
                "input_cells": sum(sample.model_inputs.input_mask),
                "loss_cells": sum(sample.loss_mask),
                "channel_codes": sample.model_inputs.channel_codes,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
