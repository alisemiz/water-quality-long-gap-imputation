"""Lazy, non-destructive application of manifest masks to processed observations."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_utc(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


class MaskedExampleDataset:
    """Return one in-memory sample at a time; never writes or changes source values.

    The channel axis follows `configs/data_engineering/smith_creek_dataset_v1.json`. Time is the
    first axis. Missing values are represented by NaN and explicit masks.
    """

    def __init__(
        self,
        root: Path,
        split: str,
        dataset_manifest_rel: str = "data/processed/smith_creek_15min_v1.manifest.json",
        masks_manifest_rel: str = "data/processed/masks_v1/manifest.json",
        scaling_candidate: str | None = None,
        scaling_config_rel: str = "configs/data_engineering/scaling_candidates_v1.json",
    ) -> None:
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Unsupported split: {split}")
        self.root = root.resolve()
        self.split = split
        dataset_manifest_path = self.root / dataset_manifest_rel
        self.dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
        self.dataset_config = json.loads(
            (self.root / self.dataset_manifest["config"]).read_text(encoding="utf-8")
        )
        self.mask_manifest = json.loads((self.root / masks_manifest_rel).read_text(encoding="utf-8"))
        if self.dataset_manifest["status"] != "built_candidate_v1":
            raise ValueError("Unexpected processed dataset status")
        if self.mask_manifest["source_dataset_sha256"] != self.dataset_manifest["output_sha256"]:
            raise ValueError("Mask manifest points to a different processed dataset")
        if sha256(self.root / self.dataset_manifest["output_csv"]) != self.dataset_manifest["output_sha256"]:
            raise ValueError("Processed dataset SHA-256 mismatch")
        if sha256(self.root / self.mask_manifest["mask_config"]) != self.mask_manifest["mask_config_sha256"]:
            raise ValueError("Mask config SHA-256 mismatch")

        self.codes = list(self.dataset_config["channels"])
        self.scaling_candidate = scaling_candidate
        self.scaling_parameters = None
        if scaling_candidate is not None:
            scaling_config_path = self.root / scaling_config_rel
            scaling_config = json.loads(scaling_config_path.read_text(encoding="utf-8"))
            if scaling_config.get("source_dataset_sha256") != self.dataset_manifest["output_sha256"]:
                raise ValueError("Scaling config points to a different processed dataset")
            if scaling_config.get("status") != "candidate_v1":
                raise ValueError("Unexpected scaling config status")
            if scaling_config.get("channel_order") != self.codes:
                raise ValueError("Scaling channel order does not match dataset config")
            if not scaling_config.get("missing_values_remain_nan") or scaling_config.get("clipping") is not False:
                raise ValueError("Scaling config must preserve NaNs and avoid clipping")
            if scaling_config.get("model_input_fill_policy") != {
                "operation": "replace_unavailable_scaled_inputs",
                "value": 0.0,
                "applied_after_scaling": True,
                "availability_masks_remain_separate": True,
            }:
                raise ValueError("Unexpected model input fill policy")
            if "train split target values only" not in scaling_config.get("fit_scope", ""):
                raise ValueError("Scaling parameters were not fitted on train targets only")
            if scaling_candidate not in scaling_config["candidates"]:
                raise ValueError(f"Unknown scaling candidate: {scaling_candidate}")
            self.scaling_parameters = scaling_config["candidates"][scaling_candidate]
        self.grid_start = parse_utc(self.dataset_config["grid_start_utc"])
        self.step_minutes = int(self.dataset_config["reference_interval_minutes"])
        row_count = int(self.dataset_manifest["row_count"])
        channel_count = len(self.codes)
        self.targets = np.full((row_count, channel_count), np.nan, dtype=np.float64)
        self.target_mask = np.zeros((row_count, channel_count), dtype=np.bool_)
        self.source_observed_mask = np.zeros((row_count, channel_count), dtype=np.bool_)

        rows_read = 0
        with (self.root / self.dataset_manifest["output_csv"]).open(newline="", encoding="utf-8") as handle:
            for row_index, row in enumerate(csv.DictReader(handle)):
                if row_index >= row_count:
                    raise ValueError("Processed dataset has more rows than its manifest")
                for channel_index, code in enumerate(self.codes):
                    self.source_observed_mask[row_index, channel_index] = row[f"{code}_observed"] == "1"
                    eligible = row[f"{code}_target_mask"] == "1"
                    self.target_mask[row_index, channel_index] = eligible
                    raw_target = row[f"{code}_target_value"]
                    if eligible:
                        if raw_target == "":
                            raise ValueError(f"Eligible target is blank at source row {row_index}, channel {code}")
                        self.targets[row_index, channel_index] = float(raw_target)
                    elif raw_target != "":
                        raise ValueError(f"Ineligible target has a value at source row {row_index}, channel {code}")
                rows_read = row_index + 1
        if rows_read != row_count:
            raise ValueError(f"Processed dataset row count mismatch: expected {row_count}, read {rows_read}")
        self.targets.flags.writeable = False
        self.target_mask.flags.writeable = False
        self.source_observed_mask.flags.writeable = False

        split_info = self.mask_manifest["examples_by_split"][split]
        examples_path = self.root / split_info["path"]
        if sha256(examples_path) != split_info["sha256"]:
            raise ValueError(f"Mask JSONL SHA-256 mismatch: {examples_path}")
        self.examples = [json.loads(line) for line in examples_path.read_text(encoding="utf-8").splitlines() if line]
        if len(self.examples) != split_info["example_count"]:
            raise ValueError("Mask JSONL example count mismatch")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, object]:
        record = self.examples[index]
        window_start = parse_utc(record["window_start_utc"])
        delta_seconds = (window_start - self.grid_start).total_seconds()
        step_seconds = self.step_minutes * 60
        global_start = int(delta_seconds // step_seconds)
        if delta_seconds != global_start * step_seconds:
            raise ValueError(f"Window start is off-grid: {record['window_start_utc']}")
        window_steps = int(record["window_steps"])
        global_end = global_start + window_steps
        if global_start < 0 or global_end > len(self.targets):
            raise ValueError(f"Window lies outside processed dataset: {record['example_id']}")

        targets = self.targets[global_start:global_end]
        target_mask = self.target_mask[global_start:global_end]
        observed = self.source_observed_mask[global_start:global_end]
        artificial = np.zeros(targets.shape, dtype=np.bool_)
        mask_start = parse_utc(record["mask_start_utc"])
        mask_delta_seconds = (mask_start - window_start).total_seconds()
        mask_offset = int(mask_delta_seconds // step_seconds)
        if mask_delta_seconds != mask_offset * step_seconds:
            raise ValueError(f"Mask start is off-grid: {record['example_id']}")
        mask_end = mask_offset + int(record["masked_steps_per_channel"])
        if mask_offset < 0 or mask_end > window_steps:
            raise ValueError(f"Mask lies outside window: {record['example_id']}")
        for code in record["parameter_codes"]:
            channel_index = self.codes.index(code)
            artificial[mask_offset:mask_end, channel_index] = True
        if np.any(artificial & ~target_mask):
            raise ValueError(f"Artificial mask hides an ineligible target: {record['example_id']}")

        input_mask = target_mask & ~artificial
        loss_mask = target_mask & artificial
        inputs = targets.copy()
        inputs[~input_mask] = np.nan
        sample = {
            "metadata": record,
            "channel_codes": tuple(self.codes),
            "input_values": inputs,
            "target_values": targets,
            "target_mask": target_mask,
            "source_observed_mask": observed,
            "natural_missing_mask": ~observed,
            "quality_excluded_mask": observed & ~target_mask,
            "artificial_mask": artificial,
            "input_mask": input_mask,
            "loss_mask": loss_mask,
        }
        if self.scaling_parameters is not None:
            scaled_inputs = np.full(inputs.shape, np.nan, dtype=np.float64)
            scaled_targets = np.full(targets.shape, np.nan, dtype=np.float64)
            for channel_index, code in enumerate(self.codes):
                parameters = self.scaling_parameters[code]
                transform = parameters["transform"]
                for raw_array, scaled_array in ((inputs[:, channel_index], scaled_inputs[:, channel_index]), (targets[:, channel_index], scaled_targets[:, channel_index])):
                    finite = np.isfinite(raw_array)
                    values = raw_array[finite]
                    if transform == "log1p":
                        if np.any(values < 0):
                            raise ValueError(f"log1p received negative values for channel {code}")
                        values = np.log1p(values)
                    elif transform != "identity":
                        raise ValueError(f"Unsupported transform {transform!r} for channel {code}")
                    scaled_array[finite] = (values - parameters["center"]) / parameters["scale"]
            sample["scaled_input_values"] = scaled_inputs
            sample["scaled_target_values"] = scaled_targets
            filled_inputs = scaled_inputs.copy()
            filled_inputs[~input_mask] = 0.0
            sample["filled_scaled_input_values"] = filled_inputs
            sample["scaling_candidate"] = self.scaling_candidate
        return sample
