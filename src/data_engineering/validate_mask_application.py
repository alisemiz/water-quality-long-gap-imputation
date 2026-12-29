#!/usr/bin/env python3
"""Audit lazy mask application, source immutability, and target/input separation."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    from .masked_dataset import MaskedExampleDataset, sha256
except ImportError:
    from masked_dataset import MaskedExampleDataset, sha256


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/processed/masks_v1/manifest.json")
    parser.add_argument("--output", default="data/processed/masks_v1/application_validation.json")
    parser.add_argument("--scaling-candidate", default=None)
    parser.add_argument("--scaling-config", default="configs/data_engineering/scaling_candidates_v1.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    source_manifest_path = root / "data/processed/smith_creek_15min_v1.manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    source_path = root / source_manifest["output_csv"]
    source_hash_before = sha256(source_path)
    errors: list[str] = []
    examples_checked: Counter[str] = Counter()
    windows_checked: Counter[str] = Counter()
    artificial_cells: Counter[str] = Counter()
    target_cells: Counter[str] = Counter()
    max_inverse_error: dict[str, float] = {"train": 0.0, "validation": 0.0, "test": 0.0}

    for split in ("train", "validation", "test"):
        dataset = MaskedExampleDataset(
            root=root,
            split=split,
            masks_manifest_rel=args.manifest,
            scaling_candidate=args.scaling_candidate,
            scaling_config_rel=args.scaling_config,
        )
        for index in range(len(dataset)):
            sample = dataset[index]
            record = sample["metadata"]
            inputs = sample["input_values"]
            targets = sample["target_values"]
            target_mask = sample["target_mask"]
            artificial = sample["artificial_mask"]
            input_mask = sample["input_mask"]
            loss_mask = sample["loss_mask"]
            observed = sample["source_observed_mask"]
            natural_missing = sample["natural_missing_mask"]
            quality_excluded = sample["quality_excluded_mask"]

            if inputs.shape != targets.shape or inputs.shape != artificial.shape:
                errors.append(f"Shape mismatch: {record['example_id']}")
                break
            if not np.array_equal(input_mask, target_mask & ~artificial):
                errors.append(f"Input mask invariant failed: {record['example_id']}")
                break
            if not np.array_equal(loss_mask, target_mask & artificial):
                errors.append(f"Loss mask invariant failed: {record['example_id']}")
                break
            if not np.array_equal(natural_missing, ~observed) or not np.array_equal(quality_excluded, observed & ~target_mask):
                errors.append(f"Natural/quality missing distinction failed: {record['example_id']}")
                break
            if np.any(np.isfinite(inputs[artificial])):
                errors.append(f"Artificially masked input is visible: {record['example_id']}")
                break
            if np.any(np.isfinite(inputs[~target_mask])):
                errors.append(f"Target-ineligible value leaked to input: {record['example_id']}")
                break
            if not np.array_equal(inputs[input_mask], targets[input_mask]):
                errors.append(f"Visible input differs from target source: {record['example_id']}")
                break
            if np.any(~np.isfinite(targets[target_mask])):
                errors.append(f"Eligible target was lost: {record['example_id']}")
                break
            if int(artificial.sum()) != len(record["parameter_codes"]) * int(record["masked_steps_per_channel"]):
                errors.append(f"Artificial cell count mismatch: {record['example_id']}")
                break
            if args.scaling_candidate is not None:
                scaled_inputs = sample["scaled_input_values"]
                scaled_targets = sample["scaled_target_values"]
                filled_inputs = sample["filled_scaled_input_values"]
                if np.any(np.isfinite(scaled_inputs[~input_mask])) or np.any(np.isfinite(scaled_targets[~target_mask])):
                    errors.append(f"Scaling changed missing-value locations: {record['example_id']}")
                    break
                if np.any(filled_inputs[~input_mask] != 0.0) or not np.array_equal(filled_inputs[input_mask], scaled_inputs[input_mask]):
                    errors.append(f"Scaled zero-fill/input-mask invariant failed: {record['example_id']}")
                    break
                for channel_index, code in enumerate(sample["channel_codes"]):
                    parameters = dataset.scaling_parameters[code]
                    values = scaled_targets[target_mask[:, channel_index], channel_index]
                    restored = values * parameters["scale"] + parameters["center"]
                    if parameters["transform"] == "log1p":
                        restored = np.expm1(restored)
                    raw_values = targets[target_mask[:, channel_index], channel_index]
                    channel_error = float(np.max(np.abs(restored - raw_values))) if raw_values.size else 0.0
                    max_inverse_error[split] = max(max_inverse_error[split], channel_error)
            examples_checked[split] += 1
            windows_checked[f"{split}_{record['window_days']}d"] += 1
            artificial_cells[split] += int(artificial.sum())
            target_cells[split] += int(loss_mask.sum())

    source_hash_after = sha256(source_path)
    if source_hash_before != source_hash_after or source_hash_after != source_manifest["output_sha256"]:
        errors.append("Source processed CSV changed or failed its manifest SHA-256")
    result = {
        "status": "passed" if not errors else "failed",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "examples_checked": dict(examples_checked),
        "windowed_examples_by_split_and_family": dict(windows_checked),
        "artificial_cells_by_split": dict(artificial_cells),
        "scored_target_cells_by_split": dict(target_cells),
        "scaling_candidate": args.scaling_candidate,
        "scaled_input_fill_value": 0.0 if args.scaling_candidate is not None else None,
        "max_inverse_abs_error_by_split": dict(max_inverse_error),
        "source_dataset_sha256": source_hash_after,
        "source_dataset_modified": source_hash_before != source_hash_after,
        "errors": errors,
        "model_training_performed": False,
    }
    output_path = root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
