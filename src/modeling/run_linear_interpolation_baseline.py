"""Create a validation-only physical-unit interpolation baseline artifact."""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

from multistation_dataset import (
    CHANNEL_CODES,
    MultistationMaskedDataset,
    parse_utc,
    resolve_project_path,
    sha256,
)
from score_multistation_predictions import CONTRACT_ID, PREDICTION_COLUMNS


SPLIT_MANIFEST_REL = "data/processed/multistation_v1/manifest.json"
MASK_MANIFEST_REL = "data/processed/masks_multistation_v1/manifest.json"
SCALER_REPORT_REL = "data/interim/modeling/multistation_train_scaler_candidates_v1.json"


def _load_train_medians(root: Path, split_manifest: dict) -> tuple[dict[str, float], dict[str, str]]:
    report_path = resolve_project_path(root, SCALER_REPORT_REL)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "candidate_only_unselected" or report.get("role_used_for_fit") != "train":
        raise ValueError("A train-only candidate scaler report is required for the rare no-context fallback")
    train_hashes = {
        item["station_id"]: item["output_sha256"]
        for item in split_manifest["stations"]
        if item["role"] == "train"
    }
    if report.get("source_csv_sha256_by_station") != train_hashes:
        raise ValueError("Train scaler candidate report points to different source CSVs")
    medians = {
        code: float(report["pooled_train_statistics"][code]["median"])
        for code in CHANNEL_CODES
    }
    return medians, train_hashes


def run(root: Path, window_family: str, output_dir: Path) -> dict:
    if window_family not in {"short", "medium", "long"}:
        raise ValueError(f"Unknown window family: {window_family}")
    root = root.resolve()
    split_manifest = json.loads(resolve_project_path(root, SPLIT_MANIFEST_REL).read_text(encoding="utf-8"))
    mask_manifest = json.loads(resolve_project_path(root, MASK_MANIFEST_REL).read_text(encoding="utf-8"))
    dataset = MultistationMaskedDataset(root, "validation")
    fallback_medians, train_hashes = _load_train_medians(root, split_manifest)

    examples = [
        (index, station_id, record)
        for index, (station_id, record) in enumerate(dataset.examples)
        if record["window_family"] == window_family
    ]
    examples.sort(key=lambda item: (item[1], item[2]["example_id"]))
    if not examples:
        raise ValueError(f"No validation examples for family {window_family}")

    output_dir = output_dir if output_dir.is_absolute() else resolve_project_path(root, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / f"linear_interpolation_validation_{window_family}_v1.csv"
    metadata_path = output_dir / f"linear_interpolation_validation_{window_family}_v1.meta.json"
    fallback_counts = {code: 0 for code in CHANNEL_CODES}
    prediction_count = 0

    with predictions_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(PREDICTION_COLUMNS)
        for _, station_id, record in examples:
            station = dataset.stations[station_id]
            window_start = parse_utc(record["window_start_utc"])
            mask_start = parse_utc(record["mask_start_utc"])
            step_seconds = station.interval_minutes * 60
            window_delta = (window_start - station.grid_start_utc).total_seconds()
            mask_delta = (mask_start - station.grid_start_utc).total_seconds()
            if window_delta % step_seconds or mask_delta % step_seconds:
                raise ValueError(f"Off-grid baseline example {record['example_id']}")
            window_start_index = int(window_delta // step_seconds)
            mask_start_index = int(mask_delta // step_seconds)
            block_steps = int(record["masked_steps_per_channel"])
            mask_end_index = mask_start_index + block_steps
            window_end_index = window_start_index + int(record["window_steps"])
            masked_codes = set(record["parameter_codes"])
            boundaries: dict[str, tuple[int | None, int | None]] = {}

            for code in record["parameter_codes"]:
                channel_index = CHANNEL_CODES.index(code)
                eligible = station.eligible_by_channel[channel_index]
                left = next(
                    (idx for idx in range(mask_start_index - 1, window_start_index - 1, -1) if eligible[idx]),
                    None,
                )
                right = next(
                    (idx for idx in range(mask_end_index, window_end_index) if eligible[idx]),
                    None,
                )
                boundaries[code] = (left, right)

            for offset in range(block_steps):
                target_index = mask_start_index + offset
                timestamp = (mask_start + timedelta(seconds=offset * step_seconds)).isoformat(timespec="seconds")
                timestamp = timestamp.replace("+00:00", "Z")
                for code in CHANNEL_CODES:
                    if code not in masked_codes:
                        continue
                    channel_index = CHANNEL_CODES.index(code)
                    values = station.targets_by_channel[channel_index]
                    left, right = boundaries[code]
                    if left is not None and right is not None:
                        fraction = (target_index - left) / (right - left)
                        prediction = values[left] + fraction * (values[right] - values[left])
                    elif left is not None:
                        prediction = values[left]
                    elif right is not None:
                        prediction = values[right]
                    else:
                        prediction = fallback_medians[code]
                        fallback_counts[code] += 1
                    if not math.isfinite(prediction):
                        raise ValueError(f"Baseline produced a nonfinite prediction for {record['example_id']} {code}")
                    writer.writerow([station_id, record["example_id"], timestamp, code, format(prediction, ".17g")])
                    prediction_count += 1

    source_hashes = {
        station_id: station.source_csv_sha256
        for station_id, station in dataset.stations.items()
    }
    mask_hashes = {
        item["station_id"]: item["sha256"]
        for item in mask_manifest["station_outputs"]
        if item["station_id"] in dataset.stations
    }
    metadata = {
        "prediction_artifact_contract_id": CONTRACT_ID,
        "split_id": dataset.split_manifest["split_id"],
        "mask_plan_id": dataset.mask_manifest["mask_plan_id"],
        "role": "validation",
        "window_family": window_family,
        "channel_order": list(CHANNEL_CODES),
        "source_csv_sha256_by_station": source_hashes,
        "mask_jsonl_sha256_by_station": mask_hashes,
        "split_manifest_sha256": sha256(root / SPLIT_MANIFEST_REL),
        "mask_manifest_sha256": sha256(root / MASK_MANIFEST_REL),
        "mask_config_sha256": dataset.mask_manifest["mask_config_sha256"],
        "scaler_id": "none_physical_units_train_median_fallback",
        "model_run_id": f"linear_interpolation_baseline_v1_{window_family}",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "baseline_id": "nearest_visible_boundary_linear_interpolation_v1",
        "boundary_fallback": "one_sided_persistence_then_train_pooled_median",
        "fallback_prediction_count_by_channel": fallback_counts,
        "train_source_csv_sha256_by_station": train_hashes,
        "prediction_csv_sha256": sha256(predictions_path),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "status": "predictions_written",
        "role": "validation",
        "window_family": window_family,
        "example_count": len(examples),
        "prediction_count": prediction_count,
        "fallback_prediction_count_by_channel": fallback_counts,
        "predictions": str(predictions_path.relative_to(root)),
        "metadata": str(metadata_path.relative_to(root)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--window-family", choices=("short", "medium", "long"), required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/interim/modeling/predictions"))
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.window_family, args.output_dir), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
