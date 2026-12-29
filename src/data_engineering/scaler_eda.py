#!/usr/bin/env python3
"""Summarize train-only target distributions for leakage-safe scaling design."""

from __future__ import annotations

import argparse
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-manifest", default="data/processed/smith_creek_15min_v1.manifest.json")
    parser.add_argument("--output", default="data/interim/stations/USGS-01632900/analysis/train_only_scaler_eda.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    dataset_manifest = json.loads((root / args.dataset_manifest).read_text(encoding="utf-8"))
    config = json.loads((root / dataset_manifest["config"]).read_text(encoding="utf-8"))
    data_path = root / dataset_manifest["output_csv"]
    if sha256(data_path) != dataset_manifest["output_sha256"]:
        parser.error("Processed dataset SHA-256 mismatch")

    values = {code: [] for code in config["channels"]}
    with data_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] != "train":
                continue
            for code in values:
                if row[f"{code}_target_mask"] == "1":
                    values[code].append(float(row[f"{code}_target_value"]))

    summaries = {}
    for code, channel_values in values.items():
        array = np.asarray(channel_values, dtype=np.float64)
        summaries[code] = {
            "name": config["channels"][code]["name"],
            "unit": config["channels"][code]["unit"],
            "eligible_train_count": int(array.size),
            "min": float(np.min(array)),
            "p001": float(np.quantile(array, 0.001)),
            "p01": float(np.quantile(array, 0.01)),
            "p25": float(np.quantile(array, 0.25)),
            "median": float(np.quantile(array, 0.5)),
            "mean": float(np.mean(array)),
            "std_population": float(np.std(array)),
            "p75": float(np.quantile(array, 0.75)),
            "p99": float(np.quantile(array, 0.99)),
            "p999": float(np.quantile(array, 0.999)),
            "max": float(np.max(array)),
            "iqr": float(np.quantile(array, 0.75) - np.quantile(array, 0.25)),
        }

    result = {
        "status": "eda_only",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_id": dataset_manifest["dataset_id"],
        "source_dataset": dataset_manifest["output_csv"],
        "source_dataset_sha256": dataset_manifest["output_sha256"],
        "fit_scope": "train split only, target_mask=1 only",
        "quantile_method": "numpy default linear quantile",
        "channels": summaries,
        "decisions": {
            "scaler_selected": False,
            "clipping_applied": False,
            "log_transform_applied": False,
            "validation_or_test_used_for_fit": False,
            "model_training_performed": False,
        },
    }
    output_path = root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
