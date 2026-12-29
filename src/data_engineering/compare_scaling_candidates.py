#!/usr/bin/env python3
"""Compare leakage-safe train-only scaling candidates without changing data."""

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


def normalize_summary(raw: np.ndarray, transformed: np.ndarray, center: float, scale: float, transform: str) -> dict:
    normalized = (transformed - center) / scale
    if transform == "log1p":
        restored = np.expm1(normalized * scale + center)
    else:
        restored = normalized * scale + center
    return {
        "transform": transform,
        "center": center,
        "scale": scale,
        "normalized_p01": float(np.quantile(normalized, 0.01)),
        "normalized_median": float(np.quantile(normalized, 0.5)),
        "normalized_p99": float(np.quantile(normalized, 0.99)),
        "normalized_p999": float(np.quantile(normalized, 0.999)),
        "normalized_min": float(np.min(normalized)),
        "normalized_max": float(np.max(normalized)),
        "normalized_std": float(np.std(normalized)),
        "max_inverse_abs_error": float(np.max(np.abs(restored - raw))),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-manifest", default="data/processed/smith_creek_15min_v1.manifest.json")
    parser.add_argument("--output", default="data/interim/stations/USGS-01632900/analysis/scaling_candidate_comparison.json")
    parser.add_argument("--config-output", default="configs/data_engineering/scaling_candidates_v1.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    dataset_manifest = json.loads((root / args.dataset_manifest).read_text(encoding="utf-8"))
    config = json.loads((root / dataset_manifest["config"]).read_text(encoding="utf-8"))
    data_path = root / dataset_manifest["output_csv"]
    source_hash = sha256(data_path)
    if source_hash != dataset_manifest["output_sha256"]:
        parser.error("Processed dataset SHA-256 mismatch")

    values = {code: [] for code in config["channels"]}
    with data_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] != "train":
                continue
            for code in values:
                if row[f"{code}_target_mask"] == "1":
                    values[code].append(float(row[f"{code}_target_value"]))

    candidates = {"zscore": {}, "robust_iqr": {}, "log1p_turbidity_robust_iqr": {}}
    for code, raw_values in values.items():
        raw = np.asarray(raw_values, dtype=np.float64)
        q25, median, q75 = np.quantile(raw, [0.25, 0.5, 0.75])
        iqr = float(q75 - q25)
        mean = float(np.mean(raw))
        std = float(np.std(raw))
        candidates["zscore"][code] = normalize_summary(raw, raw, mean, std, "identity")
        candidates["robust_iqr"][code] = normalize_summary(raw, raw, float(median), iqr, "identity")

        if code == "63680":
            if np.any(raw < 0):
                parser.error("Turbidity contains negative values; log1p candidate is invalid")
            log_values = np.log1p(raw)
            log_q25, log_median, log_q75 = np.quantile(log_values, [0.25, 0.5, 0.75])
            candidates["log1p_turbidity_robust_iqr"][code] = normalize_summary(
                raw, log_values, float(log_median), float(log_q75 - log_q25), "log1p"
            )
        else:
            candidates["log1p_turbidity_robust_iqr"][code] = candidates["robust_iqr"][code]

    result = {
        "status": "eda_only",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_id": dataset_manifest["dataset_id"],
        "source_dataset": dataset_manifest["output_csv"],
        "source_dataset_sha256": source_hash,
        "fit_scope": "unique train split target values only; no validation/test or repeated masked windows",
        "candidates": candidates,
        "decisions": {
            "candidate_selected": False,
            "clipping_applied": False,
            "source_values_modified": False,
            "model_training_performed": False,
        },
    }
    output_path = root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    config_result = {
        "scaling_plan_id": "smith_creek_scaling_candidates_v1",
        "status": "candidate_v1",
        "dataset_id": dataset_manifest["dataset_id"],
        "source_dataset": dataset_manifest["output_csv"],
        "source_dataset_sha256": source_hash,
        "fit_scope": result["fit_scope"],
        "channel_order": list(config["channels"]),
        "candidates": candidates,
        "missing_values_remain_nan": True,
        "model_input_fill_policy": {
            "operation": "replace_unavailable_scaled_inputs",
            "value": 0.0,
            "applied_after_scaling": True,
            "availability_masks_remain_separate": True,
        },
        "clipping": False,
        "selected_candidate": None,
        "model_training_performed": False,
    }
    config_output = root / args.config_output
    config_output.parent.mkdir(parents=True, exist_ok=True)
    config_output.write_text(json.dumps(config_result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["candidate_config"] = str(config_output.relative_to(root))
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
