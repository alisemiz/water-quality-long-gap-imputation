"""Produce unselected scaler candidates from unique eligible multistation train cells."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path

from multistation_dataset import CHANNEL_CODES, MultistationMaskedDataset, resolve_project_path


def quantile(sorted_values: list[float], probability: float) -> float:
    """Linear quantile using the (n - 1) * p convention."""

    if not sorted_values:
        raise ValueError("Cannot compute a quantile from an empty value set")
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def summarize(values: list[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("A train channel has no eligible target values")
    values.sort()
    q1 = quantile(values, 0.25)
    median = quantile(values, 0.50)
    q3 = quantile(values, 0.75)
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "std_population": statistics.pstdev(values),
        "min": values[0],
        "p01": quantile(values, 0.01),
        "q1": q1,
        "median": median,
        "q3": q3,
        "iqr": q3 - q1,
        "p99": quantile(values, 0.99),
        "p999": quantile(values, 0.999),
        "max": values[-1],
    }


def _candidate_parameters(
    summaries: dict[str, dict],
    turbidity_log_summary: dict | None,
    turbidity_signed_log_summary: dict,
) -> dict:
    zscore = {}
    robust_iqr = {}
    log1p_robust_iqr = {}
    signed_log1p_robust_iqr = {}
    for code in CHANNEL_CODES:
        summary = summaries[code]
        if summary["std_population"] <= 0:
            raise ValueError(f"Cannot z-score constant train channel {code}")
        if summary["iqr"] <= 0:
            raise ValueError(f"Cannot robust-scale constant train channel {code}")
        zscore[code] = {
            "transform": "identity",
            "center": summary["mean"],
            "scale": summary["std_population"],
        }
        robust_iqr[code] = {
            "transform": "identity",
            "center": summary["median"],
            "scale": summary["iqr"],
        }
        log1p_robust_iqr[code] = dict(robust_iqr[code])
        signed_log1p_robust_iqr[code] = dict(robust_iqr[code])

    if turbidity_log_summary is not None:
        if turbidity_log_summary["iqr"] <= 0:
            raise ValueError("Cannot robust-scale log1p turbidity: train IQR is zero")
        log1p_robust_iqr["63680"] = {
            "transform": "log1p",
            "center": turbidity_log_summary["median"],
            "scale": turbidity_log_summary["iqr"],
        }

    candidates = {
        "zscore_global_pooled": {
            "status": "available",
            "parameters": zscore,
        },
        "robust_iqr_global_pooled": {
            "status": "available",
            "parameters": robust_iqr,
        },
    }
    if turbidity_log_summary is None:
        candidates["log1p_turbidity_robust_iqr"] = {
            "status": "excluded_negative_train_turbidity",
            "parameters": None,
        }
    else:
        candidates["log1p_turbidity_robust_iqr"] = {
            "status": "available",
            "parameters": log1p_robust_iqr,
        }
    if turbidity_signed_log_summary["iqr"] <= 0:
        raise ValueError("Cannot robust-scale signed-log1p turbidity: train IQR is zero")
    signed_log1p_robust_iqr["63680"] = {
        "transform": "signed_log1p",
        "center": turbidity_signed_log_summary["median"],
        "scale": turbidity_signed_log_summary["iqr"],
    }
    candidates["signed_log1p_turbidity_robust_iqr"] = {
        "status": "available",
        "parameters": signed_log1p_robust_iqr,
    }
    return candidates


def build_report(root: Path) -> dict:
    dataset = MultistationMaskedDataset(root, "train")
    station_stats: dict[str, dict] = {}
    pooled_stats: dict[str, dict] = {}

    for code_index, code in enumerate(CHANNEL_CODES):
        pooled_values: list[float] = []
        per_station = {}
        for station_id, station in dataset.stations.items():
            channel_values = [
                float(value)
                for value in station.targets_by_channel[code_index]
                if math.isfinite(value)
            ]
            if not channel_values:
                raise ValueError(f"No eligible train targets for {station_id} {code}")
            per_station[station_id] = summarize(channel_values)
            pooled_values.extend(channel_values)
        pooled_stats[code] = summarize(pooled_values)
        station_stats[code] = per_station

    turbidity_values = [
        float(value)
        for station in dataset.stations.values()
        for value in station.targets_by_channel[CHANNEL_CODES.index("63680")]
        if math.isfinite(value)
    ]
    negative_turbidity_count = sum(value < 0 for value in turbidity_values)
    log_turbidity_summary = None
    if negative_turbidity_count == 0:
        log_turbidity_summary = summarize([math.log1p(value) for value in turbidity_values])
    signed_log_turbidity_summary = summarize(
        [math.copysign(math.log1p(abs(value)), value) for value in turbidity_values]
    )

    station_hashes = {
        station_id: station.source_csv_sha256
        for station_id, station in dataset.stations.items()
    }
    return {
        "scaling_plan_id": "multistation_train_scaler_candidates_v1",
        "status": "candidate_only_unselected",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "role_used_for_fit": "train",
        "fit_scope": "unique eligible target cells in frozen train station CSVs only; no repeated masks",
        "pooling_policy": "global_pooled_by_eligible_cell_count",
        "channel_order": list(CHANNEL_CODES),
        "station_ids": list(dataset.stations),
        "source_csv_sha256_by_station": station_hashes,
        "eligible_counts_by_channel": {
            code: pooled_stats[code]["n"] for code in CHANNEL_CODES
        },
        "pooled_train_statistics": pooled_stats,
        "per_station_train_statistics": station_stats,
        "log1p_turbidity_domain_check": {
            "negative_eligible_train_values": negative_turbidity_count,
            "status": "nonnegative_train_targets" if negative_turbidity_count == 0 else "negative_train_targets_found",
            "statistics_in_log1p_space": log_turbidity_summary,
            "statistics_in_signed_log1p_space": signed_log_turbidity_summary,
        },
        "candidates": _candidate_parameters(pooled_stats, log_turbidity_summary, signed_log_turbidity_summary),
        "selected_candidate": None,
        "clipping": False,
        "validation_used_for_fit": False,
        "final_test_used": False,
        "model_training_performed": False,
        "notes": [
            "Candidates are fit artifacts only; validation comparison and final scaler selection remain pending.",
            "The global pooled policy weights each eligible train timestamp equally; per-station summaries expose site imbalance.",
            "Unavailable scaled inputs must be filled only after transformation and must retain separate masks.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/interim/modeling/multistation_train_scaler_candidates_v1.json"),
    )
    args = parser.parse_args()
    root = args.root.resolve()
    output_path = args.output if args.output.is_absolute() else resolve_project_path(root, args.output)
    report = build_report(root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": report["status"],
                "train_stations": report["station_ids"],
                "eligible_counts_by_channel": report["eligible_counts_by_channel"],
                "candidates": {key: value["status"] for key, value in report["candidates"].items()},
                "output": str(output_path.relative_to(root)),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
