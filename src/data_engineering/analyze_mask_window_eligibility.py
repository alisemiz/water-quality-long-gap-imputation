#!/usr/bin/env python3
"""Compare strict full-window eligibility with blackout-target-only eligibility."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

STEPS_PER_DAY = 96


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-manifest", default="data/processed/smith_creek_15min_v1.manifest.json")
    parser.add_argument("--mask-config", default="configs/data_engineering/mask_scenarios_v1.json")
    parser.add_argument("--output", default="data/interim/stations/USGS-01632900/analysis/mask_eligibility_comparison_v1.json")
    parser.add_argument("--splits", default="train,validation,test", help="Comma-separated split names to include from the dataset.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    dataset_manifest = json.loads((root / args.dataset_manifest).read_text(encoding="utf-8"))
    dataset_config = json.loads((root / dataset_manifest["config"]).read_text(encoding="utf-8"))
    mask_config = json.loads((root / args.mask_config).read_text(encoding="utf-8"))
    selected_splits = {name.strip() for name in args.splits.split(",") if name.strip()}
    codes = list(dataset_config["channels"])

    eligible: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    with (root / dataset_manifest["output_csv"]).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            split = row["split"]
            if split in selected_splits:
                for code in codes:
                    eligible[split][code].append(row[f"{code}_target_mask"] == "1")

    split_stats = {}
    for split, channel_flags in eligible.items():
        row_count = len(next(iter(channel_flags.values())))
        prefixes = {}
        for code, flags in channel_flags.items():
            prefix = [0]
            for flag in flags:
                prefix.append(prefix[-1] + int(flag))
            prefixes[code] = prefix
        split_stats[split] = {
            "grid_steps": row_count,
            "strict_full_window_candidates_1d_stride": {},
            "target_only_candidates_1d_stride": {},
            "target_only_nonoverlap_greedy_15min_scan": {},
        }
        for family in mask_config["window_families"]:
            days = family["window_days"]
            window_steps = days * STEPS_PER_DAY
            max_start = row_count - window_steps
            starts = range(0, max_start + 1, STEPS_PER_DAY)
            strict = 0
            pattern_counts = {
                f"{pattern['id']}__{block_days}d": 0
                for pattern in family["mask_patterns"]
                for block_days in family["block_days"]
            }
            for start in starts:
                if all(prefixes[code][start + window_steps] - prefixes[code][start] == window_steps for code in codes):
                    strict += 1
                for pattern in family["mask_patterns"]:
                    masked_codes = pattern["parameter_codes"]
                    for block_days in family["block_days"]:
                        block_steps = block_days * STEPS_PER_DAY
                        mask_offset = (window_steps - block_steps) // 2
                        mask_start = start + mask_offset
                        mask_end = mask_start + block_steps
                        if all(
                            prefixes[code][mask_end] - prefixes[code][mask_start] == block_steps
                            for code in masked_codes
                        ):
                            pattern_counts[f"{pattern['id']}__{block_days}d"] += 1
            split_stats[split]["target_only_nonoverlap_greedy_15min_scan"][f"{days}_day"] = {}
            for pattern in family["mask_patterns"]:
                for block_days in family["block_days"]:
                    block_steps = block_days * STEPS_PER_DAY
                    mask_offset = (window_steps - block_steps) // 2
                    key = f"{pattern['id']}__{block_days}d"
                    count = 0
                    next_allowed_start = 0
                    if split != "train":
                        for start in range(max_start + 1):
                            if start < next_allowed_start:
                                continue
                            mask_start = start + mask_offset
                            mask_end = mask_start + block_steps
                            if all(
                                prefixes[code][mask_end] - prefixes[code][mask_start] == block_steps
                                for code in pattern["parameter_codes"]
                            ):
                                count += 1
                                next_allowed_start = start + window_steps
                    split_stats[split]["target_only_nonoverlap_greedy_15min_scan"][f"{days}_day"][key] = count
            if split == "train":
                split_stats[split]["target_only_nonoverlap_greedy_15min_scan"][f"{days}_day"] = None
            split_stats[split]["strict_full_window_candidates_1d_stride"][f"{days}_day"] = strict
            split_stats[split]["target_only_candidates_1d_stride"][f"{days}_day"] = pattern_counts

    result = {
        "status": "diagnostic",
        "dataset_id": dataset_config["dataset_id"],
        "candidate_stride_days": 1,
        "requested_splits": sorted(selected_splits),
        "eligibility_comparison": {
            "strict": "all five channels target-eligible at every timestamp in the full window",
            "target_only": "only channels hidden by the synthetic mask must be target-eligible inside the blackout; natural gaps in context remain represented as missing",
            "evaluation_mask_position": "centered for comparison",
            "overlapping_windows": "1-day stride counts are candidates, not independent events; evaluation additionally reports greedily selected non-overlapping windows",
        },
        "splits": split_stats,
        "model_training_performed": False,
    }
    output_path = root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
