#!/usr/bin/env python3
"""Validate station-level role separation, source hashes, and minimum coverage."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-config", default="configs/data_engineering/station_split_multistation_v1.json")
    parser.add_argument("--manifest", default="data/processed/multistation_candidate_v1/manifest.json")
    parser.add_argument("--output", default="data/processed/multistation_candidate_v1/split_validation.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]

    config_path = root / args.split_config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    manifest_path = root / args.manifest
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors = []

    if manifest.get("split_id") != config.get("split_id"):
        errors.append("Split config ID differs from built split manifest")
    expected_status = "built_station_split_v1" if config.get("status") == "frozen_v1" else "built_station_split_candidate_v1"
    if manifest.get("status") != expected_status:
        errors.append(f"Unexpected built station-split manifest status; expected {expected_status}")

    role_entries = {}
    for role in ("train", "validation", "final_test"):
        for entry in config["primary_split"][role]:
            station_id = entry["station_id"]
            if station_id in role_entries:
                errors.append(f"Station assigned to multiple roles: {station_id}")
            role_entries[station_id] = (role, entry)

    core_ids = set(config["primary_split"]["core_station_ids"])
    if core_ids != {station_id for station_id, (_, entry) in role_entries.items() if entry["station_class"] == "core"}:
        errors.append("Declared core station IDs do not match core assignments in primary roles")

    requirements = config["minimum_requirements"]
    role_counts = {role: 0 for role in ("train", "validation", "final_test")}
    core_role_counts = {role: 0 for role in role_counts}
    core_train_states = set()
    seen_manifest_ids = set()
    manifest_stations = {item["station_id"]: item for item in manifest.get("stations", [])}

    for station_id, (role, entry) in role_entries.items():
        role_counts[role] += 1
        core = entry["station_class"] == "core"
        if core:
            core_role_counts[role] += 1
            if role == "train":
                core_train_states.add(entry["state"])
        built = manifest_stations.get(station_id)
        if built is None:
            errors.append(f"Built split manifest missing station {station_id}")
            continue
        if built.get("role") != role or built.get("station_class") != entry["station_class"]:
            errors.append(f"Role/class mismatch for {station_id}")
        source_manifest_path = root / entry["source_dataset_manifest"]
        source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
        if source_manifest.get("station_id") != station_id:
            errors.append(f"Source manifest station mismatch for {station_id}")
        if built.get("source_candidate_sha256") != source_manifest.get("output_sha256"):
            errors.append(f"Candidate source hash mismatch in split manifest for {station_id}")
        output_csv = root / built["output_csv"]
        output_manifest_path = root / built["dataset_manifest"]
        output_manifest = json.loads(output_manifest_path.read_text(encoding="utf-8"))
        actual_hash = sha256(output_csv)
        if actual_hash != output_manifest.get("output_sha256") or actual_hash != built.get("output_sha256"):
            errors.append(f"Role-labeled CSV hash mismatch for {station_id}")
        if output_manifest.get("station_id") != station_id:
            errors.append(f"Output dataset manifest station mismatch for {station_id}")
        if output_manifest.get("station_role") != role:
            errors.append(f"Output dataset manifest role mismatch for {station_id}")
        if output_manifest.get("row_count") != source_manifest.get("row_count"):
            errors.append(f"Role-labeled row count differs from source candidate for {station_id}")
        seen_manifest_ids.add(station_id)

    minimum_core = int(requirements["core_station_count"])
    if len(core_ids) < minimum_core:
        errors.append(f"Core station count {len(core_ids)} is below required {minimum_core}")
    if core_role_counts["train"] < int(requirements["core_train_station_count"]):
        errors.append("Too few core training stations")
    if len(core_train_states) < int(requirements["core_train_state_count"]):
        errors.append("Core training stations span too few states")
    if core_role_counts["validation"] < int(requirements["unseen_validation_station_count"]):
        errors.append("No eligible unseen core validation station")
    if core_role_counts["final_test"] < int(requirements["unseen_final_test_station_count"]):
        errors.append("No eligible unseen core final-test station")
    challenge_ids = {item["station_id"] for item in config.get("challenge_stations", [])}
    if challenge_ids & set(role_entries):
        errors.append("A challenge station is also assigned to a primary split role")
    if seen_manifest_ids != set(role_entries):
        errors.append("Built station-split station set differs from configured station assignments")

    result = {
        "split_id": config["split_id"],
        "status": "passed" if not errors else "failed",
        "split_config_status": config.get("status"),
        "station_count_by_role": role_counts,
        "core_station_count": len(core_ids),
        "core_station_count_by_role": core_role_counts,
        "core_training_states": sorted(core_train_states),
        "station_id_is_split_unit": True,
        "source_hashes_match": not any("hash" in error for error in errors),
        "errors": errors,
        "model_training_performed": False,
        "masks_generated": False,
    }
    output_path = root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
