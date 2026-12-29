#!/usr/bin/env python3
"""Aggregate final data-engineering gates into one reproducible readiness report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pilot import parse_timestamp


def load_json(path: Path, errors: list[str], label: str):
    if not path.exists():
        errors.append(f"Missing {label}: {path}")
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - validation must report malformed artifacts cleanly
        errors.append(f"Invalid JSON in {label}: {path} ({exc})")
        return {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default="configs/data_engineering/multistation_pretraining_plan_v1.json")
    parser.add_argument("--split-config", default="configs/data_engineering/station_split_multistation_v1.json")
    parser.add_argument("--split-manifest", default="data/processed/multistation_v1/manifest.json")
    parser.add_argument("--split-validation", default="data/processed/multistation_v1/split_validation.json")
    parser.add_argument("--mask-config", default="configs/data_engineering/mask_scenarios_multistation_v1.json")
    parser.add_argument("--mask-manifest", default="data/processed/masks_multistation_v1/manifest.json")
    parser.add_argument("--mask-validation", default="data/processed/masks_multistation_v1/validation.json")
    parser.add_argument("--mask-support", default="data/interim/station_inventory/multistation_mask_support_v1.json")
    parser.add_argument("--output", default="data/processed/multistation_v1/readiness.json")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    errors = []
    warnings = []
    plan = load_json(root / args.plan, errors, "multistation plan")
    split_config = load_json(root / args.split_config, errors, "station split config")
    split_manifest = load_json(root / args.split_manifest, errors, "station split manifest")
    split_validation = load_json(root / args.split_validation, errors, "station split validation")
    mask_config = load_json(root / args.mask_config, errors, "mask config")
    mask_manifest = load_json(root / args.mask_manifest, errors, "mask manifest")
    mask_validation = load_json(root / args.mask_validation, errors, "mask validation")
    mask_support = load_json(root / args.mask_support, errors, "mask support EDA")

    queue = plan.get("full_archive_candidate_queue", {})
    archive_ids = set(queue.get("archive_station_ids", []))
    completed_ids = set(queue.get("completed_archive_station_ids", []))
    if archive_ids != completed_ids:
        errors.append("Not all configured candidate archive downloads are complete")
    if queue.get("remaining_archive_station_ids"):
        errors.append("Archive queue still has remaining stations")
    if queue.get("active_archive_workers") or queue.get("in_progress_archive_station_ids"):
        errors.append("An archive worker is still active")

    station_candidates = {item.get("station_id"): item for item in plan.get("station_candidates", [])}
    archive_audits = []
    for station_id in sorted(archive_ids):
        candidate = station_candidates.get(station_id, {})
        review = candidate.get("full_archive_review", {})
        audit_relative = (
            review.get("archive_audit_report")
            or review.get("archive_boundary_audit_report")
            or review.get("archive_audit")
            or candidate.get("partial_full_archive_review", {}).get("archive_boundary_audit_report")
        )
        if not audit_relative:
            errors.append(f"No archive boundary audit is recorded for {station_id}")
            continue
        audit = load_json(root / audit_relative, errors, f"archive audit for {station_id}")
        if audit.get("status") != "passed":
            errors.append(f"Archive boundary audit did not pass for {station_id}")
        archive_audits.append({"station_id": station_id, "audit": audit_relative, "status": audit.get("status")})

    processed_candidate_ids = set(queue.get("candidate_processed_station_ids", []))
    processed_candidate_validations = []
    for station_id in sorted(processed_candidate_ids):
        folder = root / "data" / "processed" / "stations" / station_id
        csv_files = sorted(folder.glob("*.csv"))
        validation_files = sorted(folder.glob("*_validation.json"))
        manifest_files = sorted(folder.glob("*.manifest.json"))
        if len(csv_files) != 1 or len(manifest_files) != 1 or len(validation_files) != 1:
            errors.append(f"Expected one candidate CSV, manifest, and validation for {station_id}")
            continue
        validation = load_json(validation_files[0], errors, f"processed candidate validation for {station_id}")
        if validation.get("status") != "passed":
            errors.append(f"Processed candidate validator did not pass for {station_id}")
        processed_candidate_validations.append({
            "station_id": station_id,
            "csv": str(csv_files[0].relative_to(root)),
            "manifest": str(manifest_files[0].relative_to(root)),
            "validation": str(validation_files[0].relative_to(root)),
            "validation_status": validation.get("status"),
        })

    if split_config.get("status") != "frozen_v1":
        errors.append("Station split config is not frozen")
    if mask_config.get("status") != "frozen_v1":
        errors.append("Mask scenario config is not frozen")
    if split_validation.get("status") != "passed":
        errors.append("Station split validator did not pass")
    if mask_validation.get("status") != "passed":
        errors.append("Mask manifest validator did not pass")
    if split_manifest.get("status") != "built_station_split_v1":
        errors.append("Frozen station split manifest is missing")
    if mask_manifest.get("status") != "generated_multistation_masks_v1":
        errors.append("Frozen multistation mask manifest is missing")
    if mask_support.get("status") != "diagnostic_frozen_split":
        errors.append("Mask support report does not reference the frozen split")

    core_ids = set(split_config.get("primary_split", {}).get("core_station_ids", []))
    if len(core_ids) < 6:
        errors.append("Frozen split has fewer than six core stations")
    if len(split_manifest.get("stations", [])) != 7:
        errors.append("Expected five train contributors, one validation station, and one final-test station")

    natural_gap_reports = []
    joint_gap_reports = []
    for station in split_config.get("primary_split", {}).get("train", []):
        station_id = station["station_id"]
        station_manifest = next((item for item in split_manifest.get("stations", []) if item["station_id"] == station_id), {})
        csv_hash = station_manifest.get("output_sha256")
        if not csv_hash:
            errors.append(f"No frozen split dataset hash for training station {station_id}")
            continue
        analysis_dir = root / "data" / "interim" / "stations" / station_id / "analysis"
        gap_path = analysis_dir / "natural_gap_eda_multistation_train_v1.json"
        joint_path = analysis_dir / "joint_gap_eda_multistation_train_v1.json"
        gap = load_json(gap_path, errors, f"train natural-gap EDA for {station_id}")
        joint = load_json(joint_path, errors, f"train joint-gap EDA for {station_id}")
        if gap.get("dataset_csv_sha256") != csv_hash:
            errors.append(f"Train natural-gap EDA source hash mismatch for {station_id}")
        if joint.get("dataset_csv_sha256") != csv_hash:
            errors.append(f"Train joint-gap EDA source hash mismatch for {station_id}")
        if gap.get("selected_splits") != ["train"] or joint.get("selected_splits") != ["train"]:
            errors.append(f"Train EDA includes an unexpected split for {station_id}")
        natural_gap_reports.append(str(gap_path.relative_to(root)))
        joint_gap_reports.append(str(joint_path.relative_to(root)))

    heldout_cluster_counts = mask_validation.get("heldout_cluster_support", {})
    low_cluster_tasks = [
        {"task": key, **value}
        for key, value in heldout_cluster_counts.items()
        if value.get("cluster_count", 0) < 10
    ]
    if low_cluster_tasks:
        warnings.append(f"{len(low_cluster_tasks)} held-out tasks have fewer than 10 clusters; confidence intervals must be withheld for those tasks")

    if plan.get("training_performed") is not False or mask_manifest.get("model_training_performed") is not False:
        errors.append("Model training is recorded as performed during data engineering")
    colorado = station_candidates.get("USGS-09380000", {})
    if "USGS-09380000" in core_ids or "USGS-09380000" in {item["station_id"] for item in split_manifest.get("stations", [])}:
        errors.append("Colorado challenge candidate is incorrectly in the primary core split")
    if colorado.get("full_archive_review", {}).get("processed_candidate_validation"):
        colorado_validation = load_json(root / colorado["full_archive_review"]["processed_candidate_validation"], errors, "Colorado challenge validator")
        if colorado_validation.get("status") != "passed":
            errors.append("Colorado challenge candidate validation did not pass")
    warnings.append("USGS-04067500 (Wisconsin) is excluded from 15-minute v1 because its 5-minute source cadence has no approved aggregation rule; raw data remain archived.")
    warnings.append("30-day stress masks are excluded because held-out independent window support is insufficient; the frozen long-gap range is 14–17 days.")

    result = {
        "readiness_id": "multistation_data_engineering_readiness_v1",
        "status": "passed_for_model_development" if not errors else "failed",
        "created_at_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(timespec="seconds"),
        "project_objective": plan.get("project_objective"),
        "archive_station_count": len(archive_ids),
        "archive_record_count": queue.get("total_archived_channel_records"),
        "archive_audits": archive_audits,
        "processed_candidate_validation_count": len(processed_candidate_validations),
        "processed_candidate_validations": processed_candidate_validations,
        "frozen_split_manifest": args.split_manifest,
        "split_validation": args.split_validation,
        "core_station_count": len(core_ids),
        "station_count_by_role": split_manifest.get("station_count_by_role"),
        "train_natural_gap_eda_reports": natural_gap_reports,
        "train_joint_gap_eda_reports": joint_gap_reports,
        "mask_support_report": args.mask_support,
        "mask_manifest": args.mask_manifest,
        "mask_validation": args.mask_validation,
        "mask_examples_by_split": mask_validation.get("example_count_by_split"),
        "heldout_task_count_below_10_clusters": len(low_cluster_tasks),
        "model_training_performed": False,
        "errors": errors,
        "warnings": warnings,
    }
    output_path = root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "archive_station_count": result["archive_station_count"],
        "processed_candidate_validation_count": result["processed_candidate_validation_count"],
        "core_station_count": result["core_station_count"],
        "mask_examples_by_split": result["mask_examples_by_split"],
        "error_count": len(errors),
        "warning_count": len(warnings),
        "output": str(output_path.relative_to(root)),
    }, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
