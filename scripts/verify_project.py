"""Check the recorded experiment and optionally assemble the original offline demo."""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
PROTOTYPE = ROOT / "prototype"
RESULTS = ROOT / "results"
FINAL = RESULTS / "california"
SOURCE = ROOT / "src" / "modeling"
REPORTS = ROOT / "data" / "interim" / "modeling" / "reports"
MANIFEST_SHA256 = "0323ee2dfc38a668b2e034974d0e388b30471711c4a3a891c1998ec6804e3edb"


def checked(raw, expected, label):
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {label}")
    return raw


def member(name):
    """Resolve shared files once, without maintaining duplicate runtime sources."""
    if name.startswith("runtime/"):
        return (SOURCE / Path(name).name).read_bytes()
    if name == "reports/protocol.json":
        return (ROOT / "configs/modeling/four_arch_final_evaluation_protocol_v1.json").read_bytes()
    if name.startswith("reports/"):
        return (FINAL / Path(name).name).read_bytes()
    if name == "PROJE_SONUC_RAPORU.html":
        sys.path.insert(0, str(SOURCE))
        from prepare_project_delivery_v1 import report_html
        return report_html((PROTOTYPE / "PROJE_SONUC_RAPORU.md").read_text("utf-8")).encode()
    return (PROTOTYPE / name).read_bytes()


def check_bundle():
    raw = (PROTOTYPE / "bundle_manifest.json").read_bytes()
    files = {"bundle_manifest.json": checked(raw, MANIFEST_SHA256, "bundle manifest")}
    for name, digest in json.loads(raw)["file_sha256"].items():
        files[name] = checked(member(name), digest, name)
    freeze = json.loads(files["reports/final_freeze.json"])
    for group, key in (("multistation_v1", "split"), ("masks_multistation_v1", "mask")):
        path = ROOT / "data" / "processed" / group / "manifest.json"
        checked(path.read_bytes(), freeze[key + "_manifest_sha256"], group)
    report = json.loads(files["reports/report.json"])
    training = (REPORTS / "four_arch_full_training_v1/report.json").read_bytes()
    checked(training, report["training_report_sha256"], "training report")
    for record in json.loads(training)["records"]:
        name = "models/" + record["model"] + ".pt"
        checked(files[name], record["checkpoint_sha256"], name)
    protocols = {
        "four_arch_full_training": json.loads(training)["protocol_sha256"],
        "four_arch_final_evaluation": report["protocol_sha256"],
        "project_delivery_export": json.loads(raw)["protocol_sha256"],
    }
    sources = set()
    for stage, expected in protocols.items():
        path = ROOT / "configs/modeling" / f"{stage}_protocol_v1.json"
        protocol = json.loads(checked(path.read_bytes(), expected, stage))
        for name, digest in protocol["payload_dependency_sha256"].items():
            if name.startswith(("src/", "configs/")):
                checked((ROOT / name).read_bytes(), digest, name)
                sources.add(name)
    print(f"Verified {len(files)} delivery files, station and mask manifests, and training lineage.")
    print(f"Verified {len(sources)} source and configuration files from three protocols.")
    return files


def check_california():
    summary = json.loads((FINAL / "summary.json").read_text("utf-8"))
    scores = defaultdict(list)
    with (FINAL / "stratum_scores.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            scores[row["method"]].append(float(row["nmae"]))
    for method in summary["macro_by_method"]:
        group = scores[method["method"]]
        if len(group) != method["supported_channel_strata"] or not math.isclose(
            fmean(group), method["nmae"], abs_tol=1e-12, rel_tol=0
        ):
            raise ValueError(f"California score mismatch for {method['method']}")
        print(f"  {method['method']:<24} nMAE {fmean(group):.5f}")


def check_oxygen(table, method, stations, change, wins):
    """Compare the two methods on exactly the same single-channel gaps."""
    values = defaultdict(dict)
    with (RESULTS / table).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["scenario"] != "single" or row["method"] not in (method, "seasonal_var"):
                continue
            key = (row["station"], row["window"], float(row["fraction"]))
            if row["method"] in values[key]:
                raise ValueError(f"Duplicate observation in {table} at {key}")
            values[key][row["method"]] = float(row["nmae"])
    pairs = defaultdict(list)
    for (station, _, _), scores in values.items():
        pairs[station].append((scores[method], scores["seasonal_var"]))
    if len(pairs) != stations or any(len(rows) != 6 for rows in pairs.values()):
        raise ValueError(f"Unexpected station or mask count in {table}")
    means = []
    for rows in pairs.values():
        estimates, references = zip(*rows)
        means.append((fmean(estimates), fmean(references)))
    model, baseline = zip(*means)
    gain = 100 * (1 - fmean(model) / fmean(baseline))
    better = sum(a < b for a, b in means)
    if not math.isclose(gain, change, abs_tol=0.005) or better != wins:
        raise ValueError(f"Station comparison mismatch for {method}")
    print(f"  {method}: {gain:.2f}% lower mean nMAE than seasonal VAR, {better}/{stations} wins.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-demo", action="store_true", help="Write the verified bundle under dist/")
    args = parser.parse_args()
    files = check_bundle()
    check_california()
    check_oxygen("context_validation_v24_scores_rows.csv", "context", 13, 2.83, 9)
    check_oxygen("event_validation_v25_scores_rows.csv", "event", 7, 2.16, 4)
    if args.prepare_demo:
        folder = ROOT / "dist" / "CEVRE_PRO_DELIVERY"
        for name, raw in files.items():
            path = folder / name
            if path.exists() and path.read_bytes() != raw:
                raise FileExistsError(f"Different file already exists at {path}")
        for name, raw in files.items():
            path = folder / name
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as stream:
                    stream.write(raw)
        print("Ready: dist/CEVRE_PRO_DELIVERY")


if __name__ == "__main__":
    main()
