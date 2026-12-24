#!/usr/bin/env python3
"""Build manifest + patient-level split for UNIFESP X-ray (Kaggle).

Two-level labels:
- label_fine: original 22 UNIFESP classes
- label_coarse: hackathon categories (Chest/Spine/Skull/Pelvis/Shoulder/Hand/Knee/Foot/Other)

Multi-label rule (default): drop rows where mapped coarse labels conflict; otherwise keep primary label.
Split is patient-level and stratified by dominant coarse label.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import random

FINE_LABELS = {
    "0": "Abdomen",
    "1": "Ankle",
    "2": "CervicalSpine",
    "3": "Chest",
    "4": "Clavicles",
    "5": "Elbow",
    "6": "Feet",
    "7": "Finger",
    "8": "Forearm",
    "9": "Hand",
    "10": "Hip",
    "11": "Knee",
    "12": "LowerLeg",
    "13": "LumbarSpine",
    "14": "Others",
    "15": "Pelvis",
    "16": "Shoulder",
    "17": "Sinus",
    "18": "Skull",
    "19": "Thigh",
    "20": "ThoracicSpine",
    "21": "Wrist",
}

FINE_TO_COARSE = {
    "Chest": "Chest",
    "CervicalSpine": "Spine",
    "ThoracicSpine": "Spine",
    "LumbarSpine": "Spine",
    "Skull": "Skull",
    "Sinus": "Skull",
    "Pelvis": "Pelvis",
    "Hip": "Pelvis",
    "Shoulder": "Shoulder",
    "Clavicles": "Shoulder",
    "Hand": "Hand",
    "Finger": "Hand",
    "Wrist": "Hand",
    "Forearm": "Hand",
    "Elbow": "Hand",
    "Knee": "Knee",
    "Feet": "Foot",
    "Ankle": "Foot",
    "LowerLeg": "Foot",
    "Abdomen": "Other",
    "Thigh": "Other",
    "Others": "Other",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", default=".")
    p.add_argument("--csv", default="data/raw/unifesp-png/train_df.csv")
    p.add_argument("--dicom-root", default="data/raw/unifesp-dicom/train")
    p.add_argument("--png-root", default="data/raw/unifesp-png/images/train")
    p.add_argument("--out", default="data/processed/manifest_xray_unifesp.csv")
    p.add_argument("--report", default="data/processed/manifest_xray_unifesp_report.json")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train", type=float, default=0.70)
    p.add_argument("--val", type=float, default=0.15)
    p.add_argument("--test", type=float, default=0.15)
    p.add_argument("--multi-label", choices=["drop_conflicting", "first", "drop_all"], default="drop_conflicting",
                   help="drop_conflicting: drop only rows whose coarse labels conflict (recommended).")
    return p.parse_args()


def main():
    args = parse_args()
    root = Path(args.project_root)
    csv_path = root / args.csv
    dicom_root = root / args.dicom_root
    png_root = root / args.png_root
    out = root / args.out
    report_path = root / args.report

    dicom_by_sop = {p.name: p for p in dicom_root.rglob("*.dcm")}
    png_by_sop = {p.name: p for p in png_root.rglob("*.png")}

    rows = list(csv.DictReader(open(csv_path, newline="", encoding="utf-8")))
    manifest = []
    dropped_multi = 0
    dropped_conflicting = 0
    missing_file = 0

    for r in rows:
        sop = r["SOPInstanceUID"].strip()
        target_raw = str(r.get("Target", "")).strip()
        parts = [p for p in target_raw.replace(",", " ").split() if p]
        if not parts:
            continue

        fine_labels = [FINE_LABELS.get(p, f"Unknown_{p}") for p in parts]
        coarse_labels = [FINE_TO_COARSE.get(fl, "Other") for fl in fine_labels]

        if len(parts) > 1:
            if args.multi_label == "drop_all":
                dropped_multi += 1
                continue
            if args.multi_label == "drop_conflicting" and len(set(coarse_labels)) > 1:
                dropped_conflicting += 1
                continue
            # 'first' or non-conflicting: keep primary

        label_fine = fine_labels[0]
        label_coarse = coarse_labels[0]

        dicom_name = sop + "-c.dcm"
        png_name = sop + "-c.png"
        dicom_path = dicom_by_sop.get(dicom_name)
        png_path = png_by_sop.get(png_name)
        path = dicom_path or png_path
        if path is None:
            missing_file += 1
            continue

        manifest.append({
            "path": str(path.relative_to(root)),
            "png_path": str(png_path.relative_to(root)) if png_path else "",
            "dicom_path": str(dicom_path.relative_to(root)) if dicom_path else "",
            "label": label_coarse,  # primary label for training
            "label_coarse": label_coarse,
            "label_fine": label_fine,
            "label_fine_all": "|".join(fine_labels),
            "label_coarse_all": "|".join(coarse_labels),
            "label_id_raw": parts[0],
            "target_raw": target_raw,
            "modality": "xray",
            "patient_id": str(r.get("PatientID", "")).strip() or f"unknown_{sop}",
            "study_id": str(r.get("StudyInstanceUID", "")).strip(),
            "series_id": str(r.get("SeriesInstanceUID", "")).strip(),
            "sop_instance_uid": sop,
            "photometric_interpretation": str(r.get("PhotometricInterpretation", "")).strip(),
            "body_part_examined_meta": str(r.get("BodyPartExamined", "")).strip(),
        })

    # patient-level stratified split by dominant coarse label
    assert abs(args.train + args.val + args.test - 1.0) < 1e-6
    rng = random.Random(args.seed)
    groups = {}
    for m in manifest:
        groups.setdefault(m["patient_id"], []).append(m)

    label_pats = {}
    for pid, items in groups.items():
        dom = Counter([i["label_coarse"] for i in items]).most_common(1)[0][0]
        label_pats.setdefault(dom, []).append(pid)
    for lbl in label_pats:
        rng.shuffle(label_pats[lbl])

    assign = {}
    for lbl, pats in label_pats.items():
        n = len(pats)
        n_train = round(n * args.train)
        n_val = round(n * args.val)
        n_test = n - n_train - n_val
        if n >= 3:
            if n_val == 0:
                n_val = 1; n_train = max(n_train - 1, 1)
            if n_test == 0:
                n_test = 1; n_train = max(n_train - 1, 1)
        split_list = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
        rng.shuffle(split_list)
        for pid, s in zip(pats, split_list):
            assign[pid] = s

    for m in manifest:
        m["split"] = assign[m["patient_id"]]

    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(manifest[0].keys()) if manifest else []
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(manifest)

    def counts(items, key):
        return dict(sorted(Counter([i[key] for i in items]).items()))

    split_counts = {}
    for s in ["train", "val", "test"]:
        items = [m for m in manifest if m["split"] == s]
        split_counts[s] = {
            "n": len(items),
            "patients": len(set(i["patient_id"] for i in items)),
            "labels_coarse": counts(items, "label_coarse"),
            "labels_fine": counts(items, "label_fine"),
        }

    report = {
        "source_csv": str(csv_path),
        "total_rows_in_csv": len(rows),
        "manifest_rows": len(manifest),
        "dropped_multi_label_conflicting_rows": dropped_conflicting,
        "dropped_multi_label_rows": dropped_multi,
        "missing_file_rows": missing_file,
        "total_patients": len(groups),
        "multi_label_mode": args.multi_label,
        "split_counts": split_counts,
        "fine_labels": FINE_LABELS,
        "fine_to_coarse": FINE_TO_COARSE,
        "notes": [
            "Two-level labels: label_coarse for hackathon classes, label_fine for original 22 UNIFESP classes.",
            "Split is by patient_id (dominant coarse label stratification) to prevent leakage.",
            "Kaggle test set is unlabeled and excluded; split created from labeled train only.",
            "DICOM path preferred; PNG path included for convenience.",
        ],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps({"manifest": str(out), "rows": len(manifest), "patients": len(groups),
                      "dropped_conflicting": dropped_conflicting, "missing": missing_file}, indent=2))
    for s in ["train", "val", "test"]:
        sc = split_counts[s]
        print(f"{s}: n={sc['n']} patients={sc['patients']}")


if __name__ == "__main__":
    main()
