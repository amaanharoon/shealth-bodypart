#!/usr/bin/env python3
"""Build a small, self-contained sample pack for the Docker smoke test/demo.

Selects correctly classified held-out samples so the smoke test proves the
pipeline runs end-to-end without shipping the full 1.3 GB dataset.

Usage:
    .venv/bin/python scripts/build_demo_samples.py
"""
from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shealth_bodypart.inference import predict  # noqa: E402

OUT = ROOT / "data" / "samples"
XRAY_MANIFEST = ROOT / "data" / "processed" / "manifest_unifesp_ext_graz.csv"
CTMR_MANIFEST = ROOT / "data" / "processed" / "manifest_ctmr_tcia.csv"

XRAY_CLASSES = ["Chest", "Knee", "Hand", "Pelvis", "Spine"]
CT_SERIES = ["Head", "Pelvis", "Thorax"]
MR_SERIES = ["Head", "Breast", "Limb"]


def build_xray() -> list[dict]:
    df = pd.read_csv(XRAY_MANIFEST)
    df = df[(df.split == "test") & (df.label_coarse.isin(XRAY_CLASSES))]
    rows: list[dict] = []
    for label in XRAY_CLASSES:
        cand = df[df.label_coarse == label]
        # Prefer PNGs from UNIFESP (already de-identified, small).
        cand = cand[cand.png_path.fillna("").str.endswith(".png")]
        chosen = None
        for _, row in cand.head(40).iterrows():
            src = ROOT / row.png_path
            if not src.exists():
                continue
            try:
                pred = predict(src, "xray")
            except Exception:  # noqa: BLE001
                continue
            if pred.label == label and pred.confidence >= 0.90:
                chosen = (src, pred)
                break
        if chosen is None:
            continue
        src, pred = chosen
        dst = OUT / "xray" / f"{label.lower()}.png"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        rows.append({"modality": "xray", "path": str(dst.relative_to(ROOT)), "label": label})
        print(f"xray  {label:8s} <- {src.name}  (model {pred.label} {pred.confidence:.3f})")
    return rows


def build_ctmr(modality: str, labels: list[str]) -> list[dict]:
    pred_file = ROOT / "outputs" / f"{modality.lower()}_region_baseline" / "predictions_series_test.csv"
    df = pd.read_csv(pred_file)
    df = df[(df.correct) & (df.true_label.isin(labels))]
    rows: list[dict] = []
    for label in labels:
        cand = df[df.true_label == label].sort_values("confidence", ascending=False)
        for _, row in cand.head(10).iterrows():
            series_dir = Path(row.path).parent
            if not series_dir.is_dir():
                # The manifest stores host-absolute paths; try to rebase.
                rel = str(row.path).split("/data/", 1)[-1]
                series_dir = ROOT / "data" / rel
                series_dir = series_dir.parent
            if not series_dir.is_dir():
                continue
            dst = OUT / modality.lower() / label.lower()
            dst.mkdir(parents=True, exist_ok=True)
            for f in sorted(series_dir.glob("*.dcm")):
                shutil.copy2(f, dst / f.name)
            try:
                pred = predict(dst, modality)
            except Exception as exc:  # noqa: BLE001
                print(f"  skip {modality} {label}: {exc}")
                shutil.rmtree(dst, ignore_errors=True)
                continue
            if pred.label != label:
                print(f"  skip {modality} {label}: copy predicted {pred.label}")
                shutil.rmtree(dst, ignore_errors=True)
                continue
            rows.append({"modality": modality, "path": str(dst.relative_to(ROOT)), "label": label})
            print(f"{modality:4s}  {label:8s} <- {series_dir.name}  (model {pred.label} {pred.confidence:.3f})")
            break
    return rows


def main() -> None:
    if not XRAY_MANIFEST.exists():
        raise SystemExit(f"missing manifest: {XRAY_MANIFEST}")
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    rows = build_xray()
    rows += build_ctmr("CT", CT_SERIES)
    rows += build_ctmr("MR", MR_SERIES)

    labels_file = OUT / "labels.csv"
    with labels_file.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["modality", "path", "label"])
        writer.writeheader()
        writer.writerows(rows)

    n_files = sum(1 for p in OUT.rglob("*") if p.is_file())
    size_mb = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1024 / 1024
    print(f"\nWrote {len(rows)} sample entries, {n_files} files, {size_mb:.1f} MB -> {OUT}")
    print(f"Labels: {labels_file}")


if __name__ == "__main__":
    main()
