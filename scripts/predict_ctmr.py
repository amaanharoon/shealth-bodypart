#!/usr/bin/env python3
"""Predict the body region of a CT/MRI series from image content.

Input can be a DICOM series directory or a single DICOM file. The script reads
DICOM metadata only for context/QA (it never feeds it to the model).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pydicom
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_ctmr import load_slice_rgb  # noqa: E402

BPE_TO_REGION = {
    "CT": {
        "HEAD": "Head", "SKULL": "Head", "BRAIN": "Head", "HEADNECK": "Head", "NECK": "Head",
        "CHEST": "Thorax", "LUNG": "Thorax", "MEDIASTINUM": "Thorax", "ESOPHAGUS": "Thorax",
        "ABDOMEN": "Abdomen", "LIVER": "Abdomen", "KIDNEY": "Abdomen", "PANCREAS": "Abdomen",
        "STOMACH": "Abdomen", "ADRENAL": "Abdomen", "SPLEEN": "Abdomen",
        "PELVIS": "Pelvis", "PROSTATE": "Pelvis", "BLADDER": "Pelvis", "OVARY": "Pelvis",
        "UTERUS": "Pelvis", "CERVIX": "Pelvis", "ANUS": "Pelvis", "COLON": "Pelvis",
        "LSPINE": "Spine", "TSPINE": "Spine", "CSPINE": "Spine", "SPINE": "Spine",
    },
    "MR": {
        "BRAIN": "Head", "HEAD": "Head", "HEADNECK": "Head", "NECK": "Head", "SKULL": "Head",
        "BREAST": "Breast",
        "PROSTATE": "Pelvis", "PELVIS": "Pelvis", "BLADDER": "Pelvis", "CERVIX": "Pelvis",
        "ANUS": "Pelvis", "UTERUS": "Pelvis", "OVARY": "Pelvis",
        "ABDOMEN": "Abdomen", "LIVER": "Abdomen", "KIDNEY": "Abdomen", "PANCREAS": "Abdomen",
        "STOMACH": "Abdomen", "ADRENAL": "Abdomen", "SPLEEN": "Abdomen",
        "LSPINE": "Spine", "TSPINE": "Spine", "CSPINE": "Spine", "SPINE": "Spine",
        "KNEE": "Limb", "EXTREMITY": "Limb", "LOWERLIMB": "Limb", "THIGH": "Limb",
        "CALF": "Limb", "SHOULDER": "Limb", "FOOT": "Limb", "LEG": "Limb", "ARM": "Limb",
        "HAND": "Limb", "ANKLE": "Limb", "ELBOW": "Limb", "WRIST": "Limb", "HIP": "Limb",
    },
}


def collect_dicoms(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    files = [p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in {"", ".dcm", ".dicom"}]
    return sorted(files)


def slice_sort_key(p: Path):
    try:
        ds = pydicom.dcmread(str(p), stop_before_pixels=True)
        inst = ds.get("InstanceNumber", None)
        try:
            return (0, int(inst))
        except (TypeError, ValueError):
            pass
        ipp = ds.get("ImagePositionPatient", None)
        if ipp is not None and len(ipp) == 3:
            return (1, float(ipp[2]))
    except Exception:  # noqa: BLE001
        pass
    return (2, 0.0)


def pick_central(paths: list[Path], n: int) -> list[Path]:
    if len(paths) <= n:
        return paths
    lo = int(round(len(paths) * 0.15))
    hi = int(round(len(paths) * 0.85))
    hi = max(hi, lo + n)
    idxs = sorted({int(round(x)) for x in np.linspace(lo, min(hi, len(paths) - 1), n)})
    return [paths[i] for i in idxs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="DICOM series directory or single DICOM file")
    ap.add_argument("--modality", choices=["auto", "CT", "MR"], default="auto")
    ap.add_argument("--checkpoint", default=None, help="default: outputs/{ct,mr}_region_baseline/model_best.pt")
    ap.add_argument("--n-slices", type=int, default=7)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--review-threshold", type=float, default=0.60)
    ap.add_argument("--margin-threshold", type=float, default=0.15)
    ap.add_argument("--tta", action="store_true", help="average original + horizontal-flip predictions")
    args = ap.parse_args()

    files = collect_dicoms(Path(args.input))
    if not files:
        raise SystemExit("no DICOM files found")

    first = pydicom.dcmread(str(files[0]), stop_before_pixels=True)
    modality = args.modality if args.modality != "auto" else str(first.get("Modality", "")).upper()
    if modality not in {"CT", "MR"}:
        raise SystemExit(f"could not determine CT/MR modality (got {modality!r}); pass --modality")

    ckpt_path = Path(args.checkpoint or f"outputs/{modality.lower()}_region_baseline/model_best.pt")
    if not ckpt_path.exists():
        raise SystemExit(f"checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    labels = ckpt["labels"]
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    from torchvision import models
    import torch.nn as nn
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(labels))
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device).eval()

    from torchvision import transforms
    tf = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    files = sorted(files, key=slice_sort_key)
    chosen = pick_central(files, args.n_slices)
    probs = []
    with torch.no_grad():
        for p in chosen:
            img = load_slice_rgb(str(p), modality)
            x = tf(img).unsqueeze(0).to(device)
            p1 = torch.softmax(model(x), dim=1)
            if args.tta:
                p1 = (p1 + torch.softmax(model(torch.flip(x, dims=[3])), dim=1)) / 2.0
            probs.append(p1.cpu().numpy()[0])
    prob = np.mean(probs, axis=0)
    order = np.argsort(-prob)
    top = [{"label": labels[i], "confidence": float(prob[i])} for i in order[:3]]
    conf = float(prob[order[0]])
    margin = float(prob[order[0]] - prob[order[1]]) if len(labels) > 1 else 1.0

    bpe = str(first.get("BodyPartExamined", "") or "").upper()
    meta_region = BPE_TO_REGION.get(modality, {}).get(bpe)
    desc = str(first.get("SeriesDescription", "") or "")
    study = str(first.get("StudyDescription", "") or "")

    needs_review = conf < args.review_threshold or margin < args.margin_threshold
    metadata_disagrees = bool(meta_region and meta_region != top[0]["label"])

    result = {
        "input": str(Path(args.input).resolve()),
        "modality": modality,
        "n_slices_used": len(chosen),
        "region": top[0]["label"],
        "confidence": conf,
        "top_k": top,
        "needs_review": bool(needs_review or metadata_disagrees),
        "review_reasons": [
            *(["low_confidence"] if conf < args.review_threshold else []),
            *(["small_top2_margin"] if margin < args.margin_threshold else []),
            *(["metadata_conflict"] if metadata_disagrees else []),
        ],
        "metadata_context": {
            "BodyPartExamined": bpe or None,
            "mapped_region_hint": meta_region,
            "SeriesDescription": desc or None,
            "StudyDescription": study or None,
        },
        "checkpoint": str(ckpt_path),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
