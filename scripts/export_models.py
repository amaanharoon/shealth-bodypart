#!/usr/bin/env python3
"""Copy the best trained checkpoints into ``models/`` for packaging/Docker.

Usage:
    .venv/bin/python scripts/export_models.py
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXPORTS = {
    "xray_coarse.pt": ("outputs/xray_coarse_all4/model_best.pt", "X-ray coarse (9 classes)"),
    "ct_region.pt": ("outputs/ct_region_baseline/model_best.pt", "CT region (5 classes, series-level)"),
    "mr_region.pt": ("outputs/mr_region_baseline/model_best.pt", "MRI region (6 classes, series-level)"),
}


def main() -> None:
    outdir = ROOT / "models"
    outdir.mkdir(exist_ok=True)
    lines = [
        "# Packaged models",
        "",
        "Copied from the training runs by `scripts/export_models.py`.",
        "",
        "| File | Source | Description | Size |",
        "|---|---|---|---|",
    ]
    for name, (src_rel, description) in EXPORTS.items():
        src = ROOT / src_rel
        if not src.exists():
            raise SystemExit(f"missing checkpoint: {src}")
        dst = outdir / name
        shutil.copy2(src, dst)
        size = dst.stat().st_size / (1024 * 1024)
        lines.append(f"| `{name}` | `{src_rel}` | {description} | {size:.0f} MB |")
        print(f"copied {src_rel} -> models/{name} ({size:.0f} MB)")

    # Record the label order next to the weights for auditability.
    import torch

    labels = {}
    for name in EXPORTS:
        ckpt = torch.load(outdir / name, map_location="cpu", weights_only=False)
        labels[name] = ckpt.get("labels", [])
    (outdir / "labels.json").write_text(json.dumps(labels, indent=2))
    lines += ["", "Label order is recorded in `labels.json`; metadata is never used at inference.", ""]
    (outdir / "README.md").write_text("\n".join(lines))
    print(f"wrote models/README.md and models/labels.json")


if __name__ == "__main__":
    main()
