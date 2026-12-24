#!/usr/bin/env python3
"""Create sample montages from the TCIA CT/MR manifest for visual QA of labels."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_ctmr import load_slice_rgb  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest_ctmr_tcia.csv")
    ap.add_argument("--outdir", default="outputs/ctmr_qa")
    ap.add_argument("--per-class", type=int, default=3, help="series sampled per class")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.manifest)

    for mod in sorted(df["modality"].unique()):
        d = df[df["modality"] == mod]
        labels = sorted(d["label_coarse"].unique())
        fig, axes = plt.subplots(
            len(labels), args.per_class,
            figsize=(3.2 * args.per_class, 3.2 * len(labels)),
            squeeze=False)
        for i, label in enumerate(labels):
            g = d[d["label_coarse"] == label]
            series = g["series_uid"].drop_duplicates().sample(
                min(args.per_class, g["series_uid"].nunique()), random_state=args.seed)
            for j in range(args.per_class):
                ax = axes[i][j]
                ax.axis("off")
                if j >= len(series):
                    continue
                s = g[g["series_uid"] == series.iloc[j]].sort_values("slice_index")
                mid = s.iloc[len(s) // 2]
                try:
                    img = load_slice_rgb(mid["path"], mod)
                    ax.imshow(np.asarray(img), cmap="gray")
                except Exception as e:  # noqa: BLE001
                    ax.text(0.5, 0.5, f"ERR {e}", ha="center", va="center", fontsize=7)
                if j == 0:
                    ax.set_ylabel(label, fontsize=10)
                ax.set_title(f"{mid['source'][:22]}\n{str(mid['series_description'])[:26]}", fontsize=7)
        fig.suptitle(f"{mod} sample series per class (TCIA)", fontsize=12)
        fig.tight_layout()
        p = out / f"{mod.lower()}_samples.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        print("wrote", p)

    # compact contact sheet for quick viewing
    for mod in sorted(df["modality"].unique()):
        p = out / f"{mod.lower()}_samples.png"
        if p.exists():
            img = Image.open(p)
            img.thumbnail((1800, 1800))
            img.save(p)


if __name__ == "__main__":
    main()
