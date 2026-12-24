#!/usr/bin/env python3
"""Generate procedural synthetic CT/MR series for pipeline testing.

These are *phantoms*, not clinical images. They are drawn from simple anatomy
(shapes + noise), written as display-windowed grayscale PNGs, then wrapped as
single-file DICOM series by scripts/make_dicom_from_image.py.

Usage:
  .venv/bin/python scripts/generate_synthetic_ctmr.py
  .venv/bin/python scripts/predict_ctmr.py --input data/raw/generated_ctmr/CT/chest
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_dicom_from_image import make_dicom  # noqa: E402

OUT = Path("data/raw/generated_ctmr")
SIZE = 512
SS = 2  # supersampling factor for smooth edges


def canvas():
    return Image.new("L", (SIZE * SS, SIZE * SS), 0)


def ellipse(draw, cx, cy, rx, ry, value, outline=None, width=0):
    box = [(cx - rx) * SS, (cy - ry) * SS, (cx + rx) * SS, (cy + ry) * SS]
    draw.ellipse(box, fill=int(round(value)), outline=outline, width=int(width * SS))


def draw_ct_chest(slice_frac: float) -> Image.Image:
    img = canvas()
    d = ImageDraw.Draw(img)
    z = slice_frac  # 0..1 through the volume
    cy = 262
    ellipse(d, 256, cy, 205, 155 - 12 * abs(z - 0.5), 145)          # body soft tissue
    ellipse(d, 256, cy + 15, 190, 130 - 10 * abs(z - 0.5), 135)     # inner tissue
    lung_ry = 105 - 35 * abs(z - 0.5)
    ellipse(d, 185, cy - 10, 72, lung_ry, 8)                        # left lung
    ellipse(d, 327, cy - 10, 72, lung_ry, 8)                        # right lung
    ellipse(d, 256, cy + 60, 68, 55, 160)                           # heart/mediastinum
    ellipse(d, 256, cy + 95, 45, 35, 150, outline=190, width=2)     # descending aorta
    ellipse(d, 256, cy + 120, 26, 30, 230, outline=255, width=2)    # spine
    ellipse(d, 256, cy - 75, 14, 22, 235)                           # sternum
    for ang in np.linspace(-160, -20, 8):                           # ribs
        x = 256 + 195 * np.cos(np.deg2rad(ang))
        y = cy - 10 + 140 * np.sin(np.deg2rad(ang))
        ellipse(d, x, y, 9, 6, 250)
    for _ in range(18):                                             # vessels
        x = np.random.uniform(120, 392)
        y = np.random.uniform(cy - 100, cy + 100)
        ellipse(d, x, y, np.random.uniform(2, 5), np.random.uniform(2, 5), 110)
    return img.resize((SIZE, SIZE), Image.LANCZOS)


def draw_ct_head(slice_frac: float) -> Image.Image:
    img = canvas()
    d = ImageDraw.Draw(img)
    z = slice_frac
    cy = 258
    brain_ry = 150 - 45 * abs(z - 0.5)
    ellipse(d, 256, cy, 196, 210, 130)                              # scalp/soft tissue
    ellipse(d, 256, cy, 182, 196, 255)                              # skull outer
    ellipse(d, 256, cy, 168, 181, 128)                              # brain
    ellipse(d, 256, cy, 150, 162, 140 - 8 * abs(z - 0.5))           # white matter
    ellipse(d, 228, cy - 8, 16, 26, 80)                             # ventricle L
    ellipse(d, 284, cy - 8, 16, 26, 80)                             # ventricle R
    d.line([(256 * SS, (cy - 150) * SS), (256 * SS, (cy + 60) * SS)], fill=200, width=3 * SS)
    # small cortical folds
    for ang in np.linspace(0, 360, 16, endpoint=False):
        x = 256 + 120 * np.cos(np.deg2rad(ang))
        y = cy + 120 * np.sin(np.deg2rad(ang)) * (brain_ry / 150)
        ellipse(d, x, y, 12, 8, 150)
    return img.resize((SIZE, SIZE), Image.LANCZOS)


def draw_mr_brain(slice_frac: float) -> Image.Image:
    img = canvas()
    d = ImageDraw.Draw(img)
    cy = 258
    ellipse(d, 256, cy, 196, 210, 95)                               # scalp
    ellipse(d, 256, cy, 182, 196, 35)                               # skull (dark on T2)
    ellipse(d, 256, cy, 168, 181, 150)                              # brain
    ellipse(d, 256, cy, 148, 160, 170)                              # white matter
    ellipse(d, 228, cy - 8, 16, 28, 235)                            # CSF bright on T2
    ellipse(d, 284, cy - 8, 16, 28, 235)
    ellipse(d, 256, cy + 55, 18, 14, 120)                           # brainstem
    for ang in np.linspace(0, 360, 14, endpoint=False):             # sulci
        x = 256 + 128 * np.cos(np.deg2rad(ang))
        y = cy + 128 * np.sin(np.deg2rad(ang))
        ellipse(d, x, y, 10, 6, 210)
    return img.resize((SIZE, SIZE), Image.LANCZOS)


def draw_mr_knee(slice_frac: float) -> Image.Image:
    img = canvas()
    d = ImageDraw.Draw(img)
    cy = 256
    ellipse(d, 256, cy, 150, 245, 120)                              # soft tissue
    ellipse(d, 256, cy - 105, 52, 120, 185)                         # femur marrow
    ellipse(d, 256, cy - 105, 52, 120, 185, outline=70, width=6)    # femur cortex
    ellipse(d, 256, cy + 120, 56, 105, 185)                         # tibia marrow
    ellipse(d, 256, cy + 120, 56, 105, 185, outline=70, width=6)    # tibia cortex
    ellipse(d, 340, cy - 5, 26, 40, 200, outline=80, width=4)       # patella
    d.line([(150 * SS, cy * SS), (365 * SS, cy * SS)], fill=25, width=7 * SS)  # joint space
    ellipse(d, 256, cy + 5, 58, 8, 240)                             # cartilage/fluid
    for _ in range(10):                                             # vessels / noise blobs
        x = np.random.uniform(140, 370)
        y = np.random.uniform(60, 450)
        ellipse(d, x, y, 3, 3, 60)
    return img.resize((SIZE, SIZE), Image.LANCZOS)


ANATOMIES = {
    "CT/chest": ("CT", "chest", draw_ct_chest, "CHEST"),
    "CT/head": ("CT", "head", draw_ct_head, "HEAD"),
    "MR/brain": ("MR", "brain", draw_mr_brain, "BRAIN"),
    "MR/knee": ("MR", "knee", draw_mr_knee, "KNEE"),
}


def main():
    rng = np.random.default_rng(7)
    np.random.seed(7)
    for key, (modality, name, fn, hint) in ANATOMIES.items():
        sdir = OUT / key
        sdir.mkdir(parents=True, exist_ok=True)
        for i in range(5):
            frac = 0.15 + 0.7 * i / 4
            img = fn(frac)
            arr = np.asarray(img, dtype=np.float32)
            arr = arr + rng.normal(0, 6, arr.shape)
            img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
            img = img.filter(ImageFilter.GaussianBlur(0.8))
            png = sdir / f"slice_{i:02d}.png"
            img.save(png)
            make_dicom(png, modality, sdir / f"slice_{i:02d}.dcm", hint)
        print(f"wrote {sdir} ({len(list(sdir.glob('*.dcm')))} DICOM slices)")


if __name__ == "__main__":
    main()
