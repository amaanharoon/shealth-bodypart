"""DICOM/image loading and preprocessing utilities.

Handles: DICOM read, MONOCHROME1 inversion, VOI LUT/windowing, resizing,
and representative slice extraction for CT/MRI series.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
from PIL import Image

try:
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_voi_lut
except Exception:  # pragma: no cover - optional until installed
    pydicom = None
    apply_voi_lut = None


CT_WINDOWS = {
    "soft_tissue": (40, 400),   # (center, width)
    "bone": (400, 1800),
    "lung": (-600, 1500),
    "brain": (40, 80),
}


def load_dicom_pixels(path: str | Path, use_voi_lut: bool = True, window: str | None = None) -> np.ndarray:
    """Load a DICOM file as a float32 array in [0, 255]."""
    if pydicom is None:
        raise RuntimeError("pydicom is required to load DICOM files")
    ds = pydicom.dcmread(str(path))

    data = ds.pixel_array.astype(np.float32)

    # Apply VOI LUT / windowing when available
    if use_voi_lut and apply_voi_lut is not None:
        try:
            data = apply_voi_lut(data, ds).astype(np.float32)
        except Exception:
            pass

    # Fallback manual CT windowing if requested
    if window and window in CT_WINDOWS:
        center, width = CT_WINDOWS[window]
        lo = center - width / 2
        hi = center + width / 2
        data = np.clip(data, lo, hi)

    # Handle MONOCHROME1 (inverted)
    photometric = getattr(ds, "PhotometricInterpretation", "").upper()
    if photometric == "MONOCHROME1":
        data = data.max() - data

    # Normalize to 0-255
    data = data - data.min()
    denom = data.max() or 1.0
    data = (data / denom) * 255.0
    return data.astype(np.uint8)


def load_image(path: str | Path, use_voi_lut: bool = True, window: str | None = None) -> Image.Image:
    """Load DICOM or common image formats as RGB PIL Image."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in {".dcm", ""} or suffix == ".dicom":
        arr = load_dicom_pixels(p, use_voi_lut=use_voi_lut, window=window)
        return Image.fromarray(arr).convert("RGB")
    return Image.open(p).convert("RGB")


def resize_image(img: Image.Image, size: Sequence[int] = (224, 224)) -> Image.Image:
    return img.resize((int(size[0]), int(size[1])), Image.BILINEAR)


def pick_representative_slices(paths: Sequence[str | Path], n: int = 5, strategy: str = "middle_spread") -> List[Path]:
    """Pick representative slice paths from a sorted series."""
    ps = sorted(Path(p) for p in paths)
    if not ps:
        return []
    if len(ps) <= n:
        return ps
    if strategy == "uniform":
        idxs = np.linspace(0, len(ps) - 1, n, dtype=int)
    else:  # middle_spread: focus around middle where anatomy is most visible
        mid = len(ps) // 2
        half = max(n // 2, 1)
        start = max(0, mid - half * 2)
        end = min(len(ps), mid + half * 2 + 1)
        candidate = list(range(start, end))
        if len(candidate) < n:
            candidate = list(range(len(ps)))
        idxs = np.linspace(0, len(candidate) - 1, n, dtype=int)
        idxs = [candidate[i] for i in idxs]
    # dedupe while preserving order
    seen = set()
    out = []
    for i in idxs:
        if i not in seen:
            out.append(ps[int(i)])
            seen.add(i)
    return out
