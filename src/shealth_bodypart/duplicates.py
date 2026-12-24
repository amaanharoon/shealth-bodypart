"""Near-duplicate detection/removal using perceptual hashes."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import pandas as pd
from PIL import Image

try:
    import imagehash
except Exception:  # pragma: no cover
    imagehash = None


def compute_phash(path: str | Path) -> str | None:
    if imagehash is None:
        return None
    try:
        with Image.open(path) as img:
            return str(imagehash.phash(img.convert("RGB")))
    except Exception:
        return None


def find_near_duplicates(df: pd.DataFrame, path_col: str = "path", threshold: int = 6) -> pd.DataFrame:
    """Return rows that are near-duplicates of an earlier row (keep first).

    Requires imagehash. If unavailable, returns empty dataframe.
    """
    if imagehash is None:
        return pd.DataFrame(columns=list(df.columns) + ["_dup_of", "_phash_dist"])

    hashes: List[Tuple[int, "imagehash.ImageHash"]] = []
    dup_rows = []
    for idx, row in df.iterrows():
        hstr = compute_phash(row[path_col])
        if hstr is None:
            continue
        h = imagehash.hex_to_hash(hstr)
        found = None
        for prev_idx, prev_h in hashes:
            dist = h - prev_h
            if dist <= threshold:
                found = (prev_idx, dist)
                break
        if found is None:
            hashes.append((idx, h))
        else:
            dup = row.to_dict()
            dup["_dup_of"] = found[0]
            dup["_phash_dist"] = found[1]
            dup_rows.append(dup)
    return pd.DataFrame(dup_rows)
