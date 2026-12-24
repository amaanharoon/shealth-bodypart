"""Manifest builder/validator.

Manifest schema (CSV):
path,label,modality,patient_id,study_id,series_id,split

- path: relative to data root (or absolute)
- modality: xray|ct|mri
- split: train|val|test (assigned by group split)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLS = ["path", "label", "modality", "patient_id", "study_id", "series_id"]


def validate_manifest(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Manifest missing required columns: {missing}")
    if df["path"].isna().any():
        raise ValueError("Manifest has missing paths")
    if df["patient_id"].isna().any():
        raise ValueError("Manifest has missing patient_id (needed for leakage-safe split)")


def save_manifest(df: pd.DataFrame, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
