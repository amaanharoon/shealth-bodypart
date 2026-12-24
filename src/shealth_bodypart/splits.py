"""Patient/group-level splitting utilities (leakage-safe)."""
from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np
import pandas as pd


def group_train_val_test_split(
    df: pd.DataFrame,
    group_col: str = "patient_id",
    label_col: str = "label",
    train_size: float = 0.7,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign split labels by group (e.g., patient_id) to prevent leakage.

    Uses a deterministic greedy stratified-by-label assignment at group level.
    Each group is assigned to exactly one split.
    """
    assert abs((train_size + val_size + test_size) - 1.0) < 1e-6, "split sizes must sum to 1"
    rng = np.random.default_rng(seed)
    out = df.copy()

    # Determine each group's dominant label for stratification
    groups = (
        out.groupby(group_col)[label_col]
        .agg(lambda x: x.value_counts().index[0])
        .reset_index()
        .rename(columns={label_col: "_group_label"})
    )
    groups = groups.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    targets = {"train": train_size, "val": val_size, "test": test_size}
    split_counts = {s: {} for s in targets}
    split_totals = {s: 0 for s in targets}
    assignments = {}

    # Greedy: for each group, place into split that is most under its target for that label
    for _, row in groups.iterrows():
        gid = row[group_col]
        lbl = row["_group_label"]
        n = int((out[group_col] == gid).sum())

        best_split = None
        best_score = float("inf")
        for s, target_frac in targets.items():
            # desired count for this label in this split (approx)
            label_total = int((out[label_col] == lbl).sum())
            desired = target_frac * label_total
            current = split_counts[s].get(lbl, 0)
            # score: how far we would be from desired after adding
            score = (current + n - desired) / max(desired, 1.0)
            # tie-break by overall split fullness
            score += 0.01 * (split_totals[s] / max(len(out), 1))
            if score < best_score:
                best_score = score
                best_split = s

        assignments[gid] = best_split
        split_counts[best_split][lbl] = split_counts[best_split].get(lbl, 0) + n
        split_totals[best_split] += n

    out["split"] = out[group_col].map(assignments)
    if out["split"].isna().any():
        raise ValueError("Some rows were not assigned a split; check group_col")
    return out
