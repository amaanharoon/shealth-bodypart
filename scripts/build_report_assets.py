#!/usr/bin/env python3
"""Generate labelled report figures and a JSON summary from manifests and test predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ["train", "val", "test"]
COLORS = {"train": "#4C78A8", "val": "#F2A541", "test": "#54A24B"}


def read_manifest(path: Path, modality: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"label_coarse", "split"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path} must contain columns: {', '.join(sorted(required))}")

    if modality == "xray":
        df["modality"] = "X-ray"
        df["series_uid"] = df.get("series_id", pd.Series(index=df.index, dtype=str))
    else:
        if not {"modality", "series_uid"}.issubset(df.columns):
            raise ValueError(f"{path} must contain modality and series_uid columns")
        # CT/MR manifests contain multiple representative slices per series. Count
        # each series once and ensure its label/split metadata is consistent.
        check_cols = ["modality", "label_coarse", "split", "patient_id"]
        for col in check_cols:
            if col not in df:
                continue
            inconsistent = df.groupby("series_uid", dropna=False)[col].nunique(dropna=False).gt(1)
            if inconsistent.any():
                raise ValueError(f"{path} has inconsistent {col} values within a series")
        df = df.drop_duplicates("series_uid").copy()
        df["modality"] = df["modality"].replace({"MR": "MRI"})

    return df


def read_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"true_label", "pred_label"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path} must contain columns: {', '.join(sorted(required))}")
    return df


def summarize_data(data: dict[str, pd.DataFrame]) -> dict:
    summary = {}
    for modality, df in data.items():
        counts = (
            df.groupby(["label_coarse", "split"], dropna=False)
            .size()
            .unstack(fill_value=0)
            .reindex(columns=SPLITS, fill_value=0)
        )
        summary[modality] = {
            "unit": "image" if modality == "X-ray" else "series",
            "total": int(len(df)),
            "by_split": {split: int((df["split"] == split).sum()) for split in SPLITS},
            "by_class": {
                str(label): {split: int(counts.loc[label, split]) for split in SPLITS}
                for label in counts.index
            },
        }
    return summary


def summarize_evaluation(predictions: dict[str, pd.DataFrame]) -> dict:
    summary = {}
    for modality, df in predictions.items():
        y_true = df["true_label"].astype(str)
        y_pred = df["pred_label"].astype(str)
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        summary[modality] = {
            "n_test": int(len(df)),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "per_class": {
                label: {
                    "precision": float(values["precision"]),
                    "recall": float(values["recall"]),
                    "f1": float(values["f1-score"]),
                    "support": int(values["support"]),
                }
                for label, values in report.items()
                if isinstance(values, dict) and label not in {"macro avg", "weighted avg"}
            },
        }
    return summary


def save_class_balance(data: dict[str, pd.DataFrame], outdir: Path) -> None:
    fig, axes = plt.subplots(1, len(data), figsize=(17, 6))
    for ax, (modality, df) in zip(axes, data.items()):
        counts = df["label_coarse"].value_counts().sort_values()
        bars = ax.barh(counts.index.astype(str), counts.values, color="#4C78A8")
        ax.set_title(f"{modality} class balance\n(n={len(df):,} {'images' if modality == 'X-ray' else 'series'})")
        ax.set_xlabel("Number of images" if modality == "X-ray" else "Number of series")
        ax.set_ylabel("Body region")
        ax.set_xlim(0, max(counts.max() * 1.18, 1))
        ax.grid(axis="x", alpha=0.2)
        for bar, count in zip(bars, counts.values):
            ax.text(count + max(counts.max() * 0.015, 0.2), bar.get_y() + bar.get_height() / 2,
                    f"{count:,}", va="center", fontsize=8)
    fig.suptitle("Dataset class balance by modality", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(outdir / "class_balance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_split_balance(data: dict[str, pd.DataFrame], outdir: Path) -> None:
    fig, axes = plt.subplots(1, len(data), figsize=(17, 6))
    for ax, (modality, df) in zip(axes, data.items()):
        counts = (
            df.groupby(["label_coarse", "split"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=SPLITS, fill_value=0)
        )
        counts.plot(kind="bar", ax=ax, color=[COLORS[s] for s in SPLITS], width=0.8)
        unit = "images" if modality == "X-ray" else "series"
        ax.set_title(f"{modality} split counts by body region")
        ax.set_xlabel("Body region")
        ax.set_ylabel(f"Number of {unit}")
        ax.tick_params(axis="x", labelrotation=35)
        ax.legend(title="Split")
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Train / validation / test composition", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(outdir / "split_balance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_test_metrics(predictions: dict[str, pd.DataFrame], evaluation: dict, outdir: Path) -> None:
    modalities = list(predictions)
    scores = [evaluation[name]["macro_f1"] for name in modalities]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(modalities, scores, color=["#4C78A8", "#F2A541", "#54A24B"])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Held-out test performance by modality")
    ax.grid(axis="y", alpha=0.2)
    for bar, name, score in zip(bars, modalities, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, score + 0.025,
                f"{score:.3f}\n(n={evaluation[name]['n_test']})", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(outdir / "test_macro_f1.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(len(modalities), 1, figsize=(9, 3.8 * len(modalities)))
    for ax, modality in zip(axes, modalities):
        per_class = evaluation[modality]["per_class"]
        rows = sorted(per_class.items(), key=lambda item: item[1]["f1"])
        labels = [label for label, _ in rows]
        f1s = [values["f1"] for _, values in rows]
        supports = [values["support"] for _, values in rows]
        bars = ax.barh(labels, f1s, color="#4C78A8")
        ax.set_xlim(0, 1.2)
        ax.set_xlabel("F1-score")
        ax.set_title(f"{modality} per-class test F1 (n={evaluation[modality]['n_test']})")
        ax.grid(axis="x", alpha=0.2)
        for bar, score, support in zip(bars, f1s, supports):
            ax.text(score + 0.02, bar.get_y() + bar.get_height() / 2,
                    f"{score:.2f}  (n={support})", va="center", fontsize=8)
    fig.suptitle("Per-class held-out test performance", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(outdir / "test_per_class_f1.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrices(predictions: dict[str, pd.DataFrame], outdir: Path) -> None:
    for modality, df in predictions.items():
        labels = sorted(set(df["true_label"].astype(str)) | set(df["pred_label"].astype(str)))
        matrix = confusion_matrix(df["true_label"], df["pred_label"], labels=labels)
        fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.8), max(5, len(labels) * 0.7)))
        image = ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(len(labels)), labels=labels, rotation=40, ha="right")
        ax.set_yticks(range(len(labels)), labels=labels)
        ax.set_xlabel("Predicted body region")
        ax.set_ylabel("True body region")
        ax.set_title(f"{modality} held-out test confusion matrix (counts)")
        threshold = matrix.max() / 2 if matrix.size else 0
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                ax.text(col, row, str(matrix[row, col]), ha="center", va="center",
                        color="white" if matrix[row, col] > threshold else "black", fontsize=8)
        fig.colorbar(image, ax=ax, label="Number of cases")
        fig.tight_layout()
        filename = modality.lower().replace("-", "") + "_test_confusion.png"
        fig.savefig(outdir / filename, dpi=180, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xray-manifest", type=Path, default=ROOT / "data/processed/manifest_unifesp_ext_graz.csv")
    parser.add_argument("--ctmr-manifest", type=Path, default=ROOT / "data/processed/manifest_ctmr_tcia.csv")
    parser.add_argument("--xray-eval-dir", type=Path, default=ROOT / "outputs/xray_coarse_all4")
    parser.add_argument("--ct-eval-dir", type=Path, default=ROOT / "outputs/ct_region_baseline")
    parser.add_argument("--mr-eval-dir", type=Path, default=ROOT / "outputs/mr_region_baseline")
    parser.add_argument("--outdir", type=Path, default=ROOT / "outputs/report_assets")
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    xray = read_manifest(args.xray_manifest, "xray")
    ctmr = read_manifest(args.ctmr_manifest, "ctmr")
    data = {
        "X-ray": xray,
        "CT": ctmr[ctmr["modality"] == "CT"].copy(),
        "MRI": ctmr[ctmr["modality"].isin(["MR", "MRI"])].copy(),
    }
    if any(df.empty for df in data.values()):
        raise ValueError("Expected non-empty X-ray, CT, and MRI subsets in the selected manifests")

    predictions = {
        "X-ray": read_predictions(args.xray_eval_dir / "predictions_test.csv"),
        "CT": read_predictions(args.ct_eval_dir / "predictions_series_test.csv"),
        "MRI": read_predictions(args.mr_eval_dir / "predictions_series_test.csv"),
    }
    data_summary = summarize_data(data)
    eval_summary = summarize_evaluation(predictions)
    report = {"data": data_summary, "evaluation_test": eval_summary}
    (args.outdir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")

    save_class_balance(data, args.outdir)
    save_split_balance(data, args.outdir)
    save_test_metrics(predictions, eval_summary, args.outdir)
    save_confusion_matrices(predictions, args.outdir)

    print(json.dumps({
        "outdir": str(args.outdir),
        "assets": sorted(path.name for path in args.outdir.iterdir() if path.is_file()),
        "test_macro_f1": {name: result["macro_f1"] for name, result in eval_summary.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
