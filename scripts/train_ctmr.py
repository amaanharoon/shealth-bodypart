#!/usr/bin/env python3
"""Train/evaluate a body-region classifier for CT or MRI.

Input is the TCIA slice manifest built by scripts/build_tcia_ctmr_dataset.py.
Training is slice-level with patient-level splits; evaluation is reported both
per slice and per series (mean softmax over the series' representative slices),
because CT/MRI body region is a series-level decision in the hackathon spec.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

from sklearn.metrics import classification_report, confusion_matrix, f1_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pydicom
from pydicom.pixel_data_handlers.util import apply_modality_lut


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_slice_rgb(path: str, modality: str) -> Image.Image:
    """Modality-aware DICOM -> RGB PIL image.

    CT: modality LUT (HU) then a wide soft-tissue/lung window (-300..300 HU).
    MR: percentile intensity clipping (1..99) then min-max.
    MONOCHROME1 is inverted in both cases.
    """
    ds = pydicom.dcmread(path)
    arr = ds.pixel_array.astype(np.float32)
    if arr.ndim == 3:
        arr = arr[arr.shape[0] // 2]
    if arr.ndim != 2:
        raise ValueError(f"unexpected pixel array shape {arr.shape} for {path}")

    if modality.upper() == "CT":
        try:
            arr = apply_modality_lut(arr, ds).astype(np.float32)
        except Exception:  # noqa: BLE001
            pass
        lo, hi = -300.0, 300.0
        arr = np.clip(arr, lo, hi)
        arr = (arr - lo) / (hi - lo) * 255.0
    else:
        p1, p99 = np.percentile(arr, [1, 99])
        if p99 <= p1:
            p1, p99 = float(arr.min()), float(arr.max())
        arr = np.clip(arr, p1, p99)
        arr = (arr - p1) / max(float(p99 - p1), 1e-6) * 255.0

    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        arr = 255.0 - arr

    return Image.fromarray(arr.clip(0, 255).astype(np.uint8)).convert("RGB")


class SliceDataset(Dataset):
    def __init__(self, df: pd.DataFrame, label_to_idx: dict, modality: str,
                 image_size: int = 224, train: bool = False):
        self.df = df.reset_index(drop=True)
        self.label_to_idx = label_to_idx
        self.modality = modality
        norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        if train:
            self.tf = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.15, contrast=0.15),
                transforms.ToTensor(),
                norm,
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                norm,
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = load_slice_rgb(row["path"], self.modality)
        x = self.tf(img)
        y = self.label_to_idx[row["label_coarse"]]
        return x, y, idx


def confusion_plot(cm, labels, title, path):
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 0.9), max(6, len(labels) * 0.8)))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def calibration(confs, correct, out_json: Path, out_png: Path):
    bins = np.linspace(0, 1, 11)
    bin_ids = np.digitize(np.asarray(confs), bins) - 1
    rows = []
    for b in range(len(bins) - 1):
        mask = bin_ids == b
        if mask.sum() == 0:
            continue
        rows.append({
            "bin": f"{bins[b]:.1f}-{bins[b+1]:.1f}",
            "count": int(mask.sum()),
            "accuracy": float(np.asarray(correct)[mask].mean()),
            "confidence": float(np.asarray(confs)[mask].mean()),
        })
    out_json.write_text(json.dumps(rows, indent=2))
    if rows:
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.plot([r["confidence"] for r in rows], [r["accuracy"] for r in rows], marker="o")
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Accuracy")
        ax.set_title("Series-level calibration")
        fig.tight_layout()
        fig.savefig(out_png, dpi=160)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest_ctmr_tcia.csv")
    ap.add_argument("--modality", required=True, choices=["CT", "MR"])
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-eval", type=int, default=0)
    ap.add_argument("--validate", action="store_true", help="drop undecodable slices before training")
    ap.add_argument("--tta", action="store_true", help="average original + horizontal-flip predictions at eval")
    args = ap.parse_args()

    set_seed(args.seed)
    mod = args.modality.upper()
    out = Path(args.outdir or f"outputs/{mod.lower()}_region_baseline")
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.manifest)
    df = df[df["modality"] == mod].copy()
    if not len(df):
        raise SystemExit(f"no rows for modality {mod} in {args.manifest}")
    if args.validate:
        keep = []
        for p in df["path"]:
            try:
                pydicom.dcmread(p).pixel_array
                keep.append(True)
            except Exception:  # noqa: BLE001
                keep.append(False)
        n_bad = len(df) - sum(keep)
        df = df[pd.Series(keep, index=df.index)].copy()
        print(f"validation dropped {n_bad} undecodable slices")

    splits = {s: df[df["split"] == s].copy() for s in ["train", "val", "test"]}
    if args.max_train > 0:
        splits["train"] = splits["train"].sample(
            min(args.max_train, len(splits["train"])), random_state=args.seed)
    if args.max_eval > 0:
        for s in ["val", "test"]:
            splits[s] = splits[s].sample(min(args.max_eval, len(splits[s])), random_state=args.seed)

    labels = sorted(df["label_coarse"].unique())
    label_to_idx = {l: i for i, l in enumerate(labels)}
    idx_to_label = {i: l for l, i in label_to_idx.items()}
    (out / "labels.json").write_text(json.dumps({"labels": labels, "label_to_idx": label_to_idx}, indent=2))

    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]
    print(f"[{mod}] labels={labels}")
    print(f"[{mod}] slices train/val/test = {len(train_df)}/{len(val_df)}/{len(test_df)}")
    print(f"[{mod}] series train/val/test = "
          f"{train_df['series_uid'].nunique()}/{val_df['series_uid'].nunique()}/{test_df['series_uid'].nunique()}")

    train_ds = SliceDataset(train_df, label_to_idx, mod, args.image_size, train=True)
    val_ds = SliceDataset(val_df, label_to_idx, mod, args.image_size, train=False)
    test_ds = SliceDataset(test_df, label_to_idx, mod, args.image_size, train=False)

    class_counts = train_df["label_coarse"].value_counts().reindex(labels).fillna(1).values.astype(float)
    class_weights = 1.0 / np.sqrt(class_counts)
    class_weights = class_weights / class_weights.mean()
    sample_weights = [class_weights[label_to_idx[l]] for l in train_df["label_coarse"]]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[{mod}] device={device}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(labels))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs)

    def collect_probs(loader, tta: bool = False):
        model.eval()
        probs, ys, idxs = [], [], []
        with torch.no_grad():
            for x, y, idx in loader:
                x = x.to(device)
                logits = model(x)
                p = torch.softmax(logits, dim=1)
                if tta:
                    # left/right flip is label-preserving for body-region tasks
                    p = (p + torch.softmax(model(torch.flip(x, dims=[3])), dim=1)) / 2.0
                probs.append(p.cpu().numpy())
                ys.extend(y.numpy().tolist())
                idxs.extend(idx.numpy().tolist())
        return np.concatenate(probs, axis=0), np.asarray(ys), np.asarray(idxs)

    def series_metrics(probs, ys, idxs, src_df):
        src = src_df.reset_index(drop=True).iloc[idxs].copy()
        src["p"] = list(probs)
        src["y"] = ys
        agg = src.groupby("series_uid").agg(
            p=("p", lambda v: np.mean(np.stack(v.values), axis=0)),
            y=("y", "first"),
            label_coarse=("label_coarse", "first"),
            split=("split", "first"),
            source=("source", "first"),
            source_label=("source_label", "first"),
            series_description=("series_description", "first"),
            patient_id=("patient_id", "first"),
            path=("path", "first"),
        ).reset_index()
        pred = np.stack(agg["p"].values).argmax(1)
        agg["pred_idx"] = pred
        agg["pred_label"] = [idx_to_label[int(i)] for i in pred]
        agg["true_label"] = [idx_to_label[int(i)] for i in agg["y"]]
        agg["confidence"] = np.stack(agg["p"].values).max(1)
        sortedp = np.sort(np.stack(agg["p"].values), axis=1)
        agg["top2_margin"] = sortedp[:, -1] - sortedp[:, -2] if sortedp.shape[1] > 1 else 1.0
        agg["correct"] = agg["true_label"] == agg["pred_label"]
        return agg, pred

    def run_eval(loader, src_df, split):
        probs, ys, idxs = collect_probs(loader, args.tta)
        pred = probs.argmax(1)
        slice_f1 = f1_score(ys, pred, average="macro", zero_division=0)
        slice_acc = float((pred == ys).mean())
        slice_report = classification_report(
            ys, pred, labels=list(range(len(labels))), target_names=labels,
            output_dict=True, zero_division=0)
        cm_slice = confusion_matrix(ys, pred, labels=list(range(len(labels))))

        agg, spred = series_metrics(probs, ys, idxs, src_df)
        sy = agg["y"].to_numpy()
        series_f1 = f1_score(sy, spred, average="macro", zero_division=0)
        series_acc = float((spred == sy).mean())
        series_report = classification_report(
            sy, spred, labels=list(range(len(labels))), target_names=labels,
            output_dict=True, zero_division=0)
        cm_series = confusion_matrix(sy, spred, labels=list(range(len(labels))))

        probs_arr = np.stack(agg["p"].values)
        top2 = np.argsort(-probs_arr, axis=1)[:, :2]
        top2_acc = float(np.mean([int(y) in top2[i] for i, y in enumerate(sy)]))
        metrics = {
            "split": split,
            "n_slices": int(len(ys)),
            "n_series": int(len(agg)),
            "slice": {"macro_f1": slice_f1, "accuracy": slice_acc, "report": slice_report},
            "series": {
                "macro_f1": series_f1,
                "accuracy": series_acc,
                "accuracy_top2": top2_acc,
                "report": series_report,
            },
        }
        (out / f"metrics_{split}.json").write_text(json.dumps(metrics, indent=2))
        confusion_plot(cm_slice, labels, f"{mod} slice confusion ({split}) F1={slice_f1:.3f}",
                       out / f"confusion_slice_{split}.png")
        confusion_plot(cm_series, labels, f"{mod} series confusion ({split}) F1={series_f1:.3f}",
                       out / f"confusion_series_{split}.png")

        out_cols = ["series_uid", "patient_id", "true_label", "pred_label", "confidence",
                    "top2_margin", "correct", "source", "source_label", "series_description", "path"]
        agg[out_cols].to_csv(out / f"predictions_series_{split}.csv", index=False)
        agg[~agg["correct"]][out_cols].to_csv(out / f"failures_series_{split}.csv", index=False)

        calibration(agg["confidence"].tolist(), agg["correct"].tolist(),
                    out / f"calibration_series_{split}.json", out / f"calibration_series_{split}.png")
        return slice_f1, series_f1, metrics

    best_val = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, loss_sum = 0, 0.0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optim.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optim.step()
            loss_sum += float(loss.item()) * len(y)
            total += len(y)
        train_loss = loss_sum / max(total, 1)

        probs, ys, idxs = collect_probs(val_loader, args.tta)
        agg, spred = series_metrics(probs, ys, idxs, val_df)
        val_series_f1 = f1_score(agg["y"].to_numpy(), spred, average="macro", zero_division=0)
        val_slice_f1 = f1_score(ys, probs.argmax(1), average="macro", zero_division=0)
        sched.step()
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_series_macro_f1": float(val_series_f1),
            "val_slice_macro_f1": float(val_slice_f1),
            "lr": float(optim.param_groups[0]["lr"]),
        })
        print(f"[{mod}] epoch {epoch}/{args.epochs} loss={train_loss:.4f} "
              f"val_series_f1={val_series_f1:.4f} val_slice_f1={val_slice_f1:.4f}")
        if val_series_f1 >= best_val:
            best_val = val_series_f1
            torch.save({"model_state": model.state_dict(), "labels": labels, "args": vars(args)},
                       out / "model_best.pt")

    (out / "history.json").write_text(json.dumps(history, indent=2))

    ckpt = torch.load(out / "model_best.pt", map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    val_slice_f1, val_series_f1, val_metrics = run_eval(val_loader, val_df, "val")
    test_slice_f1, test_series_f1, test_metrics = run_eval(test_loader, test_df, "test")

    summary = {
        "modality": mod,
        "labels": labels,
        "n_slices": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "n_series": {
            "train": int(train_df["series_uid"].nunique()),
            "val": int(val_df["series_uid"].nunique()),
            "test": int(test_df["series_uid"].nunique()),
        },
        "val_slice_macro_f1": float(val_slice_f1),
        "val_series_macro_f1": float(val_series_f1),
        "test_slice_macro_f1": float(test_slice_f1),
        "test_series_macro_f1": float(test_series_f1),
        "test_series_accuracy": test_metrics["series"]["accuracy"],
        "test_series_accuracy_top2": test_metrics["series"]["accuracy_top2"],
        "best_val_series_macro_f1": float(best_val),
        "by_source_test": {
            str(k): int(v) for k, v in
            pd.read_csv(out / "predictions_series_test.csv")["source"].value_counts().items()
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"[{mod}] artifacts -> {out}")


if __name__ == "__main__":
    main()
