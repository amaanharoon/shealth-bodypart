"""Real end-to-end inference pipeline used by ``docker compose up``.

It does three things:

1. Verifies the three trained checkpoints load (X-ray / CT / MRI).
2. Runs predictions on the bundled sample pack (``data/samples``) and reports
   accuracy per modality. This is a smoke test, not a benchmark.
3. Optionally evaluates a manifest (``--manifest``) on rows whose files are
   available, with a per-modality limit.

Artifacts are written to ``outputs/pipeline_run/`` (``report.json`` + ``report.md``).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

try:
    from .inference import Prediction, model_status, predict
except ImportError:  # when executed as ``python src/shealth_bodypart/pipeline.py``
    from shealth_bodypart.inference import Prediction, model_status, predict  # type: ignore


ROOT = Path(__file__).resolve().parents[2]


def _resolve_path(raw: str) -> Path | None:
    """Resolve manifest paths that may contain a host-specific repo prefix."""
    if not raw:
        return None
    p = Path(raw)
    if p.exists():
        return p
    text = str(raw).replace("\\", "/")
    marker = "/data/"
    if marker in text:
        candidate = ROOT / ("data/" + text.split(marker, 1)[1])
        if candidate.exists():
            return candidate
    candidate = ROOT / text.lstrip("./")
    if candidate.exists():
        return candidate
    return None


def _read_sample_labels(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            if not row.get("path"):
                continue
            target = _resolve_path(row["path"]) or (path.parent / row["path"])
            if not target.exists():
                target = path.parent / row["path"]
            rows.append({
                "modality": row["modality"].strip(),
                "path": target,
                "label": row["label"].strip(),
            })
    return rows


def _metrics(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    correct = sum(1 for r in rows if r["predicted"] == r["label"])
    labels = sorted({r["label"] for r in rows})
    result = {
        "n": len(rows),
        "correct": correct,
        "accuracy": round(correct / len(rows), 4),
    }
    if len(labels) > 1:
        try:
            from sklearn.metrics import f1_score

            result["macro_f1"] = round(
                float(f1_score(
                    [r["label"] for r in rows],
                    [r["predicted"] for r in rows],
                    labels=labels,
                    average="macro",
                    zero_division=0,
                )),
                4,
            )
        except Exception:  # noqa: BLE001
            pass
    return result


def run_samples(samples_dir: Path) -> list[dict]:
    labels_file = samples_dir / "labels.csv"
    if not labels_file.exists():
        raise FileNotFoundError(f"sample labels file not found: {labels_file}")
    results = []
    for item in _read_sample_labels(labels_file):
        try:
            pred = predict(item["path"], item["modality"], top_k=3)
            results.append({
                "modality": item["modality"],
                "path": str(item["path"]),
                "label": item["label"],
                "predicted": pred.label,
                "confidence": round(pred.confidence, 4),
                "needs_review": pred.needs_review,
                "review_reasons": pred.review_reasons,
                "correct": pred.label == item["label"],
            })
        except Exception as exc:  # noqa: BLE001
            results.append({
                "modality": item["modality"],
                "path": str(item["path"]),
                "label": item["label"],
                "predicted": None,
                "error": str(exc),
                "correct": False,
            })
    return results


def run_manifest(manifest: Path, split: str, limit: int) -> list[dict]:
    rows: list[dict] = []
    with manifest.open(newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("split") and row["split"] != split:
                continue
            modality = (row.get("modality") or "").strip()
            if not modality or modality.lower() not in {"xray", "ct", "mr"}:
                continue
            label = (row.get("label_coarse") or row.get("label") or "").strip()
            if not label:
                continue
            rows.append({
                "modality": modality.upper() if modality.lower() != "xray" else "xray",
                "label": label,
                "path": row.get("path") or row.get("png_path") or "",
                "series_uid": row.get("series_uid") or row.get("series_id") or "",
            })

    # Cap per modality; for CT/MR evaluate each series once.
    by_mod: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_mod[row["modality"]].append(row)
    chosen: list[dict] = []
    for modality, items in by_mod.items():
        if modality in {"CT", "MR"}:
            seen = set()
            unique = []
            for item in items:
                key = item["series_uid"] or item["path"]
                if key in seen:
                    continue
                seen.add(key)
                unique.append(item)
            items = unique
        chosen.extend(items[:limit])

    out = []
    for item in chosen:
        resolved = _resolve_path(item["path"])
        if resolved is None:
            out.append({**item, "predicted": None, "error": "file not found", "correct": False})
            continue
        target = resolved.parent if item["modality"] in {"CT", "MR"} else resolved
        try:
            pred = predict(target, item["modality"], top_k=3)
            out.append({
                "modality": item["modality"],
                "path": str(target),
                "label": item["label"],
                "predicted": pred.label,
                "confidence": round(pred.confidence, 4),
                "needs_review": pred.needs_review,
                "review_reasons": pred.review_reasons,
                "correct": pred.label == item["label"],
            })
        except Exception as exc:  # noqa: BLE001
            out.append({**item, "predicted": None, "error": str(exc), "correct": False})
    return out


def write_report(report: dict, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "report.json").write_text(json.dumps(report, indent=2))

    lines = [
        "# Docker pipeline report",
        "",
        f"- Generated: {report['generated_at']}",
        f"- Device: {report.get('device', 'unknown')}",
        "",
        "## Model status",
        "",
        "| Model | Available | Checkpoint |",
        "|---|---|---|",
    ]
    for kind, info in report["models"].items():
        lines.append(f"| {kind} | {'yes' if info.get('available') else 'NO'} | `{info.get('path')}` |")
    lines += ["", "## Sample smoke test", ""]
    if report["sample_metrics"]:
        lines += ["| Modality | n | Correct | Accuracy |", "|---|---|---|---|"]
        for modality, metrics in report["sample_metrics"].items():
            lines.append(f"| {modality} | {metrics['n']} | {metrics.get('correct', 0)} | {metrics.get('accuracy', 0):.3f} |")
        lines += ["", "| Modality | Expected | Predicted | Conf. | Review |", "|---|---|---|---|---|"]
        for row in report["samples"]:
            lines.append(
                f"| {row['modality']} | {row['label']} | {row.get('predicted')} | "
                f"{row.get('confidence', 0):.3f} | {row.get('needs_review')} |"
            )
    else:
        lines.append("_No sample pack found; skipped._")
    if report.get("manifest_metrics"):
        lines += ["", f"## Manifest evaluation (split={report['manifest_split']})", ""]
        lines += ["| Modality | n | Correct | Accuracy | Macro-F1 |", "|---|---|---|---|---|"]
        for modality, metrics in report["manifest_metrics"].items():
            lines.append(
                f"| {modality} | {metrics['n']} | {metrics.get('correct', 0)} | "
                f"{metrics.get('accuracy', 0):.3f} | {metrics.get('macro_f1', float('nan')):.3f} |"
            )
    lines += ["", "## Notes", "",
              "- Predictions come from image content only; DICOM metadata is used solely for review flags.",
              "- CT/MRI inputs are single slices or 7 central slices of a series, not full 3D volumes.",
              "- `needs_review=true` means do not trust automatically (low confidence, small margin, "
              "metadata conflict, or non-axial reformat).",
              ""]
    (outdir / "report.md").write_text("\n".join(lines))


def _load_config(path: str | None) -> dict:
    if not path:
        return {}
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise SystemExit(f"config not found: {cfg_path}")
    import yaml

    return yaml.safe_load(cfg_path.read_text()) or {}


def main() -> int:
    ap = argparse.ArgumentParser(description="Shealth body-region inference pipeline")
    ap.add_argument("--config", default=None, help="YAML config (see configs/default.yaml)")
    ap.add_argument("--samples", default=None, help="sample pack directory")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--manifest", default=None, help="optional manifest CSV for a real test-set evaluation")
    ap.add_argument("--split", default=None)
    ap.add_argument("--limit", type=int, default=None, help="max series/images per modality for manifest eval")
    args = ap.parse_args()

    cfg = _load_config(args.config)
    data_cfg = cfg.get("data", {}) or {}
    eval_cfg = cfg.get("eval", {}) or {}
    outputs_cfg = cfg.get("outputs", {}) or {}

    samples_dir = Path(args.samples or data_cfg.get("samples") or ROOT / "data" / "samples")
    outdir = Path(args.outdir or (Path(outputs_cfg.get("dir", ROOT / "outputs")) / "pipeline_run"))
    manifest_arg = args.manifest
    if manifest_arg is None and eval_cfg.get("enabled"):
        manifest_arg = data_cfg.get("manifest")
    split = args.split or eval_cfg.get("split") or "test"
    limit = args.limit if args.limit is not None else int(eval_cfg.get("limit", 25))

    print("=" * 64)
    print("Shealth body-region pipeline")
    print("=" * 64)
    if args.config:
        print(f"config: {args.config}")

    models = model_status(load=True)
    for kind, info in models.items():
        mark = "OK  " if info.get("available") and info.get("loaded", True) else "MISS"
        print(f"[{mark}] {kind:4s} {info.get('path') or '(not found)'}")
        if info.get("error"):
            print(f"       error: {info['error']}")

    if not all(info.get("available") for info in models.values()):
        print("\nERROR: one or more checkpoints are missing.")
        print("Run `python scripts/export_models.py` from the repo root, or set SHEALTH_MODEL_DIR.")
        return 1

    samples: list[dict] = []
    sample_metrics: dict[str, dict] = {}
    if (samples_dir / "labels.csv").exists():
        print(f"\nRunning sample pack: {samples_dir}")
        samples = run_samples(samples_dir)
        grouped: dict[str, list[dict]] = defaultdict(list)
        for row in samples:
            grouped[row["modality"]].append(row)
        for modality, rows in grouped.items():
            sample_metrics[modality] = _metrics(rows)
        for row in samples:
            status = "ok " if row.get("correct") else "ERR"
            print(
                f"  [{status}] {row['modality']:5s} expected={row['label']:<10s} "
                f"pred={str(row.get('predicted')):<10s} conf={row.get('confidence', 0):.3f}"
                + ("  needs_review" if row.get("needs_review") else "")
            )
    else:
        print(f"\nNo sample pack at {samples_dir} (skipping).")

    manifest_rows: list[dict] = []
    manifest_metrics: dict[str, dict] = {}
    manifest_path: Path | None = None
    if manifest_arg:
        manifest_path = Path(manifest_arg)
        if manifest_path.exists():
            print(f"\nEvaluating manifest: {manifest_path} (split={split}, limit={limit}/modality)")
            manifest_rows = run_manifest(manifest_path, split, limit)
            grouped = defaultdict(list)
            for row in manifest_rows:
                grouped[row["modality"]].append(row)
            for modality, rows in grouped.items():
                manifest_metrics[modality] = _metrics(rows)
        else:
            print(f"\nManifest not found: {manifest_path} (skipping).")

    device = models["xray"].get("device", "unknown")
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": device,
        "models": models,
        "samples": samples,
        "sample_metrics": sample_metrics,
        "manifest": str(manifest_path) if manifest_path else None,
        "manifest_split": split,
        "manifest_results": manifest_rows,
        "manifest_metrics": manifest_metrics,
    }
    write_report(report, outdir)

    print("\nSummary")
    print("-" * 64)
    if sample_metrics:
        for modality, metrics in sample_metrics.items():
            print(f"  samples {modality:5s}: {metrics.get('correct', 0)}/{metrics['n']} correct")
    if manifest_metrics:
        for modality, metrics in manifest_metrics.items():
            print(
                f"  {modality:5s}: n={metrics['n']} acc={metrics.get('accuracy', 0):.3f}"
                + (f" macro_f1={metrics['macro_f1']:.3f}" if "macro_f1" in metrics else "")
            )
    print(f"\nArtifacts: {outdir / 'report.json'} , {outdir / 'report.md'}")
    print("Pipeline complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
