#!/usr/bin/env bash
set -euo pipefail
CONFIG=${1:-configs/default.yaml}
echo "[xray] manifest+EDA+train+eval"
python3 scripts/build_manifest_unifesp.py --project-root . --multi-label drop_conflicting
python3 scripts/eda_xray.py --manifest data/processed/manifest_xray_unifesp_clean.csv --outdir outputs/eda_xray
python3 scripts/train_xray_baseline.py --manifest data/processed/manifest_xray_unifesp_clean.csv --outdir outputs/xray_baseline_full --epochs 5 --batch-size 32
echo "[xray] done. See outputs/xray_baseline_full/summary.json"
