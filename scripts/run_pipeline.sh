#!/usr/bin/env bash
set -euo pipefail

echo "[shealth-bodypart] Inference pipeline entrypoint"
echo "Models: X-ray / CT / MRI region classifiers (see models/README.md)"
echo ""

CONFIG=${1:-configs/default.yaml}

if [ ! -f "$CONFIG" ]; then
  echo "Config not found: $CONFIG" >&2
  exit 1
fi

exec python -m src.shealth_bodypart.pipeline --config "$CONFIG"
