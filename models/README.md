# Packaged models

Copied from the training runs by `scripts/export_models.py`.

| File | Source | Description | Size |
|---|---|---|---|
| `xray_coarse.pt` | `outputs/xray_coarse_all4/model_best.pt` | X-ray coarse (9 classes) | 43 MB |
| `ct_region.pt` | `outputs/ct_region_baseline/model_best.pt` | CT region (5 classes, series-level) | 43 MB |
| `mr_region.pt` | `outputs/mr_region_baseline/model_best.pt` | MRI region (6 classes, series-level) | 43 MB |

Label order is recorded in `labels.json`; metadata is never used at inference.
