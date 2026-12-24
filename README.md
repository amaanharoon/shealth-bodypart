# Shealth AI Hackathon — Problem 1: Body Part Recognition from Medical Images

End-to-end pipeline to classify body part/region from radiology images (X-ray, CT, MRI) using image content (not metadata).

## What this does
- **X-ray:** body-part classification (e.g., Chest, Spine, Skull, Pelvis, Shoulder, Hand, Knee, Foot)
- **CT/MRI:** body-region classification at **series level** using representative 2D slices (e.g., Brain, Thorax, Abdomen, Pelvis, Spine, Limb joints)

## Project structure
```
configs/              # dataset/model configs
data/
  raw/                # downloaded datasets (not committed)
  processed/          # splits/manifests/preprocessed slices
docs/                 # dataset justification, EDA notes
notebooks/            # EDA / experiments
scripts/              # download/preprocess/train/eval entrypoints
src/shealth_bodypart/ # library code
models/               # trained model artifacts
outputs/              # metrics, plots, confusion matrices
```

## Quick start (Docker)

The image bakes in the three trained checkpoints (`models/xray_coarse.pt`,
`models/ct_region.pt`, `models/mr_region.pt`) and a small 11-case sample pack
(`data/samples`: 5 X-ray, 3 CT, 3 MRI). No dataset download is needed to verify
the pipeline.

```bash
# 1) Real inference pipeline (X-ray + CT + MRI) on the bundled sample pack.
docker compose up --build

# Artifacts:
#   outputs/pipeline_run/report.md    <- human-readable
#   outputs/pipeline_run/report.json  <- full predictions

# 2) Interactive Streamlit demo.
docker compose --profile demo up --build demo
# open http://localhost:8501

# 3) Optional: evaluate the real TCIA test split (requires data/ on the host).
docker compose --profile eval up --build pipeline-eval
# Artifacts: outputs/pipeline_eval/report.md
```

Expected smoke-test result: `5/5` X-ray, `3/3` CT, `3/3` MRI correct. If the
checkpoints are missing from a fresh checkout, regenerate them first:

```bash
.venv/bin/python scripts/export_models.py        # outputs/* -> models/
.venv/bin/python scripts/build_demo_samples.py    # rebuild data/samples
```

If your Docker install only has the standalone binary, use `docker-compose`
instead of `docker compose`.

## Local setup (optional)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/export_models.py
python -m src.shealth_bodypart.pipeline --config configs/default.yaml
streamlit run scripts/demo.py   # optional UI
```

## Pipeline stages
1. **Preprocess**: load DICOM/images, apply VOI LUT/windowing + MONOCHROME1 handling, resize, extract representative CT/MRI slices, build **patient-level** train/val/test splits, remove near-duplicates.
2. **EDA**: class/modality distributions, imbalance, label noise, visually similar classes, metadata-vs-image reliability.
3. **Features**: compare DICOM metadata features vs image features.
4. **Train**: modality-specific models (X-ray/CT/MRI) with imbalance handling.
5. **Evaluate**: Macro-F1 on held-out test split, per-class report + confusion matrices, reported separately per modality; calibration + failure-case analysis.

## X-ray quick commands (current MVP)
```bash
# Predict a DICOM/PNG/JPG (region + confidence + needs_review)
.venv/bin/python scripts/predict_xray.py --image /path/to/image.dcm

# Train coarse baseline (PNG-fast; default)
.venv/bin/python scripts/train_xray_baseline.py --manifest data/processed/manifest_xray_unifesp_clean.csv --outdir outputs/xray_baseline_full

# Train coarse baseline using DICOM loader (slower, closer to DICOM inference)
.venv/bin/python scripts/train_xray_baseline.py --manifest data/processed/manifest_xray_unifesp_clean.csv --outdir outputs/xray_coarse_dicom --use-dicom
```

**Safety note:** the predictor returns `needs_review` when confidence is low, coarse/fine models disagree, DICOM metadata conflicts with the image prediction, or the model predicts generic `Other`. When the coarse model falls into generic `Other`, the predictor may transparently override to a concrete fine-model/DICOM-metadata suggestion (kept as `needs_review`, with raw predictions included). Do not auto-trust underrepresented anatomy (known ankle/leg failure case) without review.

## CT/MRI quick commands (series-level)
```bash
# 1) Build a balanced series-level dataset from public TCIA collections.
#    Downloads 7 representative slices per series (not full volumes).
.venv/bin/python scripts/build_tcia_ctmr_dataset.py --target-per-class 40 --label-source auto

# 2) Visual QA of labels (one montage per modality).
.venv/bin/python scripts/qa_ctmr_montage.py

# 3) Train CT / MRI region classifiers (ResNet18, patient-level split).
.venv/bin/python scripts/train_ctmr.py --modality CT --outdir outputs/ct_region_baseline --epochs 12 --validate --tta
.venv/bin/python scripts/train_ctmr.py --modality MR --outdir outputs/mr_region_baseline --epochs 12 --validate --tta

# 4) Predict a series (DICOM folder or single file); metadata is used only for QA.
.venv/bin/python scripts/predict_ctmr.py --input /path/to/series_dir

# 5) Generate procedural synthetic CT/MR phantoms (no patient data) and test.
.venv/bin/python scripts/generate_synthetic_ctmr.py
.venv/bin/python scripts/predict_ctmr.py --input data/raw/generated_ctmr/MR/brain
```
Primary metrics are **series-level** (mean softmax over a series' slices plus horizontal-flip TTA); slice-level metrics are also written. See `summary.json`, `metrics_{val,test}.json`, `confusion_series_test.png`, `failures_series_test.csv`, and `calibration_series_test.png` in each output dir.

### CT/MRI baseline results (TCIA, image-only labels)

| Modality | Classes | Series (train/val/test) | Test Macro-F1 | Test accuracy | Top-2 accuracy |
|---|---|---|---|---|---|
| CT | 5 (Head, Thorax, Abdomen, Pelvis, Spine) | 141 / 30 / 29 | **0.835** | 0.828 | 0.966 |
| MRI | 6 (Head, Breast, Pelvis, Abdomen, Spine, Limb) | 164 / 38 / 34 | **0.901** | 0.912 | 0.971 |

Known weaknesses: CT `Abdomen` ↔ `Pelvis` boundary series (delayed liver/bladder, sagittal/coronal reformats) account for most CT errors; MRI pelvis is the weakest class (delayed pelvic scans). Localizer/scout series were excluded. Test sets are small (5–6 series/class), so these numbers are baselines, not final claims.

External sanity check with web JPEGs (not DICOM) confirmed the limits: an MRI brain image → `Head` 0.999 ✅, but an abdominal CT image (display-rendered, likely a reformat) → `Spine`/`Pelvis` ❌ with <1% `Abdomen` probability. The model is orientation-sensitive, so run it on properly oriented DICOM series, or keep the metadata-conflict guard (`needs_review`) mandatory. Results: `outputs/ctmr_qa/user_test/`.

## Data
See `docs/DATASETS.md`. Raw data is not committed. Place/download datasets under `data/raw/` and generate manifests under `data/processed/`.

## Outputs
- `outputs/metrics_*.json` – Macro-F1 / per-class metrics per modality
- `outputs/confusion_matrix_*.png` – confusion matrices
- `outputs/calibration_*.png` – confidence calibration plots
- `outputs/failures_*.csv` – failure cases for review

### Generate report assets

Generate labelled plots and a compact JSON summary from the prepared manifests and
held-out test predictions. This creates `outputs/report_assets/` with class and
split balance plots, per-class/test performance plots, confusion matrices, and
`summary.json`. CT/MRI counts are at series level; X-ray counts are at image level.

```bash
.venv/bin/python scripts/build_report_assets.py
```

Paths can be overridden with `--xray-manifest`, `--ctmr-manifest`,
`--xray-eval-dir`, `--ct-eval-dir`, `--mr-eval-dir`, and `--outdir`.

## Notes
- No patient leakage: splits are grouped by patient/study/series ID (configurable).
- Pretrained models may be used; cite sources in `docs/DATASETS.md` and report.
