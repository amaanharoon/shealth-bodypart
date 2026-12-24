# Dataset Plan (Problem 1)

Goal: public, citable datasets with body-part/region labels for **X-ray, CT, MRI**. Use image content as the primary signal; metadata only for comparison/feature analysis.

## 1) X-ray (body part)
### Primary candidate: VinDr-BodyPartXR (VinBigdata)
- **Source:** https://vindr.ai/datasets/bodypartxr (paper: https://arxiv.org/abs/2108.06490)
- **Modality:** X-ray (DICOM)
- **Size:** 16,093 images (train 11,159 / test 4,934) per project page/paper
- **Labels:** 5 body-part groups used in benchmark — *abdominal, adult chest, pediatric chest, spine, others* (verify exact label list from dataset metadata on download)
- **Why:** Public, DICOM, curated for body-part classification; includes patient/study identifiers for leakage-safe splitting.
- **Use:** main X-ray benchmark; optionally map/extend to hackathon target parts (Chest/Spine/Skull/Pelvis/Shoulder/Hand/Knee/Foot) via a secondary dataset if label granularity is insufficient.

### Secondary/augmentation (for finer X-ray parts)
- **UNIFESP X-Ray Body Part Classification (Kaggle):** https://www.kaggle.com/datasets/felipekitamura/unifesp-xray-bodypart-classification
  - PNG images + categorical labels (22 classes incl. Abdomen, Ankle, Cervical/Thoracic/Lumbar Spine, Chest, Clavicles, Elbow, Feet, Finger, Forearm, Hand, Hip, Knee, Lower Leg, Pelvis, Shoulder, Skull, Thigh, Wrist, Others). Good for finer part coverage.
- **X-ray Body Images in PNG (UNIFESP competition):** https://www.kaggle.com/datasets/ibombonato/xray-body-images-in-png-unifesp-competion
- **NIH ChestX-ray14 (chest-only, sanity/imbalance reference):** https://docs.cloud.google.com/healthcare-api/docs/resources/public-datasets/nih-chest

**Decision rule:** If VinDr-BodyPartXR labels are coarse (5 classes), train/evaluate on (a) VinDr 5-class benchmark AND (b) UNIFESP fine-grained benchmark; report both clearly.

## 2) CT (body region, series-level)
### Implemented: TCIA multi-collection series sample (public NBIA API)
Script: `scripts/build_tcia_ctmr_dataset.py` (downloads representative slices, writes manifest + patient-level split).

**Why TCIA:** fully public, no DUA for the queried collections, real clinical DICOM series, and the NBIA API can serve individual slices (so we do not download hundreds of GB).

**CT regions and collections (40 series/class target):**
- **Head** — head/neck CT protocols from `ACRIN-NSCLC-FDG-PET`, `EAY131`, `CPTAC-CM`, `CMB-MEL`, `TCGA-THCA`, `CPTAC-AML`, `NSCLC Radiogenomics`, ...
- **Thorax** — `LIDC-IDRI`, `NSCLC-Radiomics`, `TCGA-LUAD/LUSC`, `CPTAC-LSCC/LUAD`, `COVID-19-NY-SBU`, `CMB-LCA`, ...
- **Abdomen** — `TCGA-KIRC`, `TCGA-LIHC`, `CPTAC-PDA`, `HCC-TACE-Seg`, `CPTAC-UCEC`, `CMB-CRC`, ...
- **Pelvis** — `TCGA-OV/UCEC/BLCA`, `Prostate-Anatomical-Edge-Cases`, `StageII-Colorectal-CT`, `CT COLONOGRAPHY`, ...
- **Spine** — `EAY131`, `Spine-Mets-CT-SEG`, `CMB-OV/MEL`, `COVID-19-NY-SBU`, `VAREPOP-APOLLO`, ...

**Label policy (important):** TCIA `BodyPartExamined` is unreliable for CT (e.g. several lung CT series in `CMB-LCA/BRCA/PCA` are tagged `HEAD`). CT labels are therefore curated from **unambiguous `SeriesDescription` region keywords**, with positioning phrases (e.g. "Head First Supine"), whole-body/torso descriptions, and scout/localizer/topogram/derived series excluded. This is documented as a curation step; the trained model only sees pixels, never metadata.

**Sampling:** 40 series/region, spread round-robin across collections; max 1 series per patient (2 only if a class is short). 7 central slices/series are downloaded via `getSingleImage`. Patient-level 70/15/15 split.

**Current counts:** 200 CT series (~1400 slices) across 5 regions, from ~20 public collections.

## 3) MRI (body region, series-level)
### Implemented: TCIA multi-collection series sample (public NBIA API)
**MRI regions and collections (40 series/class target):**
- **Head/Brain** — `UPENN-GBM`, `ICDC-Glioma`, `Vestibular-Schwannoma-MC-RC`, `CMB-BRCA/LCA`, ...
- **Breast** — `ACRIN-Contralateral-Breast-MR`, `ISPY1/2`, `Duke-Breast-Cancer-MRI`, `TCGA-BRCA`, `QIN-BREAST`, ...
- **Pelvis/Prostate** — `PROSTATEx`, `Prostate-MRI-US-Biopsy`, `TCGA-PRAD/BLCA/CESC`, `Prostate Fused-MRI-Pathology`, ...
- **Abdomen** — `TCGA-LIHC/KIRC/KIRP`, `CPTAC-PDA/CCRCC`, `PDMR-Texture-Analysis`, ...
- **Spine** — `ACRIN-6698`, `CMB-MML/LCA/BRCA`, `VAREPOP-APOLLO`, ...
- **Limb (extremity)** — `QIN-SARCOMA`, `Soft-tissue-Sarcoma`, `CPTAC-SAR`, `EA1141`, `TCGA-SARC`, ...

**Label policy:** TCIA `BodyPartExamined` is also unreliable for MRI (e.g. ISPY2/ACRIN-6698 breast DCE series tagged `TSPINE`, EA1141 breast series tagged `EXTREMITY`). MR labels are therefore curated in this order:
1. **Collection prior** for single-anatomy collections (ISPY1/2, ACRIN-6698, EA1141, TCGA-BRCA → Breast; PROSTATEx, TCGA-PRAD, TCGA-CESC → Pelvis; TCGA-KIRC/KIRP/LIHC, CPTAC-PDA → Abdomen; QIN-SARCOMA, Soft-tissue-Sarcoma → Limb; UPENN-GBM, ICDC-Glioma → Head).
2. **Unambiguous `SeriesDescription` region keyword** (with positioning/whole-body phrases excluded).
3. `BodyPartExamined` for multi-anatomy collections (CMB-*, EAY131, VAREPOP-APOLLO).

**Current counts:** 236 MR series (~1652 slices) across 6 regions (4 localizer series removed after QA).

## 3b) Preprocessing for CT/MRI
- CT: modality LUT to HU, then a wide window (-300..300 HU) so lungs and soft tissue are both visible.
- MR: 1st–99th percentile intensity clipping, then min-max; `MONOCHROME1` inverted.
- 7 central slices per series (15–85% of the volume) to avoid table/scout/edge slices.
- Model is trained on slices; **evaluation is aggregated per series** (mean softmax across the 7 slices), matching the series-level task.


## 4) Splits & leakage control (all modalities)
- Split by **patient/study ID** (never by image/series only).
- Ratios: 70/15/15 train/val/test (stratified by label where possible).
- Remove near-duplicates using perceptual hash (pHash/dhash) within and across splits.
- Report final counts per split/class/modality.

## 5) Known risks / notes
- Label noise and "Others" class ambiguity (esp. VinDr/UNIFESP).
- Domain shift across scanners/institutions.
- CT/MRI 3D volumes: we intentionally use representative 2D slices (middle slices + intensity-based selection) per series.
- Metadata may be missing/inconsistent — this is the problem; do not rely on it for labels.

## 6) Download/access checklist
- [x] CT/MRI TCIA: `scripts/build_tcia_ctmr_dataset.py` (public NBIA API, no login) -> `data/processed/manifest_ctmr_tcia.csv`
- [ ] VinDr-BodyPartXR: request/download (may require DUA form)
- [x] UNIFESP X-ray: Kaggle download (`kaggle datasets download ...`)
- [ ] Optional MRI: fastMRI knee / OASIS / BraTS for external validation (access request as needed)
- [x] Record exact commands, counts, label policy in this file
