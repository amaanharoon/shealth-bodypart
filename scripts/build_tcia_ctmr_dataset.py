#!/usr/bin/env python3
"""Build a series-level CT/MRI body-region dataset from public TCIA collections.

Strategy
--------
TCIA's public NBIA API exposes series-level metadata (Modality, BodyPartExamined,
Collection, PatientID, ImageCount, FileSize) and can serve individual DICOM
slices.  We:
  1. Select a balanced set of series per coarse body region, spread across
     collections and patients.
  2. Download a small number of representative slices per series (not the full
     volume) via getSOPInstanceUIDs + getSingleImage.
  3. Keep the central slices of each series and write a slice-level manifest
     with a patient-level train/val/test split.

Labels are curated from image/collection evidence rather than raw
`BodyPartExamined`, which is a known limitation documented in docs/DATASETS.md:
  - CT: unambiguous region keywords from `SeriesDescription`
  - MR: known single-anatomy collections are mapped directly; otherwise an
    unambiguous description keyword wins, then `BodyPartExamined`.
The model itself never sees metadata at inference time.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1"

CT_CLASSES = {
    "Head": ["HEAD", "SKULL", "BRAIN", "HEADNECK", "NECK"],
    "Thorax": ["CHEST", "LUNG", "MEDIASTINUM", "ESOPHAGUS"],
    "Abdomen": ["ABDOMEN", "LIVER", "KIDNEY", "PANCREAS", "STOMACH", "ADRENAL", "SPLEEN"],
    "Pelvis": ["PELVIS", "PROSTATE", "BLADDER", "OVARY", "UTERUS", "CERVIX", "ANUS"],
    "Spine": ["LSPINE", "TSPINE", "CSPINE", "SPINE"],
}
MR_CLASSES = {
    "Head": ["BRAIN", "HEAD", "HEADNECK", "NECK", "SKULL"],
    "Breast": ["BREAST"],
    "Pelvis": ["PROSTATE", "PELVIS", "BLADDER", "CERVIX", "ANUS", "UTERUS", "OVARY"],
    "Abdomen": ["ABDOMEN", "LIVER", "KIDNEY", "PANCREAS", "STOMACH", "ADRENAL", "SPLEEN"],
    "Spine": ["LSPINE", "TSPINE", "CSPINE", "SPINE"],
    "Limb": [
        "KNEE", "EXTREMITY", "LOWERLIMB", "THIGH", "CALF", "SHOULDER",
        "FOOT", "LEG", "ARM", "HAND", "ANKLE", "ELBOW", "WRIST", "HIP",
    ],
}
CLASSES = {"CT": CT_CLASSES, "MR": MR_CLASSES}

# Region keywords found in SeriesDescription. These are used to curate labels
# because TCIA's BodyPartExamined field is unreliable for some collections
# (e.g. lung CTs tagged "HEAD" in CMB-LCA / CMB-BRCA, and breast MRI tagged
# "TSPINE" in ISPY2 / ACRIN-6698).
REGION_KEYWORDS = {
    "Head": ["head", "brain", "skull", "cranial", "neuro", "orbit", "sinus", "face",
             "mandible", "temporal", "neck", "h&n"],
    "Thorax": ["chest", "lung", "thorax", "thora", "mediastin", "esoph", "pulmonary",
               "pleura", "rib"],
    "Abdomen": ["abdomen", "abdominal", "abd", "liver", "kidney", "renal", "pancrea",
                "stomach", "adrenal", "spleen", "hepat", "biliary"],
    "Pelvis": ["pelvis", "pelvic", "prostat", "bladder", "ovar", "uter", "cervix",
               "rectum", "rectal", "colon", "anus"],
    "Spine": ["spine", "vertebr", "myeloma", "l spine", "t spine", "lspine", "tspine",
              "cspine", "c-spine"],
    "Breast": ["breast", "mammo"],
    "Limb": ["knee", "thigh", "calf", "leg", "upper arm", "lower arm", "forearm", "arm",
             "hand", "wrist", "ankle", "elbow", "shoulder", "extremity", "hip", "foot",
             "femur", "tibia", "humerus", "sarcoma",
             "lower stk", "lwr stk", "upper stk", "upr stk"],
}
REGION_PATTERNS = {
    k: [re.compile(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])") for w in words]
    for k, words in REGION_KEYWORDS.items()
}

# Positioning phrases are not anatomy: "Head First Supine" is a table direction.
POSITIONING_RE = re.compile(r"head\s*[-/ ]?first|feet\s*[-/ ]?first|supine|prone|decubitus")
# Whole-body or torso-coverage descriptions span several regions and are not a
# single body-region label.
WHOLE_BODY_RE = re.compile(
    r"whole[\s_-]*body|total[\s_-]*body|skull\s*base\s*to\s*thigh|vertex\s*to\s*thigh"
    r"|c\s*/\s*a\s*/\s*p|chest\s*[/,&]\s*abd|abd\w*\s*[/,&]\s*pelv|\bwb\b"
)

# Collections that image one anatomy by design. Inside these collections the
# series-level BodyPartExamined is often wrong (e.g. an ISPY2 breast DCE series
# tagged TSPINE), so the collection prior is used instead.
SINGLE_ANATOMY = {
    "MR": {
        # head / brain
        "UPENN-GBM": "Head", "ICDC-Glioma": "Head",
        "Vestibular-Schwannoma-MC-RC": "Head", "Vestibular-Schwannoma-SEG": "Head",
        # breast
        "ISPY1": "Breast", "ISPY2": "Breast", "ACRIN-6698": "Breast",
        "EA1141": "Breast", "TCGA-BRCA": "Breast", "Duke-Breast-Cancer-MRI": "Breast",
        "QIN-BREAST": "Breast", "Breast-MRI-NACT-Pilot": "Breast",
        "ACRIN-Contralateral-Breast-MR": "Breast", "QIN Breast DCE-MRI": "Breast",
        "Advanced-MRI-Breast-Lesions": "Breast", "BREAST-DIAGNOSIS": "Breast",
        "RIDER Breast MRI": "Breast",
        # pelvis / prostate / gyn
        "PROSTATEx": "Pelvis", "Prostate-MRI-US-Biopsy": "Pelvis",
        "TCGA-PRAD": "Pelvis", "Prostate-3T": "Pelvis", "PROSTATE-MRI": "Pelvis",
        "Prostate Fused-MRI-Pathology": "Pelvis", "PROSTATE-DIAGNOSIS": "Pelvis",
        "QIN-PROSTATE-Repeatability": "Pelvis", "TCGA-CESC": "Pelvis",
        "TCGA-BLCA": "Pelvis", "TCGA-UCEC": "Pelvis", "CPTAC-UCEC": "Pelvis",
        "ExACT": "Pelvis", "CC-Tumor-Heterogeneity": "Pelvis",
        # abdomen
        "TCGA-KIRC": "Abdomen", "TCGA-KIRP": "Abdomen", "TCGA-KICH": "Abdomen",
        "TCGA-LIHC": "Abdomen", "CPTAC-PDA": "Abdomen", "CPTAC-CCRCC": "Abdomen",
        "CMB-GEC": "Abdomen", "PDMR-Texture-Analysis": "Abdomen",
        "PDMR-521955-158-R4": "Abdomen", "PDMR-833975-119-R": "Abdomen",
        "PDMR-292921-168-R": "Abdomen", "PDMR-997537-175-T": "Abdomen",
        "PDMR-425362-245-T": "Abdomen", "PDMR-BL0293-F563": "Abdomen",
        # limb / sarcoma
        "QIN-SARCOMA": "Limb", "Soft-tissue-Sarcoma": "Limb", "CPTAC-SAR": "Limb",
    },
    "CT": {},
}
BPE_TO_REGION = {
    "CT": {bp: lab for lab, bps in CT_CLASSES.items() for bp in bps},
    "MR": {bp: lab for lab, bps in MR_CLASSES.items() for bp in bps},
}

# Collections that are phantoms / animal studies / synthetic.
BAD_COLLECTION_SUBSTR = ["phantom", "mouse", "qiqa", "nema", "synthetic", "pseudo", "midi-b"]
# Series descriptions that are not diagnostic anatomy.
BAD_DESC_SUBSTR = [
    "localizer", "localiser", "scout", "topogram", "surview", "screen save",
    "patient protocol", "dose report", "derived", "segmentation", "label",
    "mask", "mip", "3d render", "3 plane loc", "3-plane loc", "sag loc",
]


def _get(url: str, params: dict, retries: int = 4, timeout: int = 180) -> bytes:
    q = url + "?" + urllib.parse.urlencode(params)
    last = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(q, headers={"User-Agent": "Mozilla/5.0 shealth-hackathon"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"request failed after {retries}: {q}: {last}")


def get_json(endpoint: str, params: dict):
    return json.loads(_get(API + endpoint, params).decode("utf-8", errors="ignore"))


def load_metadata(modality: str, cache_dir: Path) -> list[dict]:
    p = cache_dir / f"tcia_{modality.lower()}_series.json"
    if p.exists():
        return json.loads(p.read_text())
    print(f"fetching all {modality} series metadata from TCIA (may take a minute)...")
    data = get_json("/getSeries", {"Modality": modality})
    cache_dir.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data))
    return data


def is_bad(row: dict) -> bool:
    coll = (row.get("Collection") or "").lower()
    if any(s in coll for s in BAD_COLLECTION_SUBSTR):
        return True
    desc = (row.get("SeriesDescription") or "").lower()
    if any(s in desc for s in BAD_DESC_SUBSTR):
        return True
    try:
        if int(row.get("ImageCount") or 0) < 8:
            return True
        if int(row.get("FileSize") or 0) < 50_000:
            return True
    except (TypeError, ValueError):
        return True
    return False


def derive_desc_region(row: dict) -> str | None:
    """Unambiguous region from SeriesDescription only.

    StudyDescription is deliberately ignored: whole-body PET/CT studies often
    contain words like "SKULL-THIGHS" or "Wholebody_First_Head" that do not
    describe the series itself. Positioning phrases ("Head First Supine") and
    whole-body/torso-coverage descriptions are stripped before matching.
    """
    text = (row.get("SeriesDescription") or "").lower()
    text = POSITIONING_RE.sub(" ", text)
    if WHOLE_BODY_RE.search(text):
        return None
    matches = [k for k, pats in REGION_PATTERNS.items() if any(p.search(text) for p in pats)]
    return matches[0] if len(matches) == 1 else None


def derive_region(row: dict, modality: str, label_source: str) -> str | None:
    """Return a coarse region for a series, or None if it cannot be labeled."""
    desc_region = derive_desc_region(row)
    bpe_region = BPE_TO_REGION.get(modality, {}).get((row.get("BodyPartExamined") or "").upper())
    collection_region = SINGLE_ANATOMY.get(modality, {}).get(row.get("Collection") or "")

    if label_source == "auto":
        if modality == "CT":
            return desc_region
        # MR: collection prior -> unambiguous description -> metadata, and
        # reject a description/metadata conflict for multi-anatomy collections.
        if collection_region is not None:
            return collection_region
        if desc_region is not None:
            return desc_region
        if bpe_region is not None:
            return bpe_region
        return None

    if label_source == "desc":
        return desc_region
    if label_source == "bpe":
        if desc_region is not None and bpe_region is not None and desc_region != bpe_region:
            return None
        return bpe_region
    # hybrid: prefer an unambiguous description, fall back to metadata
    return desc_region if desc_region is not None else bpe_region


def label_rows(all_rows: list[dict], modality: str, label_source: str) -> list[dict]:
    out = []
    for r in all_rows:
        if is_bad(r):
            continue
        lab = derive_region(r, modality, label_source)
        if lab is None:
            continue
        r = dict(r)
        r["_derived_label"] = lab
        out.append(r)
    return out


def select_series(all_rows: list[dict], class_map: dict, target_per_class: int, seed: int):
    rng = random.Random(seed)
    selected = []
    stats = {}
    for label in class_map:
        rows = [r for r in all_rows if r.get("_derived_label") == label]
        # de-dupe by SeriesInstanceUID
        uniq = {}
        for r in rows:
            uniq[r["SeriesInstanceUID"]] = r
        rows = list(uniq.values())

        by_coll = defaultdict(list)
        for r in rows:
            by_coll[r.get("Collection") or "UNKNOWN"].append(r)
        # biggest collections first, but shuffle within collection
        colls = sorted(by_coll, key=lambda c: -len(by_coll[c]))
        for c in colls:
            rng.shuffle(by_coll[c])

        # round-robin across collections for diversity
        chosen = []
        patient_count = Counter()
        ptr = {c: 0 for c in colls}
        active = list(colls)
        while len(chosen) < target_per_class and active:
            next_active = []
            for c in active:
                lst = by_coll[c]
                picked = None
                while ptr[c] < len(lst):
                    cand = lst[ptr[c]]
                    ptr[c] += 1
                    pid = cand.get("PatientID") or ""
                    if patient_count[pid] < 1:
                        picked = cand
                        break
                if picked is not None:
                    chosen.append(picked)
                    patient_count[picked.get("PatientID") or ""] += 1
                    if len(chosen) >= target_per_class:
                        break
                if ptr[c] < len(lst):
                    next_active.append(c)
            active = next_active

        # if unique-patient rule was too strict, allow a 2nd series per patient
        if len(chosen) < target_per_class:
            taken = {r["SeriesInstanceUID"] for r in chosen}
            for r in rows:
                if len(chosen) >= target_per_class:
                    break
                if r["SeriesInstanceUID"] in taken:
                    continue
                pid = r.get("PatientID") or ""
                if patient_count[pid] < 2:
                    chosen.append(r)
                    taken.add(r["SeriesInstanceUID"])
                    patient_count[pid] += 1

        for r in chosen:
            r = dict(r)
            r["label_coarse"] = label
            selected.append(r)
        stats[label] = {
            "available_series": len(rows),
            "available_collections": len(by_coll),
            "selected_series": len(chosen),
            "selected_patients": len({r.get("PatientID") for r in chosen}),
            "selected_collections": dict(Counter(r.get("Collection") for r in chosen)),
        }
    return selected, stats


def assign_splits(selected: list[dict], seed: int):
    """Patient-level 70/15/15 split, stratified per class.

    A patient is assigned to one split globally (first class it appears in) so
    the same patient can never leak across train/test even if it appears under
    more than one region.
    """
    rng = random.Random(seed)
    global_split = {}

    def split_for(n: int) -> tuple[int, int, int]:
        if n <= 2:
            return max(n - 1, 1), n - max(n - 1, 1), 0
        n_val = max(1, int(round(n * 0.15)))
        n_test = max(1, int(round(n * 0.15)))
        n_train = n - n_val - n_test
        if n_train < 1:
            n_train = 1
            n_val = 1
            n_test = max(n - 2, 0)
        return n_train, n_val, n_test

    for label in sorted({r["label_coarse"] for r in selected}):
        rows = [r for r in selected if r["label_coarse"] == label]
        patients = sorted({r.get("PatientID") or r["SeriesInstanceUID"] for r in rows})
        rng.shuffle(patients)
        n_train, n_val, n_test = split_for(len(patients))
        for i, pid in enumerate(patients):
            if pid in global_split:
                continue
            if i < n_train:
                s = "train"
            elif i < n_train + n_val:
                s = "val"
            else:
                s = "test"
            global_split[pid] = s

    for r in selected:
        pid = r.get("PatientID") or r["SeriesInstanceUID"]
        r["split"] = global_split.get(pid, "train")
    return selected


def fetch_uid_list(row: dict):
    series_uid = row["SeriesInstanceUID"]
    try:
        resp = get_json("/getSOPInstanceUIDs", {"SeriesInstanceUID": series_uid})
        if isinstance(resp, dict):
            return series_uid, [], f"unexpected response: {str(resp)[:120]}"
        uids = [x["SOPInstanceUID"] for x in resp if isinstance(x, dict) and x.get("SOPInstanceUID")]
        return series_uid, uids, None
    except Exception as e:  # noqa: BLE001
        return series_uid, [], str(e)


def candidate_indices(n: int, n_candidates: int) -> list[int]:
    if n <= n_candidates:
        return list(range(n))
    return sorted({int(round(x)) for x in np.linspace(0, n - 1, n_candidates)})


def download_one(series_uid: str, sop: str, dest: Path) -> bool:
    try:
        data = _get(API + "/getSingleImage", {"SeriesInstanceUID": series_uid, "SOPInstanceUID": sop})
        if len(data) >= 1024:
            dest.write_bytes(data)
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def finalize_series(row: dict, out_root: Path, n_keep: int) -> list[dict]:
    """Decode candidates, keep central slices, and return manifest rows (or a failure)."""
    series_uid = row["SeriesInstanceUID"]
    label = row["label_coarse"]
    modality = row["Modality"]
    sdir = out_root / modality / label / series_uid
    cand_dir = sdir / ".candidates"
    downloaded = sorted(cand_dir.glob("*.dcm")) if cand_dir.exists() else []

    import pydicom
    from pydicom.errors import InvalidDicomError

    valid = []
    for p in downloaded:
        try:
            ds = pydicom.dcmread(str(p))
            arr = ds.pixel_array  # force decode; skip unsupported transfer syntaxes
            if arr is None or arr.size == 0:
                continue
            inst = ds.get("InstanceNumber", None)
            try:
                inst = int(inst)
            except (TypeError, ValueError):
                inst = None
            z = None
            ipp = ds.get("ImagePositionPatient", None)
            if ipp is not None and len(ipp) == 3:
                try:
                    z = float(ipp[2])
                except (TypeError, ValueError):
                    z = None
            sort_key = inst if inst is not None else (z if z is not None else 0.0)
            valid.append((sort_key, p, ds.Rows, ds.Columns))
        except (InvalidDicomError, Exception):  # noqa: BLE001
            continue

    if len(valid) < max(4, n_keep // 2):
        shutil.rmtree(sdir, ignore_errors=True)
        return [{"series_uid": series_uid, "ok": False, "error": f"only {len(valid)} decodable slices"}]

    valid.sort(key=lambda t: t[0])
    m = len(valid)
    if m <= n_keep:
        keep = valid
    else:
        # stay away from the very first/last slices (table / scout / edges)
        lo = int(round(m * 0.15))
        hi = int(round(m * 0.85))
        hi = max(hi, lo + n_keep)
        idxs2 = sorted({int(round(x)) for x in np.linspace(lo, min(hi, m - 1), n_keep)})
        keep = [valid[i] for i in idxs2]

    out_rows = []
    for j, (key, p, rows, cols) in enumerate(keep):
        final = sdir / f"slice_{j:02d}.dcm"
        if final.exists():
            final.unlink()
        shutil.move(str(p), str(final))
        out_rows.append({
            "path": str(final.resolve()),
            "split": row["split"],
            "label_coarse": label,
            "modality": modality,
            "patient_id": row.get("PatientID") or series_uid,
            "study_uid": row.get("StudyInstanceUID") or "",
            "series_uid": series_uid,
            "source": row.get("Collection") or "TCIA",
            "source_label": row.get("BodyPartExamined") or "",
            "series_description": row.get("SeriesDescription") or "",
            "slice_index": j,
            "slice_sort_key": key,
            "rows": int(rows),
            "cols": int(cols),
        })

    shutil.rmtree(cand_dir, ignore_errors=True)
    if not out_rows:
        shutil.rmtree(sdir, ignore_errors=True)
        return [{"series_uid": series_uid, "ok": False, "error": "no kept slices"}]
    return out_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modalities", default="CT,MR", help="comma list: CT,MR")
    ap.add_argument("--target-per-class", type=int, default=40)
    ap.add_argument("--n-keep", type=int, default=7, help="slices kept per series")
    ap.add_argument("--n-candidates", type=int, default=12, help="slices downloaded before central selection")
    ap.add_argument("--threads", type=int, default=8, help="parallel series metadata/SOP-list requests")
    ap.add_argument("--download-threads", type=int, default=24, help="parallel slice downloads")
    ap.add_argument("--process-threads", type=int, default=8, help="parallel slice selection/decoding")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--label-source", choices=["auto", "desc", "bpe", "hybrid"], default="auto",
                    help="auto: desc keywords for CT, BodyPartExamined for MR (with conflict rejection)")
    ap.add_argument("--cache-dir", default="data/raw/tcia_metadata")
    ap.add_argument("--out-root", default="data/raw/tcia_series")
    ap.add_argument("--manifest", default="data/processed/manifest_ctmr_tcia.csv")
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()

    modalities = [m.strip().upper() for m in args.modalities.split(",") if m.strip()]
    cache = Path(args.cache_dir)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    all_selected = []
    plan_stats = {}
    for mod in modalities:
        rows = load_metadata(mod, cache)
        rows = label_rows(rows, mod, args.label_source)
        selected, stats = select_series(rows, CLASSES[mod], args.target_per_class, args.seed)
        selected = assign_splits(selected, args.seed)
        plan_stats[mod] = stats
        all_selected.extend(selected)
        print(f"\n[{mod}] selected {len(selected)} series")
        for label, s in stats.items():
            print(f"  {label:8s} {s['selected_series']:3d} series / {s['selected_patients']:3d} patients / "
                  f"{s['available_series']} available")

    print("\nsplit totals:", Counter((r.get('Modality') or r.get('modality'), r['split']) for r in all_selected))
    print("label totals:", Counter((r.get('Modality') or r.get('modality'), r['label_coarse']) for r in all_selected))

    plan = []
    for r in all_selected:
        plan.append({k: r.get(k) for k in [
            "SeriesInstanceUID", "StudyInstanceUID", "PatientID", "Modality", "Collection",
            "BodyPartExamined", "SeriesDescription", "ImageCount", "FileSize", "label_coarse", "split",
        ]})
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("outputs").mkdir(parents=True, exist_ok=True)
    Path("data/processed/tcia_ctmr_plan.json").write_text(json.dumps({
        "stats": plan_stats, "plan": plan, "label_source": args.label_source,
        "target_per_class": args.target_per_class, "seed": args.seed,
    }, indent=2))

    if args.plan_only:
        print("\nplan written -> data/processed/tcia_ctmr_plan.json (no download)")
        return

    manifest_rows = []
    failures = []
    t0 = time.time()

    # Phase 1: fetch SOP Instance UID lists (needed to request individual slices).
    print(f"\nfetching SOP lists for {len(all_selected)} series...")
    uid_map = {}
    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        futs = {ex.submit(fetch_uid_list, r): r for r in all_selected}
        for fut in as_completed(futs):
            r = futs[fut]
            uid, uids, err = fut.result()
            if err or not uids:
                failures.append({"series_uid": uid, "error": err or "no sop uids"})
            else:
                uid_map[uid] = uids
    print(f"  {len(uid_map)} series have slice lists ({len(failures)} failed)")

    # Phase 2: download candidate slices for every series with one shared pool.
    tasks = []
    for r in all_selected:
        uid = r["SeriesInstanceUID"]
        uids = uid_map.get(uid)
        if not uids:
            continue
        sdir = out_root / r["Modality"] / r["label_coarse"] / uid
        cand_dir = sdir / ".candidates"
        cand_dir.mkdir(parents=True, exist_ok=True)
        for i in candidate_indices(len(uids), args.n_candidates):
            sop = uids[i]
            tasks.append((uid, sop, cand_dir / f"{sop}.dcm"))

    print(f"downloading {len(tasks)} candidate slices with {args.download_threads} threads...")
    finished = 0
    with ThreadPoolExecutor(max_workers=args.download_threads) as ex:
        futs = [ex.submit(download_one, *t) for t in tasks]
        for fut in as_completed(futs):
            fut.result()
            finished += 1
            if finished % 500 == 0:
                print(f"  downloaded {finished}/{len(tasks)} slices elapsed={time.time()-t0:.0f}s")

    # Phase 3: decode, pick central slices, write the manifest.
    print("selecting central slices...")
    done = 0
    candidates = [r for r in all_selected if r["SeriesInstanceUID"] in uid_map]
    with ThreadPoolExecutor(max_workers=args.process_threads) as ex:
        futs = {ex.submit(finalize_series, r, out_root, args.n_keep): r for r in candidates}
        for fut in as_completed(futs):
            r = futs[fut]
            done += 1
            try:
                res = fut.result()
            except Exception as e:  # noqa: BLE001
                failures.append({"series_uid": r["SeriesInstanceUID"], "error": str(e)})
                print(f"[{done}/{len(candidates)}] FAIL {r.get('PatientID')} {r['Collection']} {e}")
                continue
            if len(res) == 1 and res[0].get("ok") is False:
                failures.append(res[0])
                print(f"[{done}/{len(candidates)}] fail {r['label_coarse']:8s} "
                      f"{r['Collection'][:28]:28s} {res[0]['error']}")
            else:
                manifest_rows.extend(res)
                if done % 20 == 0 or done == len(candidates):
                    print(f"[{done}/{len(candidates)}] ok  {r['label_coarse']:8s} "
                          f"{r['Collection'][:28]:28s} slices={len(res)} "
                          f"elapsed={time.time()-t0:.0f}s")

    df = pd.DataFrame(manifest_rows)
    if len(df):
        df = df.sort_values(["modality", "split", "label_coarse", "series_uid", "slice_index"])
        df.to_csv(args.manifest, index=False)

    summary = {
        "modalities": modalities,
        "target_per_class": args.target_per_class,
        "series_requested": len(all_selected),
        "series_ok": int(df["series_uid"].nunique()) if len(df) else 0,
        "series_failed": len(failures),
        "slices": len(df),
        "by_modality_split": (
            {f"{m}/{s}": int(v) for (m, s), v in df.groupby(["modality", "split"]).size().items()}
            if len(df) else {}
        ),
        "by_modality_label_split": (
            {f"{m}/{l}": {str(s): int(v) for s, v in row.items()}
             for (m, l), row in df.groupby(["modality", "label_coarse", "split"])
             .size().unstack(fill_value=0).iterrows()}
            if len(df) else {}
        ),
        "by_source": df["source"].value_counts().to_dict() if len(df) else {},
        "failures": failures[:200],
        "manifest": args.manifest,
    }
    Path(args.manifest).with_suffix(".report.json").write_text(json.dumps(summary, indent=2))
    print("\n" + json.dumps({k: v for k, v in summary.items() if k != "failures"}, indent=2))
    print(f"\nmanifest -> {args.manifest}")
    if failures:
        print(f"{len(failures)} series failed; see report json")


if __name__ == "__main__":
    main()
