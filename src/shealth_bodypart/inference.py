"""Reusable inference for the X-ray / CT / MRI body-region models.

Designed for both the Docker smoke pipeline and the Streamlit demo:

    from shealth_bodypart.inference import predict, model_status
    result = predict("path/to/series_or_image", modality="auto")
    result.label, result.confidence, result.to_dict()

Models are looked up in ``models/`` first and then in ``outputs/`` so the app
works both from a packaged image (``models/`` baked in) and from a dev checkout.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

try:
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
except Exception:  # pragma: no cover - optional at import time
    pydicom = None

try:  # pydicom >= 3
    from pydicom.pixels import apply_modality_lut
except Exception:  # pragma: no cover - pydicom 2.x
    try:
        from pydicom.pixel_data_handlers.util import apply_modality_lut
    except Exception:
        apply_modality_lut = None

try:
    from .dicom_utils import load_image
except ImportError:  # when imported as ``shealth_bodypart.inference``
    from dicom_utils import load_image  # type: ignore


ROOT = Path(os.environ.get("SHEALTH_ROOT", Path(__file__).resolve().parents[2]))
MODEL_DIR = Path(os.environ.get("SHEALTH_MODEL_DIR", ROOT / "models"))

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
_EVAL_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# Tried in order. First match wins.
# Priority: combined (all4) > dicom-native > baseline (single-dataset) models.
_MODEL_CANDIDATES: dict[str, list[str]] = {
    "xray": [
        "xray_coarse_all4/model_best.pt",    # best combined (UNIFESP+GRAZ+heel+knee)
        "xray_coarse.pt",                     # baseline (UNIFESP only)
        "xray_coarse_dicom/model_best.pt",    # DICOM-native version
    ],
    "CT": ["ct_region.pt", "ct_region_baseline/model_best.pt"],
    "MR": ["mr_region.pt", "mr_region_baseline/model_best.pt"],
}
_OUTPUTS_DIR = ROOT / "outputs"

# Metadata is only a sanity signal; it is never fed to the model.
XRAY_META_TO_COARSE = {
    "CHEST": "Chest", "THORAX": "Chest", "LUNG": "Chest", "RIB": "Chest",
    "SPINE": "Spine", "CSPINE": "Spine", "TSPINE": "Spine", "LSPINE": "Spine",
    "CERVICAL": "Spine", "THORACIC": "Spine", "LUMBAR": "Spine",
    "SKULL": "Skull", "HEAD": "Skull", "SINUS": "Skull", "CRANIUM": "Skull",
    "PELVIS": "Pelvis", "HIP": "Pelvis",
    "SHOULDER": "Shoulder", "CLAVICLE": "Shoulder", "SCAPULA": "Shoulder",
    "HAND": "Hand", "FINGER": "Hand", "WRIST": "Hand", "FOREARM": "Hand",
    "ELBOW": "Hand", "ARM": "Hand", "KNEE": "Knee",
    "FOOT": "Foot", "FEET": "Foot", "ANKLE": "Foot", "LOWERLEG": "Foot",
    "LEG": "Foot", "TIBIA": "Foot", "FIBULA": "Foot", "TOE": "Foot",
    "ABDOMEN": "Other",
}

CTMR_BPE_TO_REGION = {
    "CT": {
        "HEAD": "Head", "SKULL": "Head", "BRAIN": "Head", "HEADNECK": "Head", "NECK": "Head",
        "CHEST": "Thorax", "LUNG": "Thorax", "MEDIASTINUM": "Thorax", "ESOPHAGUS": "Thorax",
        "ABDOMEN": "Abdomen", "LIVER": "Abdomen", "KIDNEY": "Abdomen", "PANCREAS": "Abdomen",
        "STOMACH": "Abdomen", "ADRENAL": "Abdomen", "SPLEEN": "Abdomen",
        "PELVIS": "Pelvis", "PROSTATE": "Pelvis", "BLADDER": "Pelvis", "OVARY": "Pelvis",
        "UTERUS": "Pelvis", "CERVIX": "Pelvis", "ANUS": "Pelvis", "COLON": "Pelvis",
        "LSPINE": "Spine", "TSPINE": "Spine", "CSPINE": "Spine", "SPINE": "Spine",
    },
    "MR": {
        "BRAIN": "Head", "HEAD": "Head", "HEADNECK": "Head", "NECK": "Head", "SKULL": "Head",
        "BREAST": "Breast",
        "PROSTATE": "Pelvis", "PELVIS": "Pelvis", "BLADDER": "Pelvis", "CERVIX": "Pelvis",
        "ANUS": "Pelvis", "UTERUS": "Pelvis", "OVARY": "Pelvis",
        "ABDOMEN": "Abdomen", "LIVER": "Abdomen", "KIDNEY": "Abdomen", "PANCREAS": "Abdomen",
        "STOMACH": "Abdomen", "ADRENAL": "Abdomen", "SPLEEN": "Abdomen",
        "LSPINE": "Spine", "TSPINE": "Spine", "CSPINE": "Spine", "SPINE": "Spine",
        "KNEE": "Limb", "EXTREMITY": "Limb", "LOWERLIMB": "Limb", "THIGH": "Limb",
        "CALF": "Limb", "SHOULDER": "Limb", "FOOT": "Limb", "LEG": "Limb", "ARM": "Limb",
        "HAND": "Limb", "ANKLE": "Limb", "ELBOW": "Limb", "WRIST": "Limb", "HIP": "Limb",
    },
}

_MODEL_CACHE: dict[str, tuple[Any, list[str], torch.device, Path]] = {}


class ModelNotFoundError(RuntimeError):
    """Raised when a trained checkpoint cannot be found."""


@dataclass
class Prediction:
    modality: str
    label: str
    confidence: float
    top_k: list[dict] = field(default_factory=list)
    needs_review: bool = False
    review_reasons: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _device() -> torch.device:
    choice = os.environ.get("SHEALTH_DEVICE", "auto").lower()
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if choice == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_model_path(kind: str) -> Path | None:
    """Find a checkpoint for ``kind`` (``xray``, ``CT`` or ``MR``)."""
    names = _MODEL_CANDIDATES.get(kind, [])
    bases = [MODEL_DIR]
    if MODEL_DIR != ROOT / "models":
        bases.append(ROOT / "models")
    for name in names:
        for base in bases:
            candidate = base / name
            if candidate.exists():
                return candidate
    # Fall back to the training output directories.
    for name in names:
        candidate = _OUTPUTS_DIR / name
        if candidate.exists():
            return candidate
    return None


def _load_model(kind: str):
    if kind in _MODEL_CACHE:
        return _MODEL_CACHE[kind]
    path = resolve_model_path(kind)
    if path is None:
        raise ModelNotFoundError(
            f"No checkpoint found for {kind!r}. Looked in {MODEL_DIR} and {_OUTPUTS_DIR}. "
            "Run `python scripts/export_models.py` or pass SHEALTH_MODEL_DIR."
        )
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    labels = list(ckpt["labels"])
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(labels))
    model.load_state_dict(ckpt["model_state"])
    device = _device()
    model = model.to(device).eval()
    _MODEL_CACHE[kind] = (model, labels, device, path)
    return _MODEL_CACHE[kind]


def model_status(load: bool = True) -> dict:
    """Report which models are available (and optionally validate weights)."""
    status: dict[str, dict] = {}
    for kind in ("xray", "CT", "MR"):
        path = resolve_model_path(kind)
        entry: dict[str, Any] = {"kind": kind, "available": path is not None, "path": str(path) if path else None}
        if path is not None and load:
            try:
                _, labels, device, resolved = _load_model(kind)
                entry.update({"labels": labels, "device": str(device), "path": str(resolved), "loaded": True})
            except Exception as exc:  # noqa: BLE001
                entry.update({"loaded": False, "error": str(exc)})
        status[kind] = entry
    return status


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _softmax_topk(logits: torch.Tensor, labels: list[str], k: int = 3) -> tuple[list[dict], np.ndarray]:
    probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
    order = np.argsort(-probs)
    k = min(k, len(labels))
    top = [{"label": labels[int(i)], "confidence": float(probs[int(i)])} for i in order[:k]]
    return top, probs


def _dicom_header(path: str | Path):
    if pydicom is None:
        return None
    try:
        return pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
    except Exception:  # noqa: BLE001
        return None


def _is_dicom(path: Path) -> bool:
    if path.suffix.lower() in {".dcm", ".dicom"}:
        return True
    # Extensionless DICOM files (common in TCIA exports).
    if path.suffix:
        return False
    try:
        with open(path, "rb") as fh:
            fh.seek(128)
            return fh.read(4) == b"DICM"
    except Exception:  # noqa: BLE001
        return False


def _plane(iop) -> str:
    """Return Axial/Coronal/Sagittal from ImageOrientationPatient."""
    try:
        r = np.asarray(iop[:3], dtype=float)
        c = np.asarray(iop[3:], dtype=float)
        normal = np.abs(np.cross(r, c))
        axis = int(np.argmax(normal))
        return {0: "Sagittal", 1: "Coronal", 2: "Axial"}.get(axis, "unknown")
    except Exception:  # noqa: BLE001
        return "unknown"


def _meta_text(hints: dict | None) -> str:
    if not hints:
        return ""
    return " ".join(str(hints.get(k, "")) for k in ("BodyPartExamined", "StudyDescription", "SeriesDescription")).upper()


def _xray_meta_guess(hints: dict | None) -> str | None:
    text = _meta_text(hints)
    if not text:
        return None
    norm = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text)
    tokens = set(norm.split())
    for token in tokens:
        if token in XRAY_META_TO_COARSE:
            return XRAY_META_TO_COARSE[token]
    compact = "".join(norm.split())
    for key, value in XRAY_META_TO_COARSE.items():
        if key in compact:
            return value
    return None


def _ctmr_meta_guess(hints: dict | None, modality: str) -> str | None:
    if not hints:
        return None
    bpe = str(hints.get("BodyPartExamined", "") or "").upper().strip()
    table = CTMR_BPE_TO_REGION.get(modality.upper(), {})
    return table.get(bpe)


def _read_hints(path: str | Path) -> dict | None:
    ds = _dicom_header(path)
    if ds is None:
        return None
    hints = {}
    for key in ("BodyPartExamined", "StudyDescription", "SeriesDescription", "Modality", "ImageOrientationPatient"):
        value = getattr(ds, key, None)
        if value is not None:
            hints[key] = str(value) if key != "ImageOrientationPatient" else list(value)
    return hints or None


def _collect_series(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    files = [
        p for p in sorted(path.rglob("*"))
        if p.is_file() and not p.name.startswith(".") and _is_dicom(p)
    ]
    if not files:
        raise ValueError(f"No DICOM files found under {path}")
    return files


def _series_sort_key(path: Path):
    ds = _dicom_header(path)
    if ds is not None:
        instance = ds.get("InstanceNumber", None)
        try:
            return (0, int(instance))
        except (TypeError, ValueError):
            pass
        ipp = ds.get("ImagePositionPatient", None)
        if ipp is not None and len(ipp) == 3:
            try:
                return (1, float(ipp[2]))
            except (TypeError, ValueError):
                pass
    return (2, 0.0)


def _pick_central(paths: list[Path], n: int) -> list[Path]:
    if len(paths) <= n:
        return paths
    lo = int(round(len(paths) * 0.15))
    hi = int(round(len(paths) * 0.85))
    hi = max(hi, lo + n)
    idxs = sorted({int(round(x)) for x in np.linspace(lo, min(hi, len(paths) - 1), n)})
    return [paths[i] for i in idxs]


def _load_slice_rgb(path: str | Path, modality: str) -> Image.Image:
    """Modality-aware DICOM -> RGB. Mirrors the training preprocessing."""
    ds = pydicom.dcmread(str(path))
    arr = ds.pixel_array.astype(np.float32)
    if arr.ndim == 3:
        arr = arr[arr.shape[0] // 2]
    if arr.ndim != 2:
        raise ValueError(f"unexpected pixel array shape {arr.shape} for {path}")

    if modality.upper() == "CT":
        if apply_modality_lut is not None:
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


def _wrap_image_as_dicom(image_path: Path, modality: str) -> Path:
    """Wrap a PNG/JPG as a synthetic single-slice CT/MR DICOM for demo uploads."""
    if pydicom is None:
        raise RuntimeError("pydicom is required to run CT/MRI inference on PNG/JPG images")

    tmp = Path(tempfile.mkdtemp(prefix="shealth_wrap_"))
    out = tmp / "slice_00.dcm"

    img = Image.open(image_path).convert("L")
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2D grayscale image, got {arr.shape}")

    sop_uid = generate_uid()
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = (
        "1.2.840.10008.5.1.4.1.1.2" if modality.upper() == "CT" else "1.2.840.10008.5.1.4.1.1.4"
    )
    file_meta.MediaStorageSOPInstanceUID = sop_uid
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    ds = FileDataset(str(out), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.PatientName = "UPLOAD^ANONYMOUS"
    ds.PatientID = "UPLOAD"
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.SOPInstanceUID = sop_uid
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.Modality = modality.upper()
    ds.StudyDescription = "Uploaded image (synthetic wrapper)"
    ds.SeriesDescription = f"Uploaded {modality.upper()} image"
    ds.InstanceNumber = 1
    ds.ImagePositionPatient = [0.0, 0.0, 0.0]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.PixelSpacing = [1.0, 1.0]
    ds.SliceThickness = 1.0
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.Rows, ds.Columns = arr.shape

    if modality.upper() == "CT":
        hu = np.clip(arr / 255.0 * 600.0 - 300.0, -1024, 3071)
        ds.PixelRepresentation = 1
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.RescaleIntercept = 0.0
        ds.RescaleSlope = 1.0
        ds.RescaleType = "HU"
        ds.PixelData = hu.astype(np.int16).tobytes()
    else:
        ds.PixelRepresentation = 0
        ds.BitsAllocated = 8
        ds.BitsStored = 8
        ds.HighBit = 7
        ds.RescaleIntercept = 0.0
        ds.RescaleSlope = 1.0
        ds.PixelData = arr.astype(np.uint8).tobytes()

    ds.save_as(str(out), write_like_original=False)
    return out


def _detect_modality(path: Path) -> str | None:
    if path.is_dir():
        try:
            first = _collect_series(path)[0]
        except ValueError:
            return None
        ds = _dicom_header(first)
        mod = str(getattr(ds, "Modality", "") or "").upper() if ds is not None else ""
        return mod if mod in {"CT", "MR"} else None
    if path.suffix.lower() in {".dcm", ".dicom"} or _is_dicom(path):
        ds = _dicom_header(path)
        mod = str(getattr(ds, "Modality", "") or "").upper() if ds is not None else ""
        return mod if mod in {"CT", "MR"} else None
    return None


# ---------------------------------------------------------------------------
# Public predictors
# ---------------------------------------------------------------------------

def predict_xray(image_path: str | Path, top_k: int = 3, review_threshold: float = 0.85) -> Prediction:
    model, labels, device, ckpt_path = _load_model("xray")
    img = load_image(image_path, use_voi_lut=True, window=None)
    x = _EVAL_TF(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
    top, probs = _softmax_topk(logits, labels, top_k)
    best = top[0]
    conf = best["confidence"]

    hints = _read_hints(image_path)
    meta_guess = _xray_meta_guess(hints)
    reasons: list[str] = []
    if conf < review_threshold:
        reasons.append("low_confidence")
    if meta_guess and meta_guess != best["label"]:
        reasons.append("metadata_conflict")

    return Prediction(
        modality="X-ray",
        label=best["label"],
        confidence=conf,
        top_k=top,
        needs_review=bool(reasons),
        review_reasons=reasons,
        metadata={
            "BodyPartExamined": (hints or {}).get("BodyPartExamined"),
            "SeriesDescription": (hints or {}).get("SeriesDescription"),
            "StudyDescription": (hints or {}).get("StudyDescription"),
            "mapped_region_hint": meta_guess,
        },
        details={
            "checkpoint": str(ckpt_path),
            "probabilities": {label: float(p) for label, p in zip(labels, probs)},
            "review_threshold": review_threshold,
        },
    )


def predict_ctmr(
    series_path: str | Path,
    modality: str,
    top_k: int = 3,
    n_slices: int = 7,
    tta: bool = True,
    review_threshold: float = 0.60,
    margin_threshold: float = 0.15,
) -> Prediction:
    modality = modality.upper()
    if modality not in {"CT", "MR"}:
        raise ValueError(f"modality must be CT or MR, got {modality!r}")
    model, labels, device, ckpt_path = _load_model(modality)

    source = Path(series_path)
    tmp_dir: Path | None = None
    try:
        if source.is_file() and not _is_dicom(source):
            source = _wrap_image_as_dicom(source, modality)
            tmp_dir = source.parent
        files = _collect_series(source)
        files = sorted(files, key=_series_sort_key)
        chosen = _pick_central(files, n_slices)
        first = _dicom_header(files[0])

        probs: list[np.ndarray] = []
        with torch.no_grad():
            for path in chosen:
                img = _load_slice_rgb(path, modality)
                x = _EVAL_TF(img).unsqueeze(0).to(device)
                p = torch.softmax(model(x), dim=1)
                if tta:
                    p = (p + torch.softmax(model(torch.flip(x, dims=[3])), dim=1)) / 2.0
                probs.append(p[0].detach().cpu().numpy())
        prob = np.mean(probs, axis=0)
        order = np.argsort(-prob)
        k = min(top_k, len(labels))
        top = [{"label": labels[int(i)], "confidence": float(prob[int(i)])} for i in order[:k]]
        conf = float(prob[int(order[0])])
        margin = float(prob[int(order[0])] - prob[int(order[1])]) if len(labels) > 1 else 1.0

        hints = None
        if first is not None:
            hints = {
                "BodyPartExamined": str(first.get("BodyPartExamined", "") or ""),
                "StudyDescription": str(first.get("StudyDescription", "") or ""),
                "SeriesDescription": str(first.get("SeriesDescription", "") or ""),
                "Modality": str(first.get("Modality", "") or ""),
                "ImageOrientationPatient": list(first.get("ImageOrientationPatient", []) or []),
            }
        meta_region = _ctmr_meta_guess(hints, modality)
        plane = _plane((hints or {}).get("ImageOrientationPatient")) if hints else "unknown"

        reasons: list[str] = []
        if conf < review_threshold:
            reasons.append("low_confidence")
        if margin < margin_threshold:
            reasons.append("small_top2_margin")
        if meta_region and meta_region != top[0]["label"]:
            reasons.append("metadata_conflict")
        if plane in {"Coronal", "Sagittal"}:
            reasons.append("non_axial_reformat")

        return Prediction(
            modality=modality,
            label=top[0]["label"],
            confidence=conf,
            top_k=top,
            needs_review=bool(reasons),
            review_reasons=reasons,
            metadata={
                "BodyPartExamined": (hints or {}).get("BodyPartExamined") or None,
                "SeriesDescription": (hints or {}).get("SeriesDescription") or None,
                "StudyDescription": (hints or {}).get("StudyDescription") or None,
                "mapped_region_hint": meta_region,
                "plane": plane,
            },
            details={
                "checkpoint": str(ckpt_path),
                "n_slices_used": len(chosen),
                "tta": tta,
                "top2_margin": margin,
                "probabilities": {label: float(p) for label, p in zip(labels, prob)},
                "review_threshold": review_threshold,
                "margin_threshold": margin_threshold,
            },
        )
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def predict(
    path: str | Path,
    modality: str = "auto",
    top_k: int = 3,
    **kwargs,
) -> Prediction:
    """Predict for an image, a DICOM file, or a DICOM series directory.

    ``modality`` is ``auto``, ``xray``, ``CT`` or ``MR``. Auto uses the DICOM
    ``Modality`` tag when available and otherwise treats the input as X-ray.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)

    requested = modality.upper() if modality else "AUTO"
    if requested in {"XRAY", "X-RAY", "XR"}:
        requested = "XRAY"
    requested = {"X-RAY": "XRAY", "MRI": "MR"}.get(requested, requested)

    detected = _detect_modality(p)
    if requested == "AUTO":
        requested = detected or "XRAY"

    if requested in {"CT", "MR"}:
        return predict_ctmr(p, requested, top_k=top_k, **kwargs)
    return predict_xray(p, top_k=top_k, **kwargs)


def describe_models() -> str:
    """One-line model availability summary (for logs)."""
    parts = []
    for kind, info in model_status(load=False).items():
        parts.append(f"{kind}={'ok' if info['available'] else 'missing'}")
    return " | ".join(parts)
