"""Interactive demo for X-ray / CT / MRI body-region recognition.

Run locally:   streamlit run scripts/demo.py
In Docker:     docker compose up   ->  http://localhost:8501
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shealth_bodypart.inference import (  # noqa: E402
    ModelNotFoundError,
    predict,
    model_status,
)
from shealth_bodypart.dicom_utils import load_image  # noqa: E402

st.set_page_config(
    page_title="Shealth Body Part Recognition",
    page_icon="🩻",
    layout="wide",
)

MODALITY_LABELS = {"Auto-detect": "auto", "X-ray": "xray", "CT": "CT", "MRI": "MR"}
REASON_LABELS = {
    "low_confidence": "Low confidence",
    "small_top2_margin": "Small top-2 margin",
    "metadata_conflict": "DICOM metadata disagrees with the image",
    "non_axial_reformat": "Non-axial (coronal/sagittal) reformat",
}


@st.cache_resource(show_spinner=False)
def get_model_status() -> dict:
    return model_status(load=True)


@st.cache_data(show_spinner=False)
def get_samples() -> pd.DataFrame:
    path = ROOT / "data" / "samples" / "labels.csv"
    if not path.exists():
        return pd.DataFrame(columns=["modality", "path", "label"])
    df = pd.read_csv(path)
    df["exists"] = [((ROOT / p).exists() or (path.parent / p).exists()) for p in df["path"]]
    return df


def render_preview(target: Path) -> None:
    try:
        if target.is_dir():
            dicoms = sorted(p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in {".dcm", ".dicom"})
            if not dicoms:
                st.info("No preview available for this series.")
                return
            st.image(load_image(dicoms[len(dicoms) // 2]), caption=f"Middle slice · {len(dicoms)} files", width="stretch")
        elif target.suffix.lower() in {".dcm", ".dicom"}:
            st.image(load_image(target), caption=target.name, width="stretch")
        else:
            st.image(str(target), caption=target.name, width="stretch")
    except Exception as exc:  # noqa: BLE001
        st.caption(f"Preview unavailable: {exc}")


def save_uploads(files) -> tuple[Path, bool]:
    """Save uploaded files to a temp dir. Returns (path, is_series_dir)."""
    tmp = Path(tempfile.mkdtemp(prefix="shealth_upload_"))
    dicoms: list[Path] = []
    images: list[Path] = []

    for uploaded in files:
        name = Path(uploaded.name).name
        suffix = Path(name).suffix.lower()
        if suffix == ".zip":
            archive = tmp / name
            archive.write_bytes(uploaded.getbuffer())
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(tmp / "unzipped")
            for p in (tmp / "unzipped").rglob("*"):
                if not p.is_file():
                    continue
                if p.suffix.lower() in {".dcm", ".dicom"}:
                    dicoms.append(p)
                elif p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
                    images.append(p)
        else:
            out = tmp / name
            out.write_bytes(uploaded.getbuffer())
            if suffix in {".dcm", ".dicom"}:
                dicoms.append(out)
            elif suffix in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
                images.append(out)

    valid_dicoms = []
    for p in dicoms:
        try:
            with open(p, "rb") as fh:
                fh.seek(128)
                if fh.read(4) == b"DICM":
                    valid_dicoms.append(p)
        except Exception:  # noqa: BLE001
            continue

    if valid_dicoms:
        series_dir = tmp / "series"
        series_dir.mkdir(exist_ok=True)
        for i, p in enumerate(valid_dicoms):
            shutil.copy2(p, series_dir / f"{i:04d}.dcm")
        return series_dir, True
    if images:
        return images[0], False
    shutil.rmtree(tmp, ignore_errors=True)
    raise ValueError("No DICOM or image files found in the upload.")


def run_prediction(target: Path, modality: str) -> None:
    try:
        with st.spinner("Running model..."):
            result = predict(target, modality, top_k=3)
    except ModelNotFoundError as exc:
        st.error(str(exc))
        return
    except Exception as exc:  # noqa: BLE001
        st.error(f"Prediction failed: {exc}")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Body region", result.label)
    c2.metric("Confidence", f"{result.confidence:.1%}")
    c3.metric("Needs review", "Yes" if result.needs_review else "No")

    if result.needs_review:
        reasons = ", ".join(REASON_LABELS.get(r, r) for r in result.review_reasons)
        st.warning(f"Manual review recommended — {reasons}.")
    else:
        st.success("Confident prediction (still not a clinical diagnosis).")

    chart = pd.DataFrame(result.top_k).set_index("label")
    st.bar_chart(chart, horizontal=True, height=220)

    if result.metadata and any(v not in (None, "", []) for v in result.metadata.values()):
        with st.expander("DICOM metadata (used only as a sanity signal)"):
            st.json(result.metadata)

    with st.expander("Full output"):
        st.json(result.to_dict())


def main() -> None:
    st.title("🩻 Body Part Recognition from Medical Images")
    st.caption(
        "Identify the body region directly from image content across **X-ray, CT and MRI**. "
        "Metadata is used only to raise review flags, never as a model input."
    )

    status = get_model_status()
    with st.sidebar:
        st.header("Models")
        for kind, info in status.items():
            name = {"xray": "X-ray", "CT": "CT", "MR": "MRI"}[kind]
            if info.get("available") and info.get("loaded", True):
                st.success(f"{name}: ready")
            else:
                st.error(f"{name}: missing")
                if info.get("error"):
                    st.caption(info["error"])
        device = status.get("xray", {}).get("device")
        if device:
            st.caption(f"Device: `{device}`")
        st.divider()
        st.header("How it works")
        st.markdown(
            "1. Pick or upload an image/series.\n"
            "2. ResNet18 predicts the region.\n"
            "3. CT/MRI average 7 central slices + flip TTA.\n"
            "4. Low confidence, small margin, metadata conflicts and "
            "non-axial reformats are flagged for review."
        )
        st.divider()
        st.caption("Research baseline only — not a medical device.")

    left, right = st.columns([1.05, 1], gap="large")

    with left:
        st.subheader("1. Choose your input")
        mode = st.radio("Input source", ["Sample from the dataset", "Upload a file"], horizontal=True)

        target: Path | None = None
        modality = "auto"

        if mode == "Sample from the dataset":
            samples = get_samples()
            if samples.empty:
                st.info("No sample pack found under `data/samples`.")
            else:
                options = [
                    f"{row.modality:5s} · {row.label:10s} · {Path(row.path).name}"
                    for row in samples.itertuples()
                ]
                idx = st.selectbox("Sample", range(len(options)), format_func=lambda i: options[i])
                row = samples.iloc[idx]
                target = ROOT / row["path"]
                if not target.exists():
                    target = ROOT / "data" / "samples" / row["path"]
                modality = "xray" if row["modality"] == "xray" else row["modality"]
                st.caption(f"Ground truth: **{row['label']}** · {row['path']}")
        else:
            uploaded = st.file_uploader(
                "DICOM series, ZIP of DICOMs, or a PNG/JPG",
                type=["dcm", "dicom", "zip", "png", "jpg", "jpeg", "bmp", "tif", "tiff"],
                accept_multiple_files=True,
                help="For a CT/MRI series, upload all slices or a ZIP; for X-ray, upload a single image.",
            )
            if uploaded:
                try:
                    target, is_series = save_uploads(uploaded)
                    st.caption(f"Loaded {'a series of ' + str(len(list(target.glob('*.dcm')))) + ' slices' if is_series else target.name}")
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))

        choice = st.selectbox("Modality", list(MODALITY_LABELS), index=0)
        if choice != "Auto-detect":
            modality = MODALITY_LABELS[choice]

        if target is not None:
            render_preview(target)
            if st.button("Predict body region", type="primary", width="stretch"):
                st.session_state["prediction_target"] = str(target)
                st.session_state["prediction_modality"] = modality

    with right:
        st.subheader("2. Prediction")
        target_str = st.session_state.get("prediction_target")
        if target_str:
            run_prediction(Path(target_str), st.session_state.get("prediction_modality", "auto"))
        else:
            st.info("Choose a sample or upload a file, then press **Predict body region**.")
            st.markdown(
                "**What you get**\n\n"
                "- Region + confidence\n"
                "- Top-3 probabilities\n"
                "- Review flag with reasons\n"
                "- DICOM metadata sanity check\n\n"
                "**Batch evaluation**\n\n"
                "```bash\ndocker compose --profile pipeline run --rm pipeline\n```"
            )

    st.divider()
    st.caption(
        "Known limitations: small held-out test sets (29 CT / 34 MRI series), curated labels, "
        "and lower accuracy on non-axial reformats and out-of-domain web JPEGs. "
        "CT/MRI are series-level predictions from representative 2D slices, not full 3D volumes."
    )


if __name__ == "__main__":
    main()
