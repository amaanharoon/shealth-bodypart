#!/usr/bin/env python3
"""Wrap a PNG/JPG image as a synthetic single-slice CT or MR DICOM file.

This is only for demo/testing the CT/MR region predictor on generated images.
The output has no patient data.

CT: pixels are stored as real Hounsfield units by linearly mapping the 8-bit
grayscale image onto a wide [-300, 300] HU window (air -> -300, dense -> +300),
so the predictor's modality LUT/window behaves like a real CT.
MR: 8-bit intensities are stored directly; the predictor applies percentile
normalization for MR.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
from PIL import Image


def make_dicom(image_path: Path, modality: str, out_path: Path, region_hint: str | None):
    img = Image.open(image_path).convert("L")
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim != 2:
        raise SystemExit(f"expected 2D grayscale image, got {arr.shape}")

    sop_uid = generate_uid()
    series_uid = generate_uid()
    study_uid = generate_uid()

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2" if modality == "CT" else "1.2.840.10008.5.1.4.1.1.4"
    file_meta.MediaStorageSOPInstanceUID = sop_uid
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    ds = FileDataset(str(out_path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.PatientName = "SYNTHETIC^SAMPLE"
    ds.PatientID = "SYNTHETIC-CTMR"
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.SOPInstanceUID = sop_uid
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.Modality = modality
    ds.StudyDescription = "Synthetic generated sample"
    ds.SeriesDescription = f"Synthetic generated {region_hint or ''} {modality}".strip()
    ds.BodyPartExamined = (region_hint or "").upper()
    ds.InstanceNumber = 1
    ds.ImagePositionPatient = [0.0, 0.0, 0.0]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.PixelSpacing = [1.0, 1.0]
    ds.SliceThickness = 1.0
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.Rows, ds.Columns = arr.shape

    if modality == "CT":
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

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(out_path), write_like_original=False)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--modality", required=True, choices=["CT", "MR"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--region-hint", default=None)
    args = ap.parse_args()
    p = make_dicom(Path(args.image), args.modality, Path(args.out), args.region_hint)
    print(p)


if __name__ == "__main__":
    main()
