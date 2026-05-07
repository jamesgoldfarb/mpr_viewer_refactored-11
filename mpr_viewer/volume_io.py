"""
Volume loading utilities.

The DICOM loader intentionally keeps the prototype simple by reading the largest
series found in the selected folder/subfolders. For clinical production use, this
should become a series picker with series description, modality, spacing, etc.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import SimpleITK as sitk


@dataclass
class Volume:
    """Loaded 3D volume and its physical-coordinate metadata."""

    array_zyx: np.ndarray
    spacing_xyz: np.ndarray
    origin_xyz: np.ndarray
    direction: np.ndarray
    name: str


def read_image_file(path: str) -> Volume:
    """Read a NIfTI/NRRD/MHA/MHD-style image file with SimpleITK."""
    img = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img).astype(np.float32)

    return Volume(
        array_zyx=arr,
        spacing_xyz=np.array(img.GetSpacing(), dtype=float),
        origin_xyz=np.array(img.GetOrigin(), dtype=float),
        direction=np.array(img.GetDirection(), dtype=float).reshape(3, 3),
        name=Path(path).name,
    )


def read_dicom_folder(folder: str) -> Volume:
    """Read the largest DICOM series found in folder or any subfolder."""
    best_files: list[str] = []
    best_series = ""

    folders = [folder]
    for root, dirs, _files in os.walk(folder):
        for d in dirs:
            folders.append(os.path.join(root, d))

    for f in folders:
        try:
            series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(f)
        except Exception:
            continue

        if not series_ids:
            continue

        for sid in series_ids:
            files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(f, sid)
            if len(files) > len(best_files):
                best_files = list(files)
                best_series = sid

    if not best_files:
        raise RuntimeError("No readable DICOM series was found in this folder.")

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(best_files)
    img = reader.Execute()
    arr = sitk.GetArrayFromImage(img).astype(np.float32)

    return Volume(
        array_zyx=arr,
        spacing_xyz=np.array(img.GetSpacing(), dtype=float),
        origin_xyz=np.array(img.GetOrigin(), dtype=float),
        direction=np.array(img.GetDirection(), dtype=float).reshape(3, 3),
        name=f"{Path(folder).name} / DICOM series {best_series[:12]}...",
    )
