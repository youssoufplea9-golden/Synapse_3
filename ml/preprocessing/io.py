"""Format-agnostic MRI loading: JPG, PNG, DICOM and NIfTI -> axial volume (H, W, D)."""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


class MRIValidationError(ValueError):
    """Raised when a file is not a usable MRI image."""


MIN_SIDE = 32
MAX_SIDE = 4096
MAX_SLICES = 1024
_IMAGE_EXT = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png"}
_DICOM_EXT = {".dcm", ".dicom"}
ACCEPTED = "JPG, PNG, DICOM (.dcm) or NIfTI (.nii, .nii.gz)"


@dataclass
class MRIData:
    volume: np.ndarray  # float32, (H, W, D); anterior up, neurological convention
    fmt: str
    meta: dict = field(default_factory=dict)
    multimodal: np.ndarray | None = field(default=None, repr=False, compare=False)

    @property
    def depth(self) -> int:
        return int(self.volume.shape[2])

    @property
    def is_volume(self) -> bool:
        return self.depth > 1


def detect_format(filename: str) -> str:
    name = filename.lower()
    if name.endswith((".nii.gz", ".nii")):
        return "nifti"
    ext = Path(name).suffix
    if ext in _IMAGE_EXT:
        return _IMAGE_EXT[ext]
    if ext in _DICOM_EXT:
        return "dicom"
    raise MRIValidationError(f"Unsupported file type '{ext or name}'. Accepted: {ACCEPTED}.")


def validate_header(filename: str, head: bytes) -> str:
    """Check magic bytes against the extension. Returns the format name."""
    fmt = detect_format(filename)
    if fmt == "jpeg":
        ok = head[:3] == b"\xff\xd8\xff"
    elif fmt == "png":
        ok = head[:8] == b"\x89PNG\r\n\x1a\n"
    elif fmt == "dicom":
        ok = head[128:132] == b"DICM"
    elif filename.lower().endswith(".gz"):
        ok = head[:2] == b"\x1f\x8b"
    else:
        ok = len(head) >= 4 and (
            struct.unpack("<i", head[:4])[0] in (348, 540) or struct.unpack(">i", head[:4])[0] in (348, 540)
        )
    if not ok:
        raise MRIValidationError(f"File content does not match its {fmt.upper()} extension.")
    return fmt


def to_axial(data3d: np.ndarray) -> np.ndarray:
    """RAS-canonical (X, Y, Z) -> (Y, X, Z) so each slice has anterior at the top."""
    return np.rot90(data3d, k=1, axes=(0, 1))


def _load_image(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise MRIValidationError("The image could not be decoded.")
    return img[..., None].astype(np.float32), {}, None


def _load_dicom(path: Path):
    try:
        import pydicom
    except ImportError as exc:  # pragma: no cover
        raise MRIValidationError("DICOM support requires pydicom.") from exc
    try:
        ds = pydicom.dcmread(str(path))
        modality = str(getattr(ds, "Modality", "") or "")
        if modality and modality.upper() != "MR":
            raise MRIValidationError(f"DICOM modality is '{modality}', expected 'MR'.")
        arr = ds.pixel_array.astype(np.float32)
    except MRIValidationError:
        raise
    except Exception as exc:
        raise MRIValidationError(f"DICOM pixel data could not be read: {exc}") from exc
    slope = float(getattr(ds, "RescaleSlope", 1) or 1)
    intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
    arr = arr * slope + intercept
    spp = int(getattr(ds, "SamplesPerPixel", 1) or 1)
    if spp == 3:
        arr = arr.mean(axis=-1)
    if arr.ndim == 2:
        arr = arr[..., None]
    elif arr.ndim == 3:
        arr = np.transpose(arr, (1, 2, 0))
    else:
        raise MRIValidationError("Unsupported DICOM pixel layout.")
    if str(getattr(ds, "PhotometricInterpretation", "")) == "MONOCHROME1":
        arr = arr.max() - arr
    return arr, {"modality": modality or None}, None


def _load_nifti(path: Path):
    try:
        import nibabel as nib
    except ImportError as exc:  # pragma: no cover
        raise MRIValidationError("NIfTI support requires nibabel.") from exc
    try:
        img = nib.as_closest_canonical(nib.load(str(path)))
        data = np.asarray(img.dataobj)
    except Exception as exc:
        raise MRIValidationError(f"NIfTI file could not be read: {exc}") from exc
    meta = {}
    multimodal = None
    if data.ndim == 4:
        meta["channels_in_file"] = int(data.shape[3])
        meta["channel_used"] = 0
        mm = np.nan_to_num(data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        multimodal = np.stack([to_axial(mm[..., c]) for c in range(mm.shape[3])], axis=-1)
        data = data[..., 0]
    if data.ndim == 2:
        data = data[..., None]
    if data.ndim != 3:
        raise MRIValidationError(f"Expected a 3D NIfTI volume, got {data.ndim} dimensions.")
    data = np.nan_to_num(data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return to_axial(data), meta, multimodal


def _validate(vol: np.ndarray) -> None:
    h, w, d = vol.shape
    if min(h, w) < MIN_SIDE or max(h, w) > MAX_SIDE:
        raise MRIValidationError(f"Image size {w}x{h} is outside the accepted range ({MIN_SIDE}-{MAX_SIDE}px).")
    if d > MAX_SLICES:
        raise MRIValidationError(f"Volume has {d} slices; the maximum is {MAX_SLICES}.")
    if not np.isfinite(vol).all():
        raise MRIValidationError("Image contains non-finite values.")
    if float(vol.max() - vol.min()) <= 0:
        raise MRIValidationError("Image is empty (constant intensity).")


def load_mri(path, fmt: str | None = None) -> MRIData:
    path = Path(path)
    fmt = fmt or detect_format(path.name)
    loader = {"jpeg": _load_image, "png": _load_image, "dicom": _load_dicom, "nifti": _load_nifti}[fmt]
    vol, meta, multimodal = loader(path)
    vol = np.ascontiguousarray(vol, dtype=np.float32)
    _validate(vol)
    if multimodal is not None:
        multimodal = np.ascontiguousarray(multimodal, dtype=np.float32)
    return MRIData(vol, fmt, meta, multimodal=multimodal)
