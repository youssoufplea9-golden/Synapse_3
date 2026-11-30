"""Synthetic fixtures. These are test inputs only - they are never used as model data or reported as results."""
import io

import cv2
import numpy as np


def phantom(size=96, tumor=True, seed=0):
    """Brain-like ellipse with an optional bright blob. Returns float image in [0, 255]."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), np.float32)
    cv2.ellipse(img, (size // 2, size // 2), (size // 2 - 8, size // 2 - 4), 0, 0, 360, 120, -1)
    img += rng.normal(0, 4, img.shape).astype(np.float32) * (img > 0)
    if tumor:
        cv2.circle(img, (size // 2 + 12, size // 2 - 8), size // 9, 230, -1)
    return np.clip(img, 0, 255)


def png_bytes(size=96, tumor=True, ext=".png"):
    ok, buf = cv2.imencode(ext, phantom(size, tumor).astype(np.uint8))
    assert ok
    return buf.tobytes()


def nifti_bytes(tmp_path, depth=12, size=64, gz=True, channels=None):
    import nibabel as nib

    vol = np.stack([phantom(size, tumor=(2 < z < depth - 3), seed=z) * (0.5 + z / depth) for z in range(depth)], axis=-1)
    if channels:
        vol = np.stack([vol] * channels, axis=-1)
    p = tmp_path / ("vol.nii.gz" if gz else "vol.nii")
    nib.save(nib.Nifti1Image(vol.astype(np.float32), np.eye(4)), str(p))
    return p.read_bytes()


def dicom_bytes(tmp_path, size=64, modality="MR"):
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    p = tmp_path / "slice.dcm"
    ds = FileDataset(str(p), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Modality = modality
    ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
    ds.Rows = ds.Columns = size
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.PixelData = (phantom(size) * 10).astype(np.uint16).tobytes()
    ds.save_as(str(p), enforce_file_format=True)
    return p.read_bytes()


def make_tiny_models(root):
    """Randomly initialised, tiny checkpoints so the loading and serving code paths can be exercised."""
    import torch

    from ml.classification.model import build_classifier
    from ml.segmentation.model import DEFAULT_CONFIG, build_unet

    (root / "classification").mkdir(parents=True, exist_ok=True)
    (root / "segmentation").mkdir(parents=True, exist_ok=True)
    classes = ["glioma", "meningioma", "notumor", "pituitary"]
    torch.manual_seed(0)
    torch.save({"state_dict": build_classifier("efficientnet_b0", 4).state_dict(), "arch": "efficientnet_b0",
                "classes": classes, "img_size": 64, "test_fixture": True}, root / "classification" / "model.pt")
    cfg = dict(DEFAULT_CONFIG, channels=[8, 16, 32, 64], strides=[2, 2, 2])
    torch.save({"state_dict": build_unet(cfg).state_dict(), "config": cfg, "img_size": 64, "modality": "ALL",
                "modalities": ["FLAIR", "T1w", "T1gd", "T2w"], "threshold": 0.5, "min_3d_voxels": 150,
                "label": "whole tumour", "test_fixture": True}, root / "segmentation" / "model.pt")
    return root
