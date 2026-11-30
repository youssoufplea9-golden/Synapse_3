"""Normalisation, resizing and tensor conversion shared by training and inference."""
from __future__ import annotations

import cv2
import numpy as np

CLS_MEAN = 0.449
CLS_STD = 0.226


def zscore_volume(vol: np.ndarray, clip: float = 5.0) -> np.ndarray:
    """Z-score using non-zero voxels only (BraTS convention); background stays 0."""
    mask = vol != 0
    nz = vol[mask]
    if nz.size < 100:
        nz = vol.ravel()
        mask = np.ones_like(vol, dtype=bool)
    mu, sd = float(nz.mean()), float(nz.std())
    if sd < 1e-6:
        sd = 1.0
    out = np.where(mask, (vol - mu) / sd, 0.0)
    return np.clip(out, -clip, clip).astype(np.float32)


def minmax_slice(a: np.ndarray, p_low: float = 1.0, p_high: float = 99.5) -> np.ndarray:
    """Percentile-clipped min-max scaling of a 2D slice to [0, 1]."""
    nz = a[a != 0]
    if nz.size < 50:
        nz = a.ravel()
    lo, hi = np.percentile(nz, [p_low, p_high])
    if hi - lo < 1e-6:
        return np.zeros_like(a, dtype=np.float32)
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def resize_2d(a: np.ndarray, size: int, nearest: bool = False) -> np.ndarray:
    if a.shape == (size, size):
        return a
    if nearest:
        interp = cv2.INTER_NEAREST
    else:
        interp = cv2.INTER_AREA if max(a.shape) > size else cv2.INTER_LINEAR
    return cv2.resize(a, (size, size), interpolation=interp)


def foreground_slice_index(vol: np.ndarray) -> int:
    """Axial slice with the largest non-zero area (fallback when no tumour is segmented)."""
    counts = (vol != 0).reshape(-1, vol.shape[2]).sum(axis=0)
    return int(counts.argmax()) if counts.max() > 0 else vol.shape[2] // 2


def cls_tensor(slice01: np.ndarray, size: int):
    """[0,1] slice -> normalised 3xSxS float tensor for the classifier."""
    import torch

    a = resize_2d(slice01, size)
    t = torch.from_numpy(np.ascontiguousarray(a))[None]
    t = (t - CLS_MEAN) / CLS_STD
    return t.repeat(3, 1, 1)
