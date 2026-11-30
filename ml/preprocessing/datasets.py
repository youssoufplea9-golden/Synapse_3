"""PyTorch datasets for classification images and cached segmentation slices."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ml.preprocessing.transforms import cls_tensor, minmax_slice, resize_2d


class ClassificationDataset(Dataset):
    def __init__(self, root, items, size=224, train=False):
        self.root, self.items, self.size, self.train = Path(root), list(items), size, train
        self.aug = None
        if train:
            from torchvision.transforms import v2

            self.aug = v2.Compose([
                v2.RandomHorizontalFlip(),
                v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
                v2.ColorJitter(brightness=0.2, contrast=0.2),
            ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        rel, label = self.items[i]
        img = cv2.imread(str(self.root / rel), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise IOError(f"Unreadable image: {rel}")
        a = resize_2d(minmax_slice(img.astype(np.float32)), self.size)
        t = torch.from_numpy(np.ascontiguousarray(a))[None]
        if self.aug is not None:
            t = self.aug(t).clamp(0, 1)
        t = ((t - 0.449) / 0.226).repeat(3, 1, 1)
        return t, int(label)


def _seg_augment():
    from monai.transforms import Compose, RandAffined, RandFlipd, RandScaleIntensityd, RandShiftIntensityd

    k = ["image", "mask"]
    return Compose([
        RandFlipd(keys=k, prob=0.5, spatial_axis=1),
        RandAffined(keys=k, prob=0.5, rotate_range=(0.26,), scale_range=(0.1, 0.1),
                    translate_range=(8, 8), mode=("bilinear", "nearest"), padding_mode="zeros"),
        RandScaleIntensityd(keys="image", factors=0.1, prob=0.5),
        RandShiftIntensityd(keys="image", offsets=0.1, prob=0.5),
    ])


class SegSliceDataset(Dataset):
    """Cached 2D/2.5D slices (npz with `image` and `mask`) produced by prepare_msd.py."""

    def __init__(self, files, train=False):
        self.files = [Path(f) for f in files]
        self.aug = _seg_augment() if train else None

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with np.load(self.files[i]) as z:
            img = z["image"].astype(np.float32)
            if img.ndim == 2:
                img = img[None]
            msk = z["mask"].astype(np.float32)
            if msk.ndim == 2:
                msk = msk[None]
        if self.aug is not None:
            out = self.aug({"image": img, "mask": msk})
            img, msk = out["image"], out["mask"]
        img = torch.as_tensor(np.asarray(img), dtype=torch.float32)
        msk = (torch.as_tensor(np.asarray(msk), dtype=torch.float32) > 0.5).float()
        return img, msk
