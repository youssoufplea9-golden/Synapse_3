"""Model registry and inference. Models are loaded once and reused."""
from __future__ import annotations

import hashlib
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.ndimage import label

from ml.classification.model import build_classifier
from ml.preprocessing.io import MRIData
from ml.preprocessing.transforms import cls_tensor, foreground_slice_index, minmax_slice, resize_2d, zscore_volume
from ml.segmentation.model import build_unet

log = logging.getLogger("synapse.engine")
PREVIEW_MAX = 512
MIN_TUMOR_FRACTION = 0.002
LOW_CONFIDENCE = 0.6


@dataclass
class InferenceResult:
    classification: dict | None
    segmentation: dict | None
    preview: np.ndarray  # uint8 HxW
    overlay: np.ndarray  # uint8 HxWx3 RGB
    mask: np.ndarray | None  # uint8 HxW (0/255)
    slice_index: int
    warnings: list[str] = field(default_factory=list)
    models_used: list[str] = field(default_factory=list)


@dataclass
class LoadedModel:
    task: str
    name: str
    path: str
    sha256: str
    meta: dict
    module: torch.nn.Module


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelRegistry:
    def __init__(self, models_dir, device: str = "auto"):
        self.dir = Path(models_dir)
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                                   ("cpu" if device == "auto" else device))
        self.cls: LoadedModel | None = None
        self.seg: LoadedModel | None = None
        self.errors: dict[str, str] = {}
        self._lock = threading.Lock()

    def load(self) -> None:
        self.cls = self._load("classification", self.dir / "classification" / "model.pt")
        self.seg = self._load("segmentation", self.dir / "segmentation" / "model.pt")

    def _load(self, task: str, path: Path):
        if not path.exists():
            self.errors[task] = f"No weights found at {path.as_posix()}. Train the model first (see README)."
            return None
        try:
            ck = torch.load(path, map_location="cpu", weights_only=True)
            if task == "classification":
                m = build_classifier(ck["arch"], len(ck["classes"]), False)
                name = ck["arch"]
            else:
                m = build_unet(ck["config"])
                in_ch = ck.get("config", {}).get("in_channels", 1)
                name = "unet2d_multimodal" if in_ch == 4 else ("unet25d" if in_ch == 3 else "unet2d")
            m.load_state_dict(ck.pop("state_dict"))
            m.to(self.device).eval()
            self.errors.pop(task, None)
            return LoadedModel(task, name, path.as_posix(), _sha256(path), ck, m)
        except Exception as exc:
            log.exception("Failed to load %s model", task)
            self.errors[task] = f"Weights at {path.as_posix()} could not be loaded: {exc}"
            return None

    @property
    def ready(self) -> bool:
        return self.cls is not None or self.seg is not None

    def describe(self) -> list[dict]:
        out = []
        for task, m in (("classification", self.cls), ("segmentation", self.seg)):
            if m is None:
                out.append({"task": task, "available": False, "name": None, "error": self.errors.get(task)})
                continue
            meta = {k: v for k, v in m.meta.items() if k not in ("state_dict",)}
            out.append({"task": task, "available": True, "name": m.name, "path": m.path, "sha256": m.sha256,
                        "device": str(self.device), "meta": meta, "error": None})
        return out

    def _segment_volume(self, mri: MRIData):
        vol = mri.volume
        size = self.seg.meta["img_size"]
        thr = float(self.seg.meta.get("threshold", 0.5))
        min_vox = int(self.seg.meta.get("min_3d_voxels", 0))
        in_ch = int(self.seg.meta.get("config", {}).get("in_channels", 1))
        d = vol.shape[2]
        probs = np.zeros((d, size, size), dtype=np.float32)
        keep = [i for i in range(d) if (vol[..., i] != 0).mean() > 0.02]
        extra_warn = None

        if in_ch == 4 and mri.multimodal is not None and mri.multimodal.shape[3] >= 4:
            z_vols = [zscore_volume(mri.multimodal[..., c]) for c in range(4)]
            for s in range(0, len(keep), 16):
                idx = keep[s:s + 16]
                batch = np.stack([np.stack([resize_2d(z_vols[c][..., i], size) for c in range(4)], axis=0) for i in idx])
                with torch.no_grad():
                    p = torch.sigmoid(self.seg.module(torch.from_numpy(batch).to(self.device)).float())[:, 0].cpu().numpy()
                probs[idx] = p
        else:
            z = zscore_volume(vol)
            if in_ch == 4:
                extra_warn = "Multimodal segmentation model received single-channel input; channel-replicated fallback used."
            for s in range(0, len(keep), 16):
                idx = keep[s:s + 16]
                if in_ch == 3:
                    batch = np.stack([
                        np.stack([resize_2d(z[..., max(0, i - 1)], size),
                                  resize_2d(z[..., i], size),
                                  resize_2d(z[..., min(d - 1, i + 1)], size)], axis=0)
                        for i in idx
                    ])
                else:
                    single = np.stack([resize_2d(z[..., i], size) for i in idx])[:, None]
                    batch = np.repeat(single, in_ch, axis=1) if in_ch > 1 else single
                with torch.no_grad():
                    p = torch.sigmoid(self.seg.module(torch.from_numpy(batch).to(self.device)).float())[:, 0].cpu().numpy()
                probs[idx] = p
        return probs, thr, min_vox, extra_warn

    def analyze(self, mri: MRIData) -> InferenceResult:
        if not self.ready:
            raise RuntimeError("No models are available.")
        vol = mri.volume
        warnings, used = [], []
        seg_out, mask_native, idx, areas = None, None, None, None
        with self._lock:
            if self.seg is not None:
                probs, thr, min_vox, extra_warn = self._segment_volume(mri)
                in_channels = int(self.seg.meta.get("config", {}).get("in_channels", 1))
                if extra_warn:
                    warnings.append(extra_warn)
                size = probs.shape[1]
                fg = np.stack([resize_2d(vol[..., i], size) != 0 for i in range(vol.shape[2])])
                masks = (probs > thr) & fg
                if mri.is_volume and min_vox > 0 and masks.any():
                    lbl, n = label(masks, structure=np.ones((3, 3, 3), dtype=int))
                    if n > 0:
                        cnt = np.bincount(lbl.ravel())
                        keep_cc = cnt >= min_vox
                        keep_cc[0] = False
                        masks = keep_cc[lbl]
                areas = masks.reshape(len(masks), -1).sum(1)
                min_px = MIN_TUMOR_FRACTION * size * size
                detected = bool(areas.max() >= min_px)
                idx = int(areas.argmax()) if detected else foreground_slice_index(vol)
                brain_px = fg.reshape(len(fg), -1).sum(1)
                brain_total = max(int(brain_px.sum()), 1)
                seg_out = {
                    "tumor_detected": detected,
                    "peak_slice_index": idx, "num_slices": int(vol.shape[2]),
                    "tumor_slices": int((areas >= min_px).sum()),
                    "peak_area_px": int(areas[idx]) if detected else 0,
                    "peak_area_fraction_of_brain_slice": float(areas[idx] / max(brain_px[idx], 1)) if detected else 0.0,
                    "tumor_fraction_of_brain_volume": float(areas[areas >= min_px].sum() / brain_total) if detected else 0.0,
                    "model_resolution": size, "modality_trained_on": self.seg.meta.get("modality"),
                    "label": self.seg.meta.get("label"), "model_name": self.seg.name, "in_channels": in_channels,
                    "modalities": self.seg.meta.get("modalities"),
                }
                mask_native = masks[idx] if detected else np.zeros((size, size), bool)
                used.append("segmentation")
                if self.seg.meta.get("modality") and mri.fmt != "nifti":
                    warnings.append(f"Segmentation was trained on {self.seg.meta['modality']} MRI; "
                                    "results on other contrasts or photos are unreliable.")
            else:
                idx = foreground_slice_index(vol)

            cls_out = None
            if self.cls is not None:
                s01 = minmax_slice(vol[..., idx])
                x = cls_tensor(s01, self.cls.meta["img_size"])[None].to(self.device)
                with torch.no_grad():
                    pr = torch.softmax(self.cls.module(x).float(), 1)[0].cpu().numpy()
                classes = self.cls.meta["classes"]
                top = int(pr.argmax())
                cls_out = {"label": classes[top], "confidence": float(pr[top]),
                           "probabilities": {c: float(p) for c, p in zip(classes, pr)}}
                used.append("classification")
                if pr[top] < LOW_CONFIDENCE:
                    warnings.append("Low classifier confidence; treat this prediction as uncertain.")

        s = vol[..., idx]
        prev = (minmax_slice(s) * 255).astype(np.uint8)
        scale = min(1.0, PREVIEW_MAX / max(prev.shape))
        if scale < 1.0:
            prev = cv2.resize(prev, (int(prev.shape[1] * scale), int(prev.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        rgb = np.repeat(prev[..., None], 3, axis=2)
        mask_png = None
        if mask_native is not None:
            m = cv2.resize(mask_native.astype(np.uint8), (prev.shape[1], prev.shape[0]), interpolation=cv2.INTER_NEAREST)
            mask_png = (m * 255).astype(np.uint8)
            tint = rgb.copy()
            tint[m > 0] = (0.55 * tint[m > 0] + 0.45 * np.array([255, 70, 70])).astype(np.uint8)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(tint, cnts, -1, (0, 229, 255), 1)
            rgb = tint
        if mri.is_volume:
            warnings.append(f"Volume input: showing axial slice {idx + 1} of {mri.depth}.")
        return InferenceResult(cls_out, seg_out, prev, rgb, mask_png, idx, warnings, used)
