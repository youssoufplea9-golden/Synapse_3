"""Evaluate the saved U-Net on the held-out patient-level test split."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt, label
from torch.utils.data import DataLoader

from ml.preprocessing.datasets import SegSliceDataset
from ml.preprocessing.io import to_axial
from ml.preprocessing.transforms import resize_2d, zscore_volume
from ml.segmentation.model import build_unet
from ml.training.common import get_device, save_json

MODALITIES = {"FLAIR": 0, "T1w": 1, "T1gd": 2, "T2w": 3}


def hd95_3d(pred: np.ndarray, gt: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> float:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return float("nan")
    pred_border = pred ^ binary_erosion(pred)
    gt_border = gt ^ binary_erosion(gt)
    dt_gt = distance_transform_edt(~gt_border, sampling=spacing)
    dt_pred = distance_transform_edt(~pred_border, sampling=spacing)
    dists = np.concatenate([dt_gt[pred_border], dt_pred[gt_border]])
    return float(np.percentile(dists, 95))


def apply_postprocessing(probs: np.ndarray, thr: float, min_vox: int) -> np.ndarray:
    m = probs > thr
    if min_vox > 0 and m.any():
        lbl, n = label(m, structure=np.ones((3, 3, 3), dtype=int))
        if n > 0:
            cnt = np.bincount(lbl.ravel())
            keep = cnt >= min_vox
            keep[0] = False
            m = keep[lbl]
    return m


def evaluate_cached(model, data_dir: Path, device: torch.device, thr: float):
    files = sorted((data_dir / "test").glob("*.npz"))
    dl = DataLoader(SegSliceDataset(files), batch_size=32, num_workers=2)
    tot = np.zeros(4)
    per_patient = defaultdict(lambda: np.zeros(3))
    i = 0
    with torch.no_grad():
        for x, y in dl:
            fg = (x.abs().sum(dim=1, keepdim=True) > 0).float()
            p = ((torch.sigmoid(model(x.to(device)).float()) > thr).float().cpu()) * fg
            for k in range(len(x)):
                pk, yk = p[k], y[k]
                tp, fp, fn = (pk * yk).sum().item(), (pk * (1 - yk)).sum().item(), ((1 - pk) * yk).sum().item()
                tn = ((1 - pk) * (1 - yk)).sum().item()
                tot += (tp, fp, fn, tn)
                per_patient[files[i].stem.rsplit("_", 1)[0]] += (tp, fp, fn)
                i += 1
    return tot, len(files), per_patient, {}, 0


def evaluate_full_volume(model, data_dir: Path, raw_dir: Path, device: torch.device, thr: float, min_vox: int,
                         size: int, modality: str, in_ch: int):
    splits = json.loads((data_dir / "splits.json").read_text())
    test_ids = sorted(splits["patients"]["test"])
    tot = np.zeros(4)
    per_patient = {}
    hd95_scores = {}
    total_slices = 0
    healthy_fp_px = 0

    with torch.no_grad():
        for pid in test_ids:
            img_nii = nib.as_closest_canonical(nib.load(str(raw_dir / "imagesTr" / f"{pid}.nii.gz")))
            lab_nii = nib.as_closest_canonical(nib.load(str(raw_dir / "labelsTr" / f"{pid}.nii.gz")))
            raw = np.asarray(img_nii.dataobj).astype(np.float32)
            gt_vol = to_axial(np.asarray(lab_nii.dataobj) > 0)

            if modality == "ALL" and in_ch == 4:
                vols = [zscore_volume(to_axial(raw[..., c])) for c in range(4)]
                depth = vols[0].shape[2]
                orig_h = vols[0].shape[0]
                x_slices = np.stack([np.stack([resize_2d(vols[c][..., s], size) for c in range(4)], axis=0) for s in range(depth)])
                fg_slices = np.any(x_slices != 0, axis=1)
            else:
                ch = MODALITIES[modality]
                vol = to_axial(raw[..., ch])
                z = zscore_volume(vol)
                depth = vol.shape[2]
                orig_h = vol.shape[0]
                resized = np.stack([resize_2d(z[..., s], size) for s in range(depth)])
                fg_slices = np.stack([resize_2d(vol[..., s], size) != 0 for s in range(depth)])
                x_slices = np.stack([resized[[max(0, s - 1), s, min(depth - 1, s + 1)]] for s in range(depth)]) if in_ch == 3 else resized[:, None]

            total_slices += depth
            gt_slices = np.stack([resize_2d(gt_vol[..., s].astype(np.uint8), size, nearest=True) > 0 for s in range(depth)])

            preds = []
            for start in range(0, depth, 32):
                xb = torch.from_numpy(x_slices[start:start + 32]).to(device)
                pb = torch.sigmoid(model(xb).float()).cpu().numpy()[:, 0]
                preds.append(pb)
            probs = np.concatenate(preds, axis=0) * fg_slices
            pred_slices = apply_postprocessing(probs, thr, min_vox)

            tp = int(np.count_nonzero(pred_slices & gt_slices))
            fp = int(np.count_nonzero(pred_slices & ~gt_slices))
            fn = int(np.count_nonzero(~pred_slices & gt_slices))
            tn = int(np.count_nonzero(~pred_slices & ~gt_slices))
            tot += (tp, fp, fn, tn)
            per_patient[pid] = np.array([tp, fp, fn], dtype=float)

            empty_gt = ~gt_slices.reshape(depth, -1).any(axis=1)
            healthy_fp_px += int(pred_slices[empty_gt].sum())

            zooms = img_nii.header.get_zooms()[:3]
            scale_xy = orig_h / float(size)
            spacing = (float(zooms[1]) * scale_xy, float(zooms[0]) * scale_xy, float(zooms[2]))
            hd95_scores[pid] = hd95_3d(np.transpose(pred_slices, (1, 2, 0)), np.transpose(gt_slices, (1, 2, 0)), spacing)

    return tot, total_slices, per_patient, hd95_scores, healthy_fp_px


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/segmentation")
    ap.add_argument("--raw-data", default="data/raw/msd/Task01_BrainTumour")
    ap.add_argument("--model", default="models/segmentation/model.pt")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--full-volume", action="store_true", help="Evaluate all 155 slices per test volume")
    a = ap.parse_args()

    device = get_device()
    ck = torch.load(a.model, map_location="cpu", weights_only=True)
    model = build_unet(ck["config"])
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    thr = float(ck.get("threshold", 0.5))
    min_vox = int(ck.get("min_3d_voxels", 0))
    in_ch = int(ck.get("config", {}).get("in_channels", 1))

    if a.full_volume:
        tot, n_slices, per_patient, hd95_scores, healthy_fp_px = evaluate_full_volume(
            model, Path(a.data), Path(a.raw_data), device, thr, min_vox, ck["img_size"], ck.get("modality", "ALL"), in_ch
        )
        mode_note = f"Full-volume 155-slice evaluation (modality={ck.get('modality')}, in_ch={in_ch}, thr={thr}, min_3d_voxels={min_vox})."
    else:
        tot, n_slices, per_patient, hd95_scores, healthy_fp_px = evaluate_cached(model, Path(a.data), device, thr)
        mode_note = f"Cached test-slice evaluation (in_ch={in_ch}, thr={thr})."

    tp, fp, fn, tn = tot
    pdice_map = {pid: float(2 * t / max(2 * t + f + n, 1)) for pid, (t, f, n) in per_patient.items()}
    pdice = list(pdice_map.values())
    q25, q75 = np.percentile(pdice, [25, 75])
    metrics = {
        "model": {"epoch": ck.get("epoch"), "modality": ck.get("modality"), "modalities": ck.get("modalities"),
                  "in_channels": in_ch, "threshold": thr, "min_3d_voxels": min_vox, "label": ck.get("label")},
        "evaluation_mode": "full_volume" if a.full_volume else "cached_slices",
        "test_patients": len(per_patient),
        "test_slices": n_slices,
        "dice": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "iou": float(tp / max(tp + fp + fn, 1)),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "healthy_slice_fp_pixels": healthy_fp_px,
        "per_patient_dice": {
            "mean": float(np.mean(pdice)),
            "std": float(np.std(pdice)),
            "median": float(np.median(pdice)),
            "iqr": float(q75 - q25),
            "by_patient": pdice_map,
            "values": pdice,
        },
        "note": mode_note,
    }
    if hd95_scores:
        valid_hd = [v for v in hd95_scores.values() if np.isfinite(v)]
        metrics["per_patient_hd95_mm"] = {
            "mean": float(np.mean(valid_hd)) if valid_hd else None,
            "median": float(np.median(valid_hd)) if valid_hd else None,
            "by_patient": hd95_scores,
        }
    save_json(metrics, Path(a.reports) / "segmentation_metrics.json")
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("per_patient_dice", "per_patient_hd95_mm")}, indent=2))


if __name__ == "__main__":
    main()
