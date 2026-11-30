"""Train the multimodal U-Net on cached MSD/BraTS slices and calibrate post-processing on validation volumes."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.losses import DiceFocalLoss
from scipy.ndimage import label
from torch.utils.data import DataLoader
from tqdm import tqdm

from ml.preprocessing.datasets import SegSliceDataset
from ml.preprocessing.io import to_axial
from ml.preprocessing.transforms import resize_2d, zscore_volume
from ml.segmentation.model import DEFAULT_CONFIG, build_unet
from ml.training.common import (EarlyStopping, auto_batch_size, describe_device, get_device,
                                plot_history, save_json, set_seed)

MODALITIES = {"FLAIR": 0, "T1w": 1, "T1gd": 2, "T2w": 3}


def counts(logits, y, thr=0.5):
    p = (torch.sigmoid(logits) > thr).float()
    return ((p * y).sum().item(), (p * (1 - y)).sum().item(), ((1 - p) * y).sum().item())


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


def calibrate_on_val(model, raw_dir: Path, val_ids: list[str], device: torch.device, size: int, modality: str, in_ch: int):
    if not (raw_dir / "imagesTr").is_dir():
        return 0.5, 0
    val_cache = []
    model.eval()
    with torch.no_grad():
        for pid in sorted(val_ids):
            img_p = raw_dir / "imagesTr" / f"{pid}.nii.gz"
            lab_p = raw_dir / "labelsTr" / f"{pid}.nii.gz"
            if not img_p.is_file() or not lab_p.is_file():
                continue
            raw = np.asarray(nib.as_closest_canonical(nib.load(str(img_p))).dataobj).astype(np.float32)
            gt = to_axial(np.asarray(nib.as_closest_canonical(nib.load(str(lab_p))).dataobj) > 0)
            if modality == "ALL" and in_ch == 4:
                vols = [zscore_volume(to_axial(raw[..., c])) for c in range(4)]
                d = vols[0].shape[2]
                xs = np.stack([np.stack([resize_2d(vols[c][..., s], size) for c in range(4)], axis=0) for s in range(d)])
                fg = np.any(xs != 0, axis=1)
            else:
                ch = MODALITIES[modality]
                vol = zscore_volume(to_axial(raw[..., ch]))
                d = vol.shape[2]
                resized = np.stack([resize_2d(vol[..., s], size) for s in range(d)])
                fg = resized != 0
                xs = np.stack([resized[[max(0, s - 1), s, min(d - 1, s + 1)]] for s in range(d)]) if in_ch == 3 else resized[:, None]
            gts = np.stack([resize_2d(gt[..., s].astype(np.uint8), size, nearest=True) > 0 for s in range(d)])
            ps = [torch.sigmoid(model(torch.from_numpy(xs[i:i + 32]).to(device)).float()).cpu().numpy()[:, 0]
                  for i in range(0, d, 32)]
            val_cache.append(((np.concatenate(ps, 0) * fg).astype(np.float16), gts))
    if not val_cache:
        return 0.5, 0
    best_score, best_cfg = -1.0, (0.5, 0)
    for thr in (0.40, 0.45, 0.50, 0.55, 0.60):
        for min_vox in (0, 50, 100, 150):
            dices = []
            for probs, gts in val_cache:
                p = apply_postprocessing(probs, thr, min_vox)
                tp = np.count_nonzero(p & gts)
                fp = np.count_nonzero(p & ~gts)
                fn = np.count_nonzero(~p & gts)
                dices.append(2 * tp / max(2 * tp + fp + fn, 1))
            mean_d = float(np.mean(dices))
            if mean_d > best_score:
                best_score, best_cfg = mean_d, (thr, min_vox)
    print(f"calibrated val post-processing: threshold={best_cfg[0]}, min_3d_voxels={best_cfg[1]} (val_mean_dice={best_score:.4f})")
    return best_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/segmentation")
    ap.add_argument("--raw-data", default="data/raw/msd/Task01_BrainTumour")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=0, help="0 = auto-probe GPU memory")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="models/segmentation")
    ap.add_argument("--reports", default="reports")
    a = ap.parse_args()

    set_seed(a.seed)
    device = get_device()
    root = Path(a.data)
    info = json.loads((root / "splits.json").read_text())
    tr_files, va_files = sorted((root / "train").glob("*.npz")), sorted((root / "val").glob("*.npz"))
    size = info["size"]
    in_ch = info.get("in_channels", DEFAULT_CONFIG["in_channels"])
    cfg = dict(DEFAULT_CONFIG, in_channels=in_ch)
    model = build_unet(cfg).to(device)
    crit = DiceFocalLoss(sigmoid=True, gamma=2.0)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)

    def probe(bs):
        x = torch.randn(bs, in_ch, size, size, device=device)
        y = (torch.rand(bs, 1, size, size, device=device) > 0.9).float()
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = crit(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    bs = a.batch_size or auto_batch_size(probe, [16, 8, 4], device, headroom=False)
    model = build_unet(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3, min_lr=1e-6)
    tl = DataLoader(SegSliceDataset(tr_files, True), batch_size=bs, shuffle=True, num_workers=a.workers,
                    pin_memory=device.type == "cuda", drop_last=True, persistent_workers=a.workers > 0)
    vl = DataLoader(SegSliceDataset(va_files), batch_size=bs * 2, num_workers=a.workers)
    warmup = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, end_factor=1.0, total_iters=max(len(tl), 1))
    print(f"train={len(tr_files)} val={len(va_files)} modality={info['modality']} in_ch={in_ch} batch_size={bs} fp32 lr={a.lr} device={describe_device(device)}")

    stopper, history, out, t0 = EarlyStopping(a.patience), [], Path(a.out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, a.epochs + 1):
        model.train()
        run, n = 0.0, 0
        for x, y in tqdm(tl, desc=f"seg {epoch}/{a.epochs}", leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = crit(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss ({loss.item()}) at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            if epoch == 1:
                warmup.step()
            run, n = run + loss.item() * len(x), n + len(x)
        model.eval()
        tp = fp = fn = vloss = vn = 0.0
        with torch.no_grad():
            for x, y in vl:
                x, y = x.to(device), y.to(device)
                lg = model(x)
                vloss += crit(lg, y).item() * len(x)
                a_, b_, c_ = counts(lg, y)
                tp, fp, fn, vn = tp + a_, fp + b_, fn + c_, vn + len(x)
        dice = 2 * tp / max(2 * tp + fp + fn, 1)
        if epoch > 1:
            sched.step(dice)
        history.append({"epoch": epoch, "train_loss": run / n, "val_loss": vloss / vn, "val_dice": dice,
                        "lr": opt.param_groups[0]["lr"]})
        print(f"epoch {epoch}: train_loss={run / n:.4f} val_loss={vloss / vn:.4f} val_dice={dice:.4f}")
        if stopper.step(dice):
            torch.save({"state_dict": model.state_dict(), "config": cfg, "img_size": size,
                        "modality": info["modality"], "modalities": info.get("modalities", [info["modality"]]),
                        "threshold": 0.5, "min_3d_voxels": 0, "val_dice": dice, "epoch": epoch, "seed": a.seed,
                        "dataset": "Medical Segmentation Decathlon Task01_BrainTumour (BraTS-derived)",
                        "label": "whole tumour (labels 1-3 merged)", "batch_size": bs,
                        "created": dt.datetime.now(dt.timezone.utc).isoformat()}, out / "model.pt")
        if stopper.should_stop:
            print("early stopping")
            break

    ck_path = out / "model.pt"
    if ck_path.is_file() and "patients" in info:
        ck = torch.load(ck_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["state_dict"])
        thr, min_vox = calibrate_on_val(model, Path(a.raw_data), info["patients"]["val"], device, size, info["modality"], in_ch)
        ck["threshold"], ck["min_3d_voxels"] = thr, min_vox
        torch.save(ck, ck_path)

    rep = Path(a.reports)
    save_json(history, rep / "segmentation_history.json")
    plot_history(history, ["train_loss", "val_loss"], rep / "segmentation_loss.png", "Multimodal U-Net loss")
    print(f"best val Dice {stopper.best:.4f}; {round(time.time() - t0)}s -> {ck_path}")


if __name__ == "__main__":
    main()
