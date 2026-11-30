"""Train and compare classifiers on the Kaggle Brain Tumor MRI dataset; keep the best by validation macro-F1."""
from __future__ import annotations

import argparse
import datetime as dt
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from ml.classification.model import ARCHS, build_classifier
from ml.preprocessing.datasets import ClassificationDataset
from ml.preprocessing.splits import build_classification_splits
from ml.training.common import (EarlyStopping, auto_batch_size, autocast, describe_device, get_device, make_scaler,
                                plot_history, save_json, set_seed)


def evaluate(model, loader, device, crit):
    model.eval()
    loss, ys, ps = 0.0, [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with autocast(device):
                out = model(x)
                loss += crit(out, y).item() * len(y)
            ys += y.tolist()
            ps += out.argmax(1).tolist()
    return loss / len(ys), accuracy_score(ys, ps), f1_score(ys, ps, average="macro")


def train_arch(arch, a, splits, root, device, ckpt_dir):
    classes = splits["classes"]
    model = None
    try:
        model = build_classifier(arch, len(classes), pretrained=a.pretrained)
        pretrained = a.pretrained
    except Exception as exc:  # offline: fall back to random init, and say so
        print(f"[warn] pretrained weights unavailable for {arch} ({exc}); training from scratch")
        model, pretrained = build_classifier(arch, len(classes), False), False
    model.to(device)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    scaler = make_scaler(device)

    def probe(bs):
        x = torch.randn(bs, 3, a.size, a.size, device=device)
        y = torch.randint(0, len(classes), (bs,), device=device)
        opt.zero_grad(set_to_none=True)
        with autocast(device):
            loss = crit(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

    bs = a.batch_size or auto_batch_size(probe, [64, 32, 24, 16, 8, 4], device)
    # probing mutated weights/optimizer state: rebuild cleanly
    model = build_classifier(arch, len(classes), pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    scaler = make_scaler(device)

    tl = DataLoader(ClassificationDataset(root, splits["train"], a.size, True), batch_size=bs, shuffle=True,
                    num_workers=a.workers, pin_memory=device.type == "cuda", drop_last=True,
                    persistent_workers=a.workers > 0)
    vl = DataLoader(ClassificationDataset(root, splits["val"], a.size), batch_size=bs * 2, num_workers=a.workers)
    stopper, history, best_path, t0 = EarlyStopping(a.patience), [], ckpt_dir / f"{arch}.pt", time.time()
    print(f"[{arch}] batch_size={bs} pretrained={pretrained} device={describe_device(device)}")
    for epoch in range(1, a.epochs + 1):
        model.train()
        run, n = 0.0, 0
        for x, y in tqdm(tl, desc=f"{arch} {epoch}/{a.epochs}", leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast(device):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run, n = run + loss.item() * len(y), n + len(y)
        vloss, vacc, vf1 = evaluate(model, vl, device, crit)
        sched.step(vf1)
        history.append({"epoch": epoch, "train_loss": run / n, "val_loss": vloss, "val_acc": vacc, "val_f1": vf1,
                        "lr": opt.param_groups[0]["lr"]})
        print(f"[{arch}] epoch {epoch}: train_loss={run / n:.4f} val_loss={vloss:.4f} val_acc={vacc:.4f} val_f1={vf1:.4f}")
        if stopper.step(vf1):
            torch.save({"state_dict": model.state_dict(), "arch": arch, "classes": classes, "img_size": a.size,
                        "pretrained_init": pretrained, "val_macro_f1": vf1, "val_acc": vacc, "epoch": epoch,
                        "seed": a.seed, "dataset": "Kaggle Brain Tumor MRI Dataset (masoudnickparvar)",
                        "created": dt.datetime.now(dt.timezone.utc).isoformat(), "batch_size": bs}, best_path)
        if stopper.should_stop:
            print(f"[{arch}] early stopping")
            break
    return {"arch": arch, "best_val_macro_f1": stopper.best, "epochs_run": len(history), "batch_size": bs,
            "pretrained_init": pretrained, "seconds": round(time.time() - t0), "history": history, "path": str(best_path)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw/kaggle_brain_mri")
    ap.add_argument("--archs", nargs="+", default=["efficientnet_b0"], choices=ARCHS)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=0, help="0 = auto-probe GPU memory")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    ap.add_argument("--out", default="models/classification")
    ap.add_argument("--reports", default="reports")
    a = ap.parse_args()

    set_seed(a.seed)
    device = get_device()
    root = Path(a.data)
    splits = build_classification_splits(root, a.seed, out=Path("data/processed/classification_splits.json"))
    print(f"splits: train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])} {splits['stats']}")
    out = Path(a.out)
    (out / "candidates").mkdir(parents=True, exist_ok=True)
    results = [train_arch(arch, a, splits, root, device, out / "candidates") for arch in a.archs]
    best = max(results, key=lambda r: r["best_val_macro_f1"])
    shutil.copy(best["path"], out / "model.pt")
    rep = Path(a.reports)
    save_json([{k: v for k, v in r.items() if k != "history"} for r in results], rep / "classification_arch_comparison.json")
    save_json(best["history"], rep / "classification_history.json")
    plot_history(best["history"], ["train_loss", "val_loss"], rep / "classification_loss.png", f"{best['arch']} loss")
    print(f"selected: {best['arch']} (val macro-F1 {best['best_val_macro_f1']:.4f}) -> {out / 'model.pt'}")


if __name__ == "__main__":
    main()
