"""Evaluate the saved classifier on the held-out test split. Writes real metrics only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, auc, classification_report, confusion_matrix, roc_auc_score, roc_curve)
from torch.utils.data import DataLoader

from ml.classification.model import build_classifier
from ml.preprocessing.datasets import ClassificationDataset
from ml.training.common import get_device, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw/kaggle_brain_mri")
    ap.add_argument("--model", default="models/classification/model.pt")
    ap.add_argument("--splits", default="data/processed/classification_splits.json")
    ap.add_argument("--reports", default="reports")
    a = ap.parse_args()

    device = get_device()
    ck = torch.load(a.model, map_location="cpu", weights_only=True)
    classes = ck["classes"]
    model = build_classifier(ck["arch"], len(classes), False)
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    splits = json.loads(Path(a.splits).read_text())
    dl = DataLoader(ClassificationDataset(a.data, splits["test"], ck["img_size"]), batch_size=32, num_workers=2)
    ys, probs = [], []
    with torch.no_grad():
        for x, y in dl:
            probs.append(torch.softmax(model(x.to(device)).float(), 1).cpu().numpy())
            ys += y.tolist()
    P, Y = np.concatenate(probs), np.array(ys)
    pred = P.argmax(1)
    rep = classification_report(Y, pred, target_names=classes, output_dict=True, zero_division=0)
    cm = confusion_matrix(Y, pred, labels=range(len(classes)))
    roc = {}
    for i, c in enumerate(classes):
        fpr, tpr, _ = roc_curve(Y == i, P[:, i])
        idx = np.linspace(0, len(fpr) - 1, min(60, len(fpr))).astype(int)
        roc[c] = {"fpr": fpr[idx].tolist(), "tpr": tpr[idx].tolist(), "auc": float(auc(fpr, tpr))}
    metrics = {
        "model": {"arch": ck["arch"], "epoch": ck.get("epoch"), "pretrained_init": ck.get("pretrained_init")},
        "test_samples": int(len(Y)), "classes": classes,
        "accuracy": float(accuracy_score(Y, pred)),
        "macro": {k: float(rep["macro avg"][k]) for k in ("precision", "recall", "f1-score")},
        "weighted_f1": float(rep["weighted avg"]["f1-score"]),
        "roc_auc_macro_ovr": float(roc_auc_score(Y, P, multi_class="ovr", average="macro")),
        "per_class": {c: {k: float(rep[c][k]) for k in ("precision", "recall", "f1-score", "support")} for c in classes},
        "confusion_matrix": cm.tolist(), "roc": roc,
        "split_note": "Held-out Testing folder; exact duplicates removed. Dataset has no patient IDs, so patient-level "
                      "separation cannot be guaranteed.",
    }
    out = Path(a.reports)
    save_json(metrics, out / "classification_metrics.json")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=30)
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    fig.tight_layout()
    fig.savefig(out / "classification_confusion_matrix.png", dpi=130)
    print(json.dumps({k: metrics[k] for k in ("accuracy", "macro", "roc_auc_macro_ovr", "test_samples")}, indent=2))


if __name__ == "__main__":
    main()
