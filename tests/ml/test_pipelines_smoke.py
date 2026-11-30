"""End-to-end smoke tests of the data-prep, training and evaluation scripts on SYNTHETIC data.

They prove the pipelines run and produce artefacts. The resulting metrics say nothing about real performance.
"""
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from tests.helpers import phantom

pytestmark = pytest.mark.slow
PY = sys.executable
REPO = Path(__file__).resolve().parents[2]


def run(args, cwd):
    r = subprocess.run([PY, *args], cwd=cwd, capture_output=True, text=True, timeout=900,
                       env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin", "HOME": str(cwd)})
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-2500:]
    return r.stdout


def test_msd_prepare_train_evaluate(tmp_path):
    import nibabel as nib

    root = tmp_path / "data/raw/msd/Task01_BrainTumour"
    (root / "imagesTr").mkdir(parents=True)
    (root / "labelsTr").mkdir()
    entries = []
    for p in range(10):
        vol = np.stack([phantom(48, tumor=True, seed=p * 7 + z) for z in range(8)], -1)
        img4 = np.stack([vol, vol * 0.8, vol * 0.9, vol * 0.7], -1).astype(np.float32)
        lab = np.zeros(vol.shape, np.uint8)
        lab[28:38, 14:24, :] = 1
        nib.save(nib.Nifti1Image(img4, np.eye(4)), str(root / f"imagesTr/BRATS_{p:03d}.nii.gz"))
        nib.save(nib.Nifti1Image(lab, np.eye(4)), str(root / f"labelsTr/BRATS_{p:03d}.nii.gz"))
        entries.append({"image": f"./imagesTr/BRATS_{p:03d}.nii.gz", "label": f"./labelsTr/BRATS_{p:03d}.nii.gz"})
    (root / "dataset.json").write_text(json.dumps({"training": entries, "numTraining": 10}))

    out = run(["-m", "ml.preprocessing.prepare_msd", "--size", "64", "--min-tumor-px", "5"], tmp_path)
    info = json.loads((tmp_path / "data/processed/segmentation/splits.json").read_text())
    pats = info["patients"]
    assert not (set(pats["train"]) & set(pats["val"]) | set(pats["train"]) & set(pats["test"]) | set(pats["val"]) & set(pats["test"]))
    assert all(info["counts"][s]["slices"] > 0 for s in ("train", "val", "test"))
    # no slice file belongs to a patient from another split
    for s in ("train", "val", "test"):
        for f in (tmp_path / "data/processed/segmentation" / s).glob("*.npz"):
            assert f.stem.rsplit("_", 1)[0] in pats[s]

    run(["-m", "ml.training.train_segmentation", "--epochs", "2", "--batch-size", "4", "--workers", "0"], tmp_path)
    assert (tmp_path / "models/segmentation/model.pt").exists()
    hist = json.loads((tmp_path / "reports/segmentation_history.json").read_text())
    assert len(hist) >= 1 and {"train_loss", "val_dice"} <= set(hist[0])
    run(["-m", "ml.evaluation.evaluate_segmentation"], tmp_path)
    m = json.loads((tmp_path / "reports/segmentation_metrics.json").read_text())
    assert {"dice", "iou", "sensitivity", "specificity"} <= set(m) and all(0 <= m[k] <= 1 for k in ("dice", "iou", "sensitivity", "specificity"))
    assert m["test_patients"] >= 1


def test_classifier_train_evaluate(tmp_path):
    root = tmp_path / "data/raw/kaggle_brain_mri"
    rng = np.random.default_rng(0)
    for split, n in (("Training", 14), ("Testing", 6)):
        for ci, c in enumerate(("glioma", "meningioma", "notumor", "pituitary")):
            d = root / split / c
            d.mkdir(parents=True)
            for i in range(n):
                img = phantom(64, tumor=ci != 2, seed=int(rng.integers(1e6)))
                cv2.imwrite(str(d / f"{i}.jpg"), img.astype(np.uint8))
    run(["-m", "ml.training.train_classifier", "--archs", "efficientnet_b0", "--epochs", "2", "--size", "64",
         "--batch-size", "8", "--workers", "0", "--no-pretrained"], tmp_path)
    assert (tmp_path / "models/classification/model.pt").exists()
    assert (tmp_path / "reports/classification_arch_comparison.json").exists()
    run(["-m", "ml.evaluation.evaluate_classifier"], tmp_path)
    m = json.loads((tmp_path / "reports/classification_metrics.json").read_text())
    assert m["classes"] == ["glioma", "meningioma", "notumor", "pituitary"] and m["test_samples"] > 0
    assert 0 <= m["accuracy"] <= 1 and np.array(m["confusion_matrix"]).sum() == m["test_samples"]
    assert (tmp_path / "reports/classification_confusion_matrix.png").exists()
