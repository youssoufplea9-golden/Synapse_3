"""Download the two datasets used by SYNAPSE 2.0 into data/raw/ (kept out of Git and Docker images).

  kaggle : Brain Tumor MRI Dataset (masoudnickparvar) - 4-class classification, ~150 MB
  msd    : Medical Segmentation Decathlon Task01_BrainTumour (BraTS-derived) - segmentation, ~7 GB

Exit code 2 means a manual step is required (details are printed).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

KAGGLE_SLUG = "masoudnickparvar/brain-tumor-mri-dataset"
NEED_GB = {"kaggle": 1, "msd": 16}


def free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / 2**30


def get_kaggle(raw: Path) -> int:
    dest = raw / "kaggle_brain_mri"
    if (dest / "Training").exists():
        print(f"kaggle: already present at {dest}")
        return 0
    try:
        import kagglehub

        src = Path(kagglehub.dataset_download(KAGGLE_SLUG))
        shutil.copytree(src, dest, dirs_exist_ok=True)
        print(f"kaggle: ready at {dest}")
        return 0
    except Exception as exc:
        print(f"kaggle: automatic download failed ({exc}).\n"
              f"  Manual: accept the dataset page terms at https://www.kaggle.com/datasets/{KAGGLE_SLUG}, configure "
              "~/.kaggle/kaggle.json (or KAGGLE_USERNAME/KAGGLE_KEY), then re-run; or download the zip and extract it "
              f"so that {dest}/Training and {dest}/Testing exist.")
        return 2


def get_msd(raw: Path) -> int:
    dest = raw / "msd"
    if (dest / "Task01_BrainTumour" / "dataset.json").exists():
        print(f"msd: already present at {dest}")
        return 0
    try:
        from monai.apps import DecathlonDataset

        DecathlonDataset(root_dir=str(dest), task="Task01_BrainTumour", section="training", download=True,
                         cache_rate=0.0, num_workers=0)
        print(f"msd: ready at {dest / 'Task01_BrainTumour'}")
        return 0
    except Exception as exc:
        print(f"msd: automatic download failed ({exc}).\n"
              "  Manual: download Task01_BrainTumour.tar from http://medicaldecathlon.com/ and extract it to "
              f"{dest}/ so that {dest}/Task01_BrainTumour/dataset.json exists.\n"
              "  The official BraTS data (Synapse) needs registration and cannot be fetched automatically.")
        return 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["kaggle", "msd", "all"], default="all")
    ap.add_argument("--raw", default="data/raw")
    a = ap.parse_args()
    raw = Path(a.raw)
    todo = ["kaggle", "msd"] if a.dataset == "all" else [a.dataset]
    rc = 0
    for name in todo:
        gb = free_gb(raw)
        if gb < NEED_GB[name]:
            print(f"{name}: needs about {NEED_GB[name]} GB free, only {gb:.1f} GB available - skipped")
            rc = 2
            continue
        rc = max(rc, {"kaggle": get_kaggle, "msd": get_msd}[name](raw))
    sys.exit(rc)


if __name__ == "__main__":
    main()
