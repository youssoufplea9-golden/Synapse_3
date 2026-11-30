"""Inspect downloaded datasets and write reports/dataset_report.{json,md}."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import cv2

REP = Path("reports")


def inspect_kaggle(root: Path, splits_path: Path):
    if not (root / "Training").exists():
        return None
    per = {}
    for split in ("Training", "Testing"):
        per[split] = {c.name: len([p for p in c.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
                      for c in sorted((root / split).iterdir()) if c.is_dir()}
    sample = [p for p in sorted((root / "Training").rglob("*.jpg"))[::max(1, 5712 // 150)][:150]]
    shapes = Counter(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).shape for p in sample)
    info = {"name": "Brain Tumor MRI Dataset (Kaggle)", "source": "https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset",
            "license": "Listed on Kaggle as CC0 1.0; confirm on the dataset page before redistributing",
            "task": "classification", "counts": per, "sample_image_shapes": {f"{h}x{w}": n for (h, w), n in shapes.most_common(5)},
            "num_samples": sum(sum(v.values()) for v in per.values())}
    if splits_path.exists():
        s = json.loads(splits_path.read_text())
        info["splits"] = {k: len(s[k]) for k in ("train", "val", "test")}
        info["dedup"] = s["stats"]
    return info


def inspect_msd(proc: Path, raw: Path):
    sp = proc / "splits.json"
    dj = raw / "Task01_BrainTumour" / "dataset.json"
    if not sp.exists() and not dj.exists():
        return None
    info = {"name": "Medical Segmentation Decathlon Task01_BrainTumour (BraTS-derived)",
            "source": "http://medicaldecathlon.com/", "license": "CC BY-SA 4.0 per the MSD site; confirm before redistributing",
            "task": "segmentation"}
    if dj.exists():
        d = json.loads(dj.read_text())
        info.update({"num_samples": d.get("numTraining"), "modalities": d.get("modality"), "labels": d.get("labels")})
    if sp.exists():
        s = json.loads(sp.read_text())
        info.update({"processed": {"modality": s["modality"], "size": s["size"], "seed": s["seed"], "counts": s["counts"]},
                     "split_unit": "patient (no patient appears in more than one split)"})
        pats = s["patients"]
        info["patient_overlap"] = sum(len(set(pats[a]) & set(pats[b])) for a, b in (("train", "val"), ("train", "test"), ("val", "test")))
    return info


def main():
    REP.mkdir(exist_ok=True)
    ds = [d for d in (inspect_kaggle(Path("data/raw/kaggle_brain_mri"), Path("data/processed/classification_splits.json")),
                      inspect_msd(Path("data/processed/segmentation"), Path("data/raw/msd"))) if d]
    (REP / "dataset_report.json").write_text(json.dumps(ds, indent=2))
    lines = ["# Dataset report", ""]
    if not ds:
        lines.append("No datasets found under data/raw/. Run `python scripts/download_datasets.py` first.")
    for d in ds:
        lines += [f"## {d['name']}", f"- Source: {d['source']}", f"- License: {d['license']}", f"- Task: {d['task']}",
                  f"- Samples: {d.get('num_samples')}", "```json", json.dumps({k: v for k, v in d.items() if k not in ("name", "source", "license", "task", "num_samples")}, indent=1), "```", ""]
    (REP / "dataset_report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
