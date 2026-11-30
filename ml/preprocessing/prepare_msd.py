"""Convert Medical Segmentation Decathlon Task01_BrainTumour (BraTS-derived) to cached slices.

Whole-tumour binary masks (labels 1-3 -> 1) from all 4 MRI sequences (FLAIR, T1w, T1gd, T2w) by default,
or a single modality stacked as 2.5D [z-1, z, z+1]. Splits are made by patient BEFORE slicing.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import nibabel as nib
import numpy as np

from ml.preprocessing.io import to_axial
from ml.preprocessing.splits import patient_split
from ml.preprocessing.transforms import resize_2d, zscore_volume

MODALITIES = {"FLAIR": 0, "T1w": 1, "T1gd": 2, "T2w": 3}
ALL_MODALITIES = ["FLAIR", "T1w", "T1gd", "T2w"]


def stack_25d(vol: np.ndarray, z: int, size: int) -> np.ndarray:
    d = vol.shape[2]
    idxs = [max(0, z - 1), z, min(d - 1, z + 1)]
    return np.stack([resize_2d(vol[..., i], size) for i in idxs], axis=0).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/msd/Task01_BrainTumour")
    ap.add_argument("--out", default="data/processed/segmentation")
    ap.add_argument("--modality", default="ALL", choices=["ALL", *MODALITIES.keys()])
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--neg-per-pos", type=float, default=0.3, help="brain slices without tumour kept per tumour slice")
    ap.add_argument("--min-tumor-px", type=int, default=20)
    ap.add_argument("--max-patients", type=int, default=0, help="0 = all")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    root, out = Path(a.root), Path(a.out)
    meta = json.loads((root / "dataset.json").read_text())
    entries = meta["training"]
    if a.max_patients:
        entries = entries[: a.max_patients]
    pid = lambda e: Path(e["image"]).name.replace(".nii.gz", "")
    ids = [pid(e) for e in entries]
    split = patient_split(ids, seed=a.seed)
    which = {p: s for s, lst in split.items() for p in lst}
    rng = random.Random(a.seed)
    counts = {s: {"patients": len(split[s]), "slices": 0, "tumor_slices": 0} for s in split}

    for n, e in enumerate(entries, 1):
        p = pid(e)
        img = nib.as_closest_canonical(nib.load(str(root / e["image"])))
        lab = nib.as_closest_canonical(nib.load(str(root / e["label"])))
        raw = np.asarray(img.dataobj).astype(np.float32)
        msk = to_axial(np.asarray(lab.dataobj) > 0)
        if a.modality == "ALL":
            vols = [zscore_volume(to_axial(raw[..., c])) for c in range(4)]
            ref = vols[0]
        else:
            vol = zscore_volume(to_axial(raw[..., MODALITIES[a.modality]]))
            ref = vol
        tumor_px = msk.reshape(-1, ref.shape[2]).sum(axis=0)
        pos = [z for z in range(ref.shape[2]) if tumor_px[z] >= a.min_tumor_px]
        brain = [z for z in range(ref.shape[2]) if tumor_px[z] == 0 and (ref[..., z] != 0).mean() > 0.05]
        neg = rng.sample(brain, min(len(brain), int(len(pos) * a.neg_per_pos)))
        d = out / which[p]
        d.mkdir(parents=True, exist_ok=True)
        for z in sorted(pos + neg):
            if a.modality == "ALL":
                im = np.stack([resize_2d(vols[c][..., z], a.size) for c in range(4)], axis=0).astype(np.float16)
            else:
                im = stack_25d(vol, z, a.size)
            mk = resize_2d(msk[..., z].astype(np.uint8), a.size, nearest=True).astype(np.uint8)
            np.savez_compressed(d / f"{p}_{z:03d}.npz", image=im, mask=mk)
            counts[which[p]]["slices"] += 1
            counts[which[p]]["tumor_slices"] += int(z in pos)
        if n % 25 == 0:
            print(f"{n}/{len(entries)} patients")
    out.mkdir(parents=True, exist_ok=True)
    in_ch = 4 if a.modality == "ALL" else 3
    mods = ALL_MODALITIES if a.modality == "ALL" else [a.modality]
    (out / "splits.json").write_text(json.dumps({"seed": a.seed, "modality": a.modality, "modalities": mods,
                                                  "size": a.size, "in_channels": in_ch,
                                                  "patients": split, "counts": counts}, indent=1))
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
