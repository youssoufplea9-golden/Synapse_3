"""Leak-aware dataset splits."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png"}


def patient_split(ids, val_frac=0.15, test_frac=0.15, seed=42):
    """Split patient identifiers (never individual slices) into train/val/test."""
    ids = sorted(set(ids))
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_test = max(1, round(len(ids) * test_frac))
    n_val = max(1, round(len(ids) * val_frac))
    return {"test": ids[:n_test], "val": ids[n_test:n_test + n_val], "train": ids[n_test + n_val:]}


def _md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def build_classification_splits(root: Path, seed=42, val_frac=0.1, out: Path | None = None):
    """Folder layout: root/Training/<class>/*.jpg and root/Testing/<class>/*.jpg.

    The provided Testing folder is kept as the held-out test set. Exact duplicate files
    are removed (a duplicate of a test image is removed from training). The dataset has no
    patient identifiers, so patient-level separation cannot be guaranteed for it.
    """
    from sklearn.model_selection import train_test_split

    root = Path(root)
    classes = sorted(d.name for d in (root / "Training").iterdir() if d.is_dir())

    def collect(split):
        rows = []
        for ci, c in enumerate(classes):
            d = root / split / c
            for p in sorted(d.glob("*")) if d.exists() else []:
                if p.suffix.lower() in IMG_EXT:
                    rows.append((str(p.relative_to(root)), ci, _md5(p)))
        return rows

    train_all, test = collect("Training"), collect("Testing")
    test_hashes = {h for *_, h in test}
    seen, train_u, dup_in_train, dup_with_test = set(), [], 0, 0
    for rel, ci, h in train_all:
        if h in test_hashes:
            dup_with_test += 1
        elif h in seen:
            dup_in_train += 1
        else:
            seen.add(h)
            train_u.append((rel, ci))
    test_u, seen_t = [], set()
    for rel, ci, h in test:
        if h not in seen_t:
            seen_t.add(h)
            test_u.append((rel, ci))
    tr, va = train_test_split(train_u, test_size=val_frac, random_state=seed, stratify=[c for _, c in train_u])
    res = {
        "classes": classes, "seed": seed,
        "train": tr, "val": va, "test": test_u,
        "stats": {"train_files": len(train_all), "test_files": len(test),
                  "removed_duplicates_within_train": dup_in_train,
                  "removed_train_files_duplicated_in_test": dup_with_test},
    }
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res))
    return res
