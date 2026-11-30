import shutil
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.models import Analysis

IMAGE_KINDS = {"preview": "preview.png", "overlay": "overlay.png", "mask": "mask.png"}


def analysis_dir(storage: Path, analysis_id: str) -> Path:
    return Path(storage) / "analyses" / analysis_id


def original_extension(filename: str, fmt: str) -> str:
    if fmt == "nifti":
        return ".nii.gz" if filename.lower().endswith(".gz") else ".nii"
    return {"jpeg": ".jpg", "png": ".png", "dicom": ".dcm"}[fmt]


def save_png(path: Path, arr: np.ndarray) -> None:
    out = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if arr.ndim == 3 else arr
    if not cv2.imwrite(str(path), out):
        raise OSError(f"Could not write {path}")


def delete_analysis_files(storage: Path, analysis_id: str) -> None:
    shutil.rmtree(analysis_dir(storage, analysis_id), ignore_errors=True)


def purge_expired(db: Session, storage: Path) -> int:
    now = datetime.now(timezone.utc)
    rows = db.scalars(select(Analysis).where(Analysis.expires_at.is_not(None), Analysis.expires_at < now)).all()
    for r in rows:
        delete_analysis_files(storage, r.id)
        db.delete(r)
    db.commit()
    return len(rows)
