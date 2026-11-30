"""Persist model and dataset metadata in PostgreSQL/SQLite."""
import json
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.models import DatasetRecord, ModelRecord


def _read(path: Path):
    try:
        return json.loads(path.read_text()) if path.exists() else None
    except (OSError, ValueError):
        return None


def sync_records(db: Session, registry, reports_dir: Path) -> None:
    for m in (registry.cls, registry.seg):
        if m is None or db.scalar(select(ModelRecord).where(ModelRecord.sha256 == m.sha256)):
            continue
        metrics = _read(reports_dir / f"{m.task}_metrics.json")
        db.add(ModelRecord(task=m.task, name=m.name, sha256=m.sha256, path=m.path, meta=m.meta, metrics=metrics))
    for d in _read(reports_dir / "dataset_report.json") or []:
        row = db.scalar(select(DatasetRecord).where(DatasetRecord.name == d["name"]))
        details = {k: v for k, v in d.items() if k not in ("name", "task", "source", "license", "num_samples")}
        if row is None:
            db.add(DatasetRecord(name=d["name"], task=d["task"], source=d["source"], license=d["license"],
                                 num_samples=d.get("num_samples"), details=details))
        else:
            row.details, row.num_samples = details, d.get("num_samples")
    db.commit()
