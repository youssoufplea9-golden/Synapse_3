import json
import logging
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, Response
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from backend.app import __version__
from backend.app.models import Analysis
from backend.app.schemas import AnalysisDetail, AnalysisList, AnalysisSummary, Health, ModelInfo, Stats
from backend.app.services.report import build_report
from backend.app.services.storage import (IMAGE_KINDS, analysis_dir, delete_analysis_files, original_extension,
                                          save_png)
from ml.preprocessing.io import MRIValidationError, detect_format, load_mri, validate_header

log = logging.getLogger("synapse.api")
router = APIRouter(prefix="/api/v1")


def get_db(request: Request):
    db = request.app.state.sessionmaker()
    try:
        yield db
    finally:
        db.close()


def _detail(a: Analysis, storage: Path) -> AnalysisDetail:
    adir = analysis_dir(storage, a.id)
    images = {k: f"/api/v1/analyses/{a.id}/images/{k}" for k, f in IMAGE_KINDS.items() if (adir / f).exists()}
    return AnalysisDetail(id=a.id, created_at=a.created_at, expires_at=a.expires_at, filename=a.filename,
                          file_format=a.file_format, file_size=a.file_size, status=a.status,
                          classification=a.classification, segmentation=a.segmentation, warnings=a.warnings or [],
                          models_used=a.models_used or [], slice_index=a.slice_index, inference_ms=a.inference_ms,
                          error=a.error, images=images, report_url=f"/api/v1/analyses/{a.id}/report")


def _summary(a: Analysis) -> AnalysisSummary:
    c, s = a.classification, a.segmentation
    return AnalysisSummary(id=a.id, created_at=a.created_at, filename=a.filename, file_format=a.file_format,
                           status=a.status, label=c["label"] if c else None,
                           confidence=c["confidence"] if c else None,
                           tumor_detected=s["tumor_detected"] if s else None)


def _get_or_404(db: Session, analysis_id: str) -> Analysis:
    a = db.get(Analysis, analysis_id)
    if a is None:
        raise HTTPException(404, detail={"code": "not_found", "message": "Analysis not found."})
    return a


@router.post("/analyze", response_model=AnalysisDetail, status_code=201)
async def analyze(request: Request, file: UploadFile = File(...), db: Session = Depends(get_db)):
    st, registry = request.app.state.settings, request.app.state.registry
    if not registry.ready:
        raise HTTPException(503, detail={"code": "models_unavailable",
                                         "message": "No trained models are loaded. Train the models and restart the backend.",
                                         "models": registry.describe()})
    name = Path(file.filename or "upload").name[:255] or "upload"
    try:
        detect_format(name)
    except MRIValidationError as exc:
        raise HTTPException(415, detail={"code": "unsupported_type", "message": str(exc)})

    limit, buf = st.max_upload_mb * 2**20, bytearray()
    while chunk := await file.read(1 << 20):
        buf += chunk
        if len(buf) > limit:
            raise HTTPException(413, detail={"code": "too_large", "message": f"File exceeds {st.max_upload_mb} MB."})
    if not buf:
        raise HTTPException(400, detail={"code": "empty_file", "message": "The uploaded file is empty."})
    try:
        fmt = validate_header(name, bytes(buf[:512]))
    except MRIValidationError as exc:
        raise HTTPException(422, detail={"code": "invalid_file", "message": str(exc)})

    aid = str(uuid.uuid4())
    adir = analysis_dir(st.storage_dir, aid)
    adir.mkdir(parents=True, exist_ok=True)
    original = adir / f"original{original_extension(name, fmt)}"
    original.write_bytes(bytes(buf))
    try:
        mri = await run_in_threadpool(load_mri, original, fmt)
    except MRIValidationError as exc:
        delete_analysis_files(st.storage_dir, aid)
        raise HTTPException(422, detail={"code": "invalid_file", "message": str(exc)})

    t0 = time.perf_counter()
    try:
        res = await run_in_threadpool(registry.analyze, mri)
        save_png(adir / "preview.png", res.preview)
        save_png(adir / "overlay.png", res.overlay)
        if res.mask is not None:
            save_png(adir / "mask.png", res.mask)
    except Exception as exc:
        log.exception("Inference failed for %s", aid)
        db.add(Analysis(id=aid, filename=name, file_format=fmt, file_size=len(buf), status="failed",
                        error=f"{type(exc).__name__}: {exc}", warnings=[], models_used=[]))
        db.commit()
        delete_analysis_files(st.storage_dir, aid)
        raise HTTPException(500, detail={"code": "inference_failed", "message": "Analysis failed.", "analysis_id": aid})
    ms = int((time.perf_counter() - t0) * 1000)
    exp = datetime.now(timezone.utc) + timedelta(days=st.retention_days) if st.retention_days else None
    row = Analysis(id=aid, filename=name, file_format=fmt, file_size=len(buf), status="completed",
                   classification=res.classification, segmentation=res.segmentation, warnings=res.warnings,
                   models_used=res.models_used, slice_index=res.slice_index, inference_ms=ms, expires_at=exp)
    db.add(row)
    db.commit()
    db.refresh(row)
    return _detail(row, st.storage_dir)


@router.get("/analyses", response_model=AnalysisList)
def list_analyses(request: Request, limit: int = 20, offset: int = 0, q: str | None = None,
                  label: str | None = None, db: Session = Depends(get_db)):
    limit, offset = max(1, min(limit, 100)), max(0, offset)
    stmt = select(Analysis)
    if q:
        stmt = stmt.where(Analysis.filename.ilike(f"%{q}%"))
    rows = db.scalars(stmt.order_by(Analysis.created_at.desc())).all()
    if label:
        rows = [r for r in rows if r.classification and r.classification["label"] == label]
    return AnalysisList(items=[_summary(r) for r in rows[offset:offset + limit]], total=len(rows), limit=limit, offset=offset)


@router.get("/analyses/{analysis_id}", response_model=AnalysisDetail)
def get_analysis(analysis_id: str, request: Request, db: Session = Depends(get_db)):
    return _detail(_get_or_404(db, analysis_id), request.app.state.settings.storage_dir)


@router.get("/analyses/{analysis_id}/images/{kind}")
def get_image(analysis_id: str, kind: str, request: Request, db: Session = Depends(get_db)):
    _get_or_404(db, analysis_id)
    if kind not in IMAGE_KINDS:
        raise HTTPException(404, detail={"code": "not_found", "message": "Unknown image kind."})
    p = analysis_dir(request.app.state.settings.storage_dir, analysis_id) / IMAGE_KINDS[kind]
    if not p.exists():
        raise HTTPException(404, detail={"code": "not_found", "message": f"No {kind} image for this analysis."})
    return FileResponse(p, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


@router.get("/analyses/{analysis_id}/report", response_class=HTMLResponse)
def get_report(analysis_id: str, request: Request, db: Session = Depends(get_db)):
    a = _get_or_404(db, analysis_id)
    html = build_report(a, analysis_dir(request.app.state.settings.storage_dir, a.id), request.app.state.registry.describe())
    return HTMLResponse(html, headers={"Content-Disposition": f'attachment; filename="synapse-report-{a.id[:8]}.html"'})


@router.delete("/analyses/{analysis_id}", status_code=204)
def delete_analysis(analysis_id: str, request: Request, db: Session = Depends(get_db)):
    a = _get_or_404(db, analysis_id)
    delete_analysis_files(request.app.state.settings.storage_dir, a.id)
    db.delete(a)
    db.commit()
    return Response(status_code=204)


@router.get("/models", response_model=list[ModelInfo])
def list_models(request: Request):
    return request.app.state.registry.describe()


def _json(p: Path):
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except (OSError, ValueError):
        return None


@router.get("/models/performance")
def performance(request: Request):
    r = request.app.state.settings.reports_dir
    cm, sm = _json(r / "classification_metrics.json"), _json(r / "segmentation_metrics.json")
    return {
        "classification": {"metrics": cm, "history": _json(r / "classification_history.json"),
                           "architectures": _json(r / "classification_arch_comparison.json")} if cm else None,
        "segmentation": {"metrics": sm, "history": _json(r / "segmentation_history.json")} if sm else None,
        "datasets": _json(r / "dataset_report.json"),
    }


@router.get("/stats", response_model=Stats)
def stats(request: Request, db: Session = Depends(get_db)):
    ok = db.scalars(select(Analysis).where(Analysis.status == "completed")).all()
    week = datetime.now(timezone.utc) - timedelta(days=7)
    labels: dict[str, int] = {}
    for a in ok:
        if a.classification:
            labels[a.classification["label"]] = labels.get(a.classification["label"], 0) + 1
    ms = [a.inference_ms for a in ok if a.inference_ms]
    reg = request.app.state.registry
    return Stats(total_analyses=len(ok),
                 last_7_days=sum(1 for a in ok if (a.created_at.replace(tzinfo=timezone.utc) if a.created_at.tzinfo is None else a.created_at) >= week),
                 tumor_detected=sum(1 for a in ok if a.segmentation and a.segmentation["tumor_detected"]),
                 avg_inference_ms=sum(ms) / len(ms) if ms else None, by_label=labels,
                 models_available={"classification": reg.cls is not None, "segmentation": reg.seg is not None})


@router.get("/health", response_model=Health)
def health(request: Request, db: Session = Depends(get_db)):
    reg = request.app.state.registry
    try:
        db.execute(text("SELECT 1"))
        dbs = "ok"
    except Exception:
        dbs = "error"
    body = Health(status="ok" if dbs == "ok" and reg.ready else ("degraded" if dbs == "ok" else "error"), database=dbs,
                  models={"classification": reg.cls is not None, "segmentation": reg.seg is not None},
                  device=str(reg.device), version=__version__)
    if dbs != "ok":
        raise HTTPException(503, detail=body.model_dump())
    return body
