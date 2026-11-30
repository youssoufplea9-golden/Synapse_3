import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from backend.app.models import Analysis
from backend.app.services.storage import analysis_dir, purge_expired
from tests.helpers import dicom_bytes, nifti_bytes, png_bytes

CLASSES = {"glioma", "meningioma", "notumor", "pituitary"}


def upload(client, name, data, mime="application/octet-stream"):
    return client.post("/api/v1/analyze", files={"file": (name, data, mime)})


def test_health_ok_with_models(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["database"] == "ok"
    assert body["models"] == {"classification": True, "segmentation": True}


def test_health_degraded_without_models(no_model_client):
    body = no_model_client.get("/api/v1/health").json()
    assert body["status"] == "degraded" and body["models"] == {"classification": False, "segmentation": False}


def test_models_endpoint(client, no_model_client):
    m = {x["task"]: x for x in client.get("/api/v1/models").json()}
    assert m["classification"]["available"] and m["classification"]["name"] == "efficientnet_b0"
    assert len(m["segmentation"]["sha256"]) == 64
    segmentation = m["segmentation"]
    assert segmentation["name"] == "unet2d_multimodal"
    assert segmentation["meta"]["modality"] == "ALL"
    assert segmentation["meta"]["modalities"] == ["FLAIR", "T1w", "T1gd", "T2w"]
    assert segmentation["meta"]["config"]["in_channels"] == 4
    assert segmentation["meta"]["threshold"] == 0.5
    assert segmentation["meta"]["min_3d_voxels"] == 150
    n = no_model_client.get("/api/v1/models").json()
    assert all(not x["available"] and "No weights found" in x["error"] for x in n)


def test_analyze_png_end_to_end(client):
    r = upload(client, "brain.png", png_bytes(), "image/png")
    assert r.status_code == 201, r.text
    a = r.json()
    assert a["status"] == "completed" and a["file_format"] == "png"
    c = a["classification"]
    assert c["label"] in CLASSES and 0 <= c["confidence"] <= 1
    assert set(c["probabilities"]) == CLASSES and sum(c["probabilities"].values()) == pytest.approx(1, abs=1e-4)
    assert a["segmentation"]["num_slices"] == 1 and set(a["models_used"]) == {"classification", "segmentation"}
    assert a["segmentation"]["model_name"] == "unet2d_multimodal"
    assert a["segmentation"]["modality_trained_on"] == "ALL"
    assert a["segmentation"]["modalities"] == ["FLAIR", "T1w", "T1gd", "T2w"]
    assert a["segmentation"]["in_channels"] == 4
    for kind in ("preview", "overlay"):
        img = client.get(a["images"][kind])
        assert img.status_code == 200 and img.headers["content-type"] == "image/png"
    got = client.get(f"/api/v1/analyses/{a['id']}")
    assert got.status_code == 200 and got.json()["id"] == a["id"]
    assert a["expires_at"] is not None


def test_analyze_nifti_volume_and_4d(client, tmp_path):
    a = upload(client, "vol.nii.gz", nifti_bytes(tmp_path, depth=12)).json()
    assert a["file_format"] == "nifti" and a["segmentation"]["num_slices"] == 12
    assert any("Volume input" in w for w in a["warnings"])
    d = tmp_path / "four"
    d.mkdir()
    b = upload(client, "multi.nii.gz", nifti_bytes(d, depth=8, channels=4))
    assert b.status_code == 201 and b.json()["segmentation"]["num_slices"] == 8


def test_analyze_dicom(client, tmp_path):
    r = upload(client, "slice.dcm", dicom_bytes(tmp_path))
    assert r.status_code == 201 and r.json()["file_format"] == "dicom"


def test_dicom_wrong_modality_rejected(client, tmp_path):
    r = upload(client, "ct.dcm", dicom_bytes(tmp_path, modality="CT"))
    assert r.status_code == 422 and "expected 'MR'" in r.json()["detail"]["message"]


@pytest.mark.parametrize("name,data,status,code", [
    ("notes.txt", b"hello", 415, "unsupported_type"),
    ("fake.png", b"this is not a png at all", 422, "invalid_file"),
    ("empty.png", b"", 400, "empty_file"),
    ("fake.nii.gz", b"plain text", 422, "invalid_file"),
])
def test_upload_validation(client, name, data, status, code):
    r = upload(client, name, data)
    assert r.status_code == status and r.json()["detail"]["code"] == code
    assert client.get("/api/v1/analyses").json()["total"] == 0  # nothing persisted


def test_constant_image_rejected(client):
    import cv2
    ok, buf = cv2.imencode(".png", np.zeros((64, 64), np.uint8))
    r = upload(client, "black.png", buf.tobytes())
    assert r.status_code == 422 and "empty" in r.json()["detail"]["message"]


def test_too_large(small_limit_client):
    r = upload(small_limit_client, "big.png", b"\x89PNG\r\n\x1a\n" + b"0" * (2 * 2**20))
    assert r.status_code == 413


def test_no_models_returns_503(no_model_client):
    r = upload(no_model_client, "brain.png", png_bytes())
    assert r.status_code == 503 and r.json()["detail"]["code"] == "models_unavailable"


def test_history_search_pagination_stats(client):
    for n in ("alpha.png", "beta.png", "gamma.jpg"):
        data = png_bytes(ext=".jpg" if n.endswith("jpg") else ".png")
        assert upload(client, n, data).status_code == 201
    allr = client.get("/api/v1/analyses?limit=2").json()
    assert allr["total"] == 3 and len(allr["items"]) == 2
    assert [i["filename"] for i in client.get("/api/v1/analyses?q=gam").json()["items"]] == ["gamma.jpg"]
    st = client.get("/api/v1/stats").json()
    assert st["total_analyses"] == 3 and st["last_7_days"] == 3 and sum(st["by_label"].values()) == 3
    assert st["avg_inference_ms"] > 0


def test_report_download(client):
    a = upload(client, "brain.png", png_bytes()).json()
    r = client.get(a["report_url"])
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
    assert "not clinically validated" in r.text and "data:image/png;base64" in r.text
    assert "unet2d_multimodal" in r.text and "ALL (FLAIR, T1w, T1gd, T2w)" in r.text


def test_delete_removes_record_and_files(client):
    a = upload(client, "brain.png", png_bytes()).json()
    d = analysis_dir(client.app.state.settings.storage_dir, a["id"])
    assert d.exists()
    assert client.delete(f"/api/v1/analyses/{a['id']}").status_code == 204
    assert not d.exists()
    assert client.get(f"/api/v1/analyses/{a['id']}").status_code == 404
    assert client.delete(f"/api/v1/analyses/{a['id']}").status_code == 404


def test_retention_purges_expired(client):
    a = upload(client, "old.png", png_bytes()).json()
    keep = upload(client, "new.png", png_bytes()).json()
    st = client.app.state
    with st.sessionmaker() as db:
        row = db.get(Analysis, a["id"])
        row.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        db.commit()
        assert purge_expired(db, st.settings.storage_dir) == 1
    assert client.get(f"/api/v1/analyses/{a['id']}").status_code == 404
    assert not analysis_dir(st.settings.storage_dir, a["id"]).exists()
    assert client.get(f"/api/v1/analyses/{keep['id']}").status_code == 200


def test_inference_failure_is_reported_and_cleaned(client, monkeypatch):
    def boom(_):
        raise RuntimeError("boom")
    monkeypatch.setattr(client.app.state.registry, "analyze", boom)
    r = upload(client, "brain.png", png_bytes())
    assert r.status_code == 500 and r.json()["detail"]["code"] == "inference_failed"
    aid = r.json()["detail"]["analysis_id"]
    assert not analysis_dir(client.app.state.settings.storage_dir, aid).exists()
    with client.app.state.sessionmaker() as db:
        assert db.get(Analysis, aid).status == "failed"
    assert client.get("/api/v1/stats").json()["total_analyses"] == 0


def test_performance_reads_real_reports(client, tmp_path):
    assert client.get("/api/v1/models/performance").json()["classification"] is None
    rd = client.app.state.settings.reports_dir
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "classification_metrics.json").write_text(json.dumps({"accuracy": 0.5}))
    p = client.get("/api/v1/models/performance").json()
    assert p["classification"]["metrics"] == {"accuracy": 0.5} and p["segmentation"] is None


def test_model_and_dataset_records_persisted(tmp_path, tiny_models):
    from fastapi.testclient import TestClient
    from sqlalchemy import select

    from backend.app.config import Settings
    from backend.app.main import create_app
    from backend.app.models import DatasetRecord, ModelRecord

    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "dataset_report.json").write_text(json.dumps([{"name": "DS", "task": "classification", "source": "s", "license": "l", "num_samples": 5}]))
    s = Settings(database_url=f"sqlite:///{tmp_path}/r.db", storage_dir=tmp_path / "st", models_dir=tiny_models, reports_dir=reports)
    with TestClient(create_app(s)) as c, c.app.state.sessionmaker() as db:
        assert {m.task for m in db.scalars(select(ModelRecord))} == {"classification", "segmentation"}
        assert db.scalar(select(DatasetRecord)).num_samples == 5
