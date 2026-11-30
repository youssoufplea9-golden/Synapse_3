from datetime import datetime

from pydantic import BaseModel


class AnalysisSummary(BaseModel):
    id: str
    created_at: datetime
    filename: str
    file_format: str
    status: str
    label: str | None = None
    confidence: float | None = None
    tumor_detected: bool | None = None


class AnalysisDetail(BaseModel):
    id: str
    created_at: datetime
    expires_at: datetime | None
    filename: str
    file_format: str
    file_size: int
    status: str
    classification: dict | None
    segmentation: dict | None
    warnings: list[str]
    models_used: list[str]
    slice_index: int | None
    inference_ms: int | None
    error: str | None
    images: dict[str, str]
    report_url: str


class AnalysisList(BaseModel):
    items: list[AnalysisSummary]
    total: int
    limit: int
    offset: int


class ModelInfo(BaseModel):
    task: str
    available: bool
    name: str | None = None
    path: str | None = None
    sha256: str | None = None
    device: str | None = None
    meta: dict | None = None
    error: str | None = None


class Health(BaseModel):
    status: str
    database: str
    models: dict[str, bool]
    device: str
    version: str


class Stats(BaseModel):
    total_analyses: int
    last_7_days: int
    tumor_detected: int
    avg_inference_ms: float | None
    by_label: dict[str, int]
    models_available: dict[str, bool]
