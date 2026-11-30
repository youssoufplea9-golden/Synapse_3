from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SYNAPSE_", env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./data/synapse.db"
    storage_dir: Path = Path("data/storage")
    models_dir: Path = Path("models")
    reports_dir: Path = Path("reports")
    max_upload_mb: int = 200
    retention_days: int = 30  # 0 disables automatic deletion
    cors_origins: str = "http://localhost:5173,http://localhost:8080"
    device: str = "auto"  # auto | cpu | cuda


@lru_cache
def get_settings() -> Settings:
    return Settings()
