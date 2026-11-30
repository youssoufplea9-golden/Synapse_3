import pytest
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app
from tests.helpers import make_tiny_models


@pytest.fixture(scope="session")
def tiny_models(tmp_path_factory):
    return make_tiny_models(tmp_path_factory.mktemp("models"))


def _client(tmp_path, models_dir, **kw):
    s = Settings(database_url=f"sqlite:///{tmp_path}/test.db", storage_dir=tmp_path / "storage", models_dir=models_dir,
                 reports_dir=tmp_path / "reports", **kw)
    with TestClient(create_app(s)) as c:
        yield c


@pytest.fixture
def client(tmp_path, tiny_models):
    yield from _client(tmp_path, tiny_models)


@pytest.fixture
def small_limit_client(tmp_path, tiny_models):
    yield from _client(tmp_path, tiny_models, max_upload_mb=1)


@pytest.fixture
def no_model_client(tmp_path):
    yield from _client(tmp_path, tmp_path / "empty_models")
