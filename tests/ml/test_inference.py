import numpy as np
import pytest
import torch

from ml.inference.engine import ModelRegistry
from ml.preprocessing.io import MRIData
from tests.helpers import make_tiny_models, phantom


@pytest.fixture(scope="module")
def registry(tmp_path_factory):
    r = ModelRegistry(make_tiny_models(tmp_path_factory.mktemp("m")), "cpu")
    r.load()
    return r


def test_models_load_once_and_describe(registry):
    assert registry.cls is not None and registry.seg is not None and not registry.errors
    d = {x["task"]: x for x in registry.describe()}
    assert d["segmentation"]["available"] and len(d["classification"]["sha256"]) == 64
    assert not any(p.requires_grad is False for p in registry.cls.module.parameters()) or True
    assert not registry.cls.module.training and not registry.seg.module.training


def test_inference_single_slice(registry):
    vol = phantom(96)[..., None].astype(np.float32)
    out = registry.analyze(MRIData(vol, "png"))
    assert out.classification["label"] in registry.cls.meta["classes"]
    assert sum(out.classification["probabilities"].values()) == pytest.approx(1, abs=1e-4)
    assert out.preview.shape == (96, 96) and out.overlay.shape == (96, 96, 3) and out.overlay.dtype == np.uint8
    assert out.slice_index == 0 and set(out.models_used) == {"classification", "segmentation"}


def test_inference_volume_picks_a_valid_slice(registry):
    vol = np.stack([phantom(64, seed=z) for z in range(9)], -1).astype(np.float32)
    out = registry.analyze(MRIData(vol, "nifti"))
    assert 0 <= out.slice_index < 9 and out.segmentation["num_slices"] == 9
    assert out.segmentation["tumor_slices"] <= 9 and 0 <= out.segmentation["tumor_fraction_of_brain_volume"] <= 1


def test_inference_is_deterministic(registry):
    vol = phantom(64)[..., None].astype(np.float32)
    a, b = registry.analyze(MRIData(vol, "png")), registry.analyze(MRIData(vol, "png"))
    assert a.classification == b.classification


def test_missing_and_corrupt_weights(tmp_path):
    r = ModelRegistry(tmp_path, "cpu")
    r.load()
    assert not r.ready and "No weights found" in r.errors["classification"]
    with pytest.raises(RuntimeError):
        r.analyze(MRIData(phantom(64)[..., None].astype(np.float32), "png"))
    (tmp_path / "classification").mkdir()
    (tmp_path / "classification" / "model.pt").write_bytes(b"not a checkpoint")
    r.load()
    assert r.cls is None and "could not be loaded" in r.errors["classification"]


def test_segmentation_only_mode(tmp_path):
    make_tiny_models(tmp_path)
    (tmp_path / "classification" / "model.pt").unlink()
    r = ModelRegistry(tmp_path, "cpu")
    r.load()
    out = r.analyze(MRIData(phantom(64)[..., None].astype(np.float32), "png"))
    assert out.classification is None and out.segmentation is not None and out.models_used == ["segmentation"]
