import cv2
import numpy as np
import pytest

from ml.preprocessing.io import MRIValidationError, detect_format, load_mri, validate_header
from ml.preprocessing.splits import build_classification_splits, patient_split
from ml.preprocessing.transforms import foreground_slice_index, minmax_slice, resize_2d, zscore_volume
from tests.helpers import dicom_bytes, nifti_bytes, phantom, png_bytes


def test_formats_detected():
    assert [detect_format(n) for n in ("a.JPG", "a.png", "a.dcm", "a.nii", "a.nii.gz")] == ["jpeg", "png", "dicom", "nifti", "nifti"]
    with pytest.raises(MRIValidationError):
        detect_format("a.bmp")


def test_header_validation():
    assert validate_header("a.png", png_bytes()) == "png"
    with pytest.raises(MRIValidationError):
        validate_header("a.jpg", png_bytes())  # PNG bytes with a JPG name


@pytest.mark.parametrize("kind", ["png", "jpg", "nii", "nii.gz", "dcm"])
def test_load_each_format(tmp_path, kind):
    data = {"png": lambda: png_bytes(), "jpg": lambda: png_bytes(ext=".jpg"),
            "nii": lambda: nifti_bytes(tmp_path, gz=False), "nii.gz": lambda: nifti_bytes(tmp_path),
            "dcm": lambda: dicom_bytes(tmp_path)}[kind]()
    p = tmp_path / f"x.{kind}"
    p.write_bytes(data)
    m = load_mri(p)
    assert m.volume.ndim == 3 and m.volume.dtype == np.float32 and np.isfinite(m.volume).all()
    assert m.is_volume == kind.startswith("nii")


def test_nifti_orientation_is_deterministic(tmp_path):
    p = tmp_path / "v.nii.gz"
    p.write_bytes(nifti_bytes(tmp_path, depth=6, size=48))
    a, b = load_mri(p).volume, load_mri(p).volume
    assert a.shape == (48, 48, 6) and np.array_equal(a, b)


def test_too_small_image_rejected(tmp_path):
    p = tmp_path / "s.png"
    cv2.imwrite(str(p), np.full((8, 8), 100, np.uint8))
    with pytest.raises(MRIValidationError):
        load_mri(p)


def test_zscore_keeps_background_zero_and_normalises_brain():
    v = np.stack([phantom(64, seed=s) for s in range(3)], -1)
    z = zscore_volume(v)
    assert (z[v == 0] == 0).all()
    nz = z[v != 0]
    assert abs(nz.mean()) < 0.05 and abs(nz.std() - 1) < 0.1 and z.max() <= 5


def test_minmax_resize_and_slice_choice():
    s = minmax_slice(phantom(80))
    assert s.min() >= 0 and s.max() <= 1
    assert resize_2d(s, 32).shape == (32, 32)
    vol = np.zeros((20, 20, 5), np.float32)
    vol[:, :, 3] = 1
    vol[:2, :2, 1] = 1
    assert foreground_slice_index(vol) == 3


def test_patient_split_is_disjoint_and_reproducible():
    ids = [f"p{i}" for i in range(40)]
    a, b = patient_split(ids, seed=1), patient_split(ids, seed=1)
    assert a == b and patient_split(ids, seed=2) != a
    sets = [set(a[k]) for k in ("train", "val", "test")]
    assert sum(len(s) for s in sets) == 40 and not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])


def test_classification_split_removes_duplicates_and_leaks(tmp_path):
    root = tmp_path / "ds"
    for split, n in (("Training", 12), ("Testing", 4)):
        for c in ("glioma", "notumor"):
            d = root / split / c
            d.mkdir(parents=True)
            for i in range(n):
                cv2.imwrite(str(d / f"{i}.png"), phantom(40, seed=hash((split, c, i)) % 1000).astype(np.uint8))
    # a training file identical to a test file, and a duplicate inside training
    (root / "Training/glioma/leak.png").write_bytes((root / "Testing/glioma/0.png").read_bytes())
    (root / "Training/notumor/dup.png").write_bytes((root / "Training/notumor/1.png").read_bytes())
    s = build_classification_splits(root, seed=0, val_frac=0.25)
    assert s["stats"]["removed_train_files_duplicated_in_test"] >= 1 and s["stats"]["removed_duplicates_within_train"] >= 1
    paths = [{p for p, _ in s[k]} for k in ("train", "val", "test")]
    assert not (paths[0] & paths[1] or paths[0] & paths[2] or paths[1] & paths[2])
    assert "Training/glioma/leak.png" not in paths[0] | paths[1]
