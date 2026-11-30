from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ml.evaluation.visualize_segmentation import (
    SliceMetrics,
    _error_map,
    _display_patient_slice,
    _prepare_patient_data,
    _save_slice_comparison,
    choose_slice_examples,
    confusion_counts,
    dice_from_counts,
    patient_id_from_file,
    rank_patients,
    validate_patient_files,
)


def test_patient_id_and_dice_match_evaluator_conventions():
    assert patient_id_from_file(Path("BRATS_042_017.npz")) == "BRATS_042"
    assert dice_from_counts(8, 2, 2) == pytest.approx(0.8)
    assert dice_from_counts(0, 0, 0) == 0.0


def test_patient_groups_are_deterministic_and_mean_ranked():
    scores = {
        "P05": 0.5,
        "P04": 0.6,
        "P03": 0.7,
        "P02": 0.8,
        "P01": 0.9,
        "P06": 0.99,
    }

    groups = rank_patients(scores, mean_dice=0.705)

    assert groups["best"] == ["P06", "P01", "P02", "P03", "P04"]
    assert groups["worst"] == ["P05", "P04", "P03", "P02", "P01"]
    assert groups["average"][:2] == ["P03", "P02"]


def test_patient_split_validation_rejects_leakage_and_unlisted_files(tmp_path):
    files = [tmp_path / "BRATS_001_005.npz", tmp_path / "BRATS_002_006.npz"]
    splits = {"train": ["BRATS_003"], "val": ["BRATS_004"], "test": ["BRATS_001", "BRATS_002"]}
    assert validate_patient_files(files, splits) == ["BRATS_001", "BRATS_002"]

    leaking = dict(splits, train=["BRATS_001"])
    with pytest.raises(ValueError, match="Patient leakage"):
        validate_patient_files(files, leaking)

    missing = dict(splits, test=["BRATS_001"])
    with pytest.raises(ValueError, match="does not match"):
        validate_patient_files(files, missing)


def test_confusion_counts_and_error_map_use_tp_fp_fn_colors():
    ground_truth = np.array([[1, 1], [0, 0]], dtype=bool)
    prediction = np.array([[1, 0], [1, 0]], dtype=bool)

    assert confusion_counts(ground_truth, prediction) == (1, 1, 1)
    np.testing.assert_array_equal(_error_map(ground_truth, prediction), [[1, 3], [2, 0]])


def test_slice_categories_choose_area_shape_quality_and_error_examples():
    records = [
        SliceMetrics("P1_001.npz", "P1", 1, 30, 2, 5, 35, 32, 4.0),
        SliceMetrics("P2_002.npz", "P2", 2, 2, 0, 1, 3, 2, 2.0),
        SliceMetrics("P3_003.npz", "P3", 3, 9, 8, 16, 25, 17, 7.0),
    ]

    examples = choose_slice_examples(records)

    assert examples["largest_tumor"].filename == "P1_001.npz"
    assert examples["smallest_tumor"].filename == "P2_002.npz"
    assert examples["most_irregular_boundary"].filename == "P3_003.npz"
    assert examples["best_slice_dice"].filename == "P1_001.npz"
    assert examples["largest_segmentation_error"].filename == "P3_003.npz"


def test_slice_comparison_is_saved_as_readable_labeled_png(tmp_path):
    image = np.zeros((8, 8), dtype=np.float32)
    ground_truth = np.zeros((8, 8), dtype=bool)
    prediction = np.zeros_like(ground_truth)
    ground_truth[2:5, 2:5] = True
    prediction[3:6, 3:6] = True
    record = SliceMetrics("P1_001.npz", "P1", 1, 4, 5, 5, 9, 9, 2.0)
    destination = tmp_path / "comparison.png"

    _save_slice_comparison(destination, image, ground_truth, prediction, record, 0.5)

    with Image.open(destination) as result:
        result.verify()
    with Image.open(destination) as result:
        assert result.size == (1008, 788)


@pytest.mark.parametrize(
    ("modality", "in_channels", "modalities", "expected_channels"),
    [
        ("FLAIR", 1, ["FLAIR"], 1),
        ("FLAIR", 3, ["FLAIR"], 3),
        ("ALL", 4, ["FLAIR", "T1w", "T1gd", "T2w"], 4),
    ],
)
def test_full_volume_preprocessing_supports_checkpoint_channel_counts(
    modality, in_channels, modalities, expected_channels
):
    rng = np.random.default_rng(42)
    image = np.zeros((48, 48, 5, 4), dtype=np.float32)
    image[4:44, 4:44, :, :] = rng.normal(size=(40, 40, 5, 4))
    labels = np.zeros((48, 48, 5), dtype=np.uint8)
    labels[20:27, 20:27, 2] = 1

    inputs, foreground, ground_truth, raw_volumes, channel_names = _prepare_patient_data(
        image, labels, modality, in_channels, modalities, 32
    )
    display_images, _ = _display_patient_slice(
        raw_volumes, channel_names, modality, in_channels, 0, 32
    )

    assert inputs.shape == (5, expected_channels, 32, 32)
    assert foreground.shape == ground_truth.shape == (5, 32, 32)
    assert set(display_images) == (
        {"FLAIR", "T1w", "T1gd", "T2w"} if in_channels == 4 else
        {"FLAIR z-1", "FLAIR center", "FLAIR z+1"} if in_channels == 3 else
        {"FLAIR"}
    )
    assert np.isfinite(inputs).all()
    if in_channels == 3:
        np.testing.assert_array_equal(inputs[0, 0], inputs[0, 1])
        np.testing.assert_array_equal(inputs[-1, 1], inputs[-1, 2])


def test_full_volume_preprocessing_rejects_mismatched_all_modality_checkpoint():
    image = np.ones((48, 48, 5, 4), dtype=np.float32)
    labels = np.zeros((48, 48, 5), dtype=np.uint8)

    with pytest.raises(ValueError, match="modality='ALL'"):
        _prepare_patient_data(image, labels, "FLAIR", 4, ["FLAIR", "T1w", "T1gd", "T2w"], 32)
