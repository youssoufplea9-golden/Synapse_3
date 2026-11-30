"""Visualize test-set predictions and patient-level segmentation errors."""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")

import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from PIL import Image
from torch.utils.data import DataLoader

import nibabel as nib

from ml.evaluation.evaluate_segmentation import apply_postprocessing
from ml.preprocessing.datasets import SegSliceDataset
from ml.preprocessing.io import to_axial
from ml.preprocessing.transforms import resize_2d, zscore_volume
from ml.segmentation.model import build_unet
from ml.training.common import get_device

log = logging.getLogger("synapse.segmentation_visualization")
CHANNELS = {"FLAIR": 0, "T1w": 1, "T1gd": 2, "T2w": 3}
ALL_MODALITIES = ("FLAIR", "T1w", "T1gd", "T2w")


@dataclass(frozen=True)
class SliceMetrics:
    filename: str
    patient_id: str
    slice_index: int
    tp: int
    fp: int
    fn: int
    gt_pixels: int
    predicted_pixels: int
    irregularity: float

    @property
    def dice(self) -> float:
        return dice_from_counts(self.tp, self.fp, self.fn)

    @property
    def error_pixels(self) -> int:
        return self.fp + self.fn


def patient_id_from_file(path: Path) -> str:
    try:
        patient_id, slice_id = path.stem.rsplit("_", 1)
        int(slice_id)
    except ValueError as exc:
        raise ValueError(f"Unexpected cached-slice filename: {path.name}") from exc
    return patient_id


def dice_from_counts(tp: int, fp: int, fn: int) -> float:
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def confusion_counts(ground_truth: np.ndarray, prediction: np.ndarray) -> tuple[int, int, int]:
    gt = np.asarray(ground_truth, dtype=bool)
    pred = np.asarray(prediction, dtype=bool)
    if gt.shape != pred.shape:
        raise ValueError(f"Mask shape mismatch: ground truth {gt.shape}, prediction {pred.shape}")
    return int(np.count_nonzero(gt & pred)), int(np.count_nonzero(~gt & pred)), int(np.count_nonzero(gt & ~pred))


def rank_patients(patient_dice: dict[str, float], mean_dice: float, count: int = 5) -> dict[str, list[str]]:
    if len(patient_dice) < count:
        raise ValueError(f"Need at least {count} test patients; found {len(patient_dice)}")
    ordered = sorted(patient_dice.items())
    return {
        "best": [pid for pid, _ in sorted(ordered, key=lambda item: (-item[1], item[0]))[:count]],
        "worst": [pid for pid, _ in sorted(ordered, key=lambda item: (item[1], item[0]))[:count]],
        "average": [pid for pid, score in sorted(ordered, key=lambda item: (abs(item[1] - mean_dice), item[0]))[:count]],
    }


def validate_patient_files(files: list[Path], split_patients: dict[str, list[str]]) -> list[str]:
    sets = {split: set(ids) for split, ids in split_patients.items()}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sets[left] & sets[right]
        if overlap:
            raise ValueError(f"Patient leakage between {left} and {right}: {sorted(overlap)[:5]}")
    actual = {patient_id_from_file(path) for path in files}
    expected_test = sets["test"]
    if actual != expected_test:
        raise ValueError(
            "The cached test directory does not match splits.json "
            f"(missing={sorted(expected_test - actual)[:5]}, unexpected={sorted(actual - expected_test)[:5]})."
        )
    return list(dict.fromkeys(patient_id_from_file(path) for path in files))


def slice_irregularity(mask: np.ndarray) -> float:
    area = int(np.count_nonzero(mask))
    if area < 20:
        return 0.0
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(contour, True) for contour in contours)
    return float(perimeter * perimeter / (4.0 * math.pi * area))


def choose_slice_examples(records: list[SliceMetrics]) -> dict[str, SliceMetrics]:
    positive = [record for record in records if record.gt_pixels > 0]
    if not positive:
        raise ValueError("No tumour-positive slices were found in the test split.")
    eligible_irregular = [record for record in positive if record.gt_pixels >= 20]
    irregular_pool = eligible_irregular or positive
    return {
        "largest_tumor": min(positive, key=lambda record: (-record.gt_pixels, record.filename)),
        "smallest_tumor": min(positive, key=lambda record: (record.gt_pixels, record.filename)),
        "most_irregular_boundary": min(
            irregular_pool, key=lambda record: (-record.irregularity, record.filename)
        ),
        "best_slice_dice": min(positive, key=lambda record: (-record.dice, record.filename)),
        "largest_segmentation_error": min(
            positive, key=lambda record: (-record.error_pixels, record.filename)
        ),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_snapshot(paths: list[Path]) -> dict[str, str]:
    return {str(path.resolve()): sha256_file(path) for path in paths}


def _read_split(data_root: Path) -> dict:
    path = data_root / "splits.json"
    if not path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {path}")
    info = json.loads(path.read_text(encoding="utf-8"))
    if "patients" not in info or not all(k in info["patients"] for k in ("train", "val", "test")):
        raise ValueError(f"Invalid patient split manifest: {path}")
    return info


def _prepare_patient_data(
    image_data: np.ndarray,
    label_data: np.ndarray,
    modality: str,
    in_channels: int,
    modalities: list[str] | tuple[str, ...] | None,
    image_size: int,
):
    if image_data.ndim != 4 or image_data.shape[3] < 4:
        raise ValueError(f"Expected a four-modality NIfTI, got shape {image_data.shape}")
    if not np.isfinite(image_data).all():
        raise ValueError("Non-finite intensity in original NIfTI volume")
    if image_size <= 0:
        raise ValueError(f"Invalid model image size: {image_size}")

    gt_volume = to_axial(np.asarray(label_data) > 0)
    if gt_volume.ndim != 3:
        raise ValueError(f"Expected a 3D segmentation label, got shape {gt_volume.shape}")

    if in_channels == 4:
        if modality != "ALL":
            raise ValueError(f"A four-channel checkpoint must declare modality='ALL', found {modality!r}")
        channel_names = tuple(modalities or ALL_MODALITIES)
        if len(channel_names) != 4 or set(channel_names) != set(ALL_MODALITIES):
            raise ValueError(f"Unsupported four-channel modality order: {channel_names}")
    elif in_channels in (1, 3):
        if modality not in CHANNELS:
            raise ValueError(f"A {in_channels}-channel checkpoint needs a single modality, found {modality!r}")
        channel_names = (modality,)
    else:
        raise ValueError(f"Unsupported checkpoint in_channels={in_channels}; expected 1, 3, or 4")

    raw_volumes = {
        name: to_axial(image_data[..., CHANNELS[name]].astype(np.float32))
        for name in channel_names
    }
    if any(volume.shape != gt_volume.shape for volume in raw_volumes.values()):
        raise ValueError("MRI and label volumes have different axial dimensions")
    normalized_volumes = {name: zscore_volume(volume) for name, volume in raw_volumes.items()}
    depth = gt_volume.shape[2]

    if in_channels == 4:
        input_slices = np.stack(
            [
                np.stack(
                    [resize_2d(normalized_volumes[name][..., index], image_size) for name in channel_names],
                    axis=0,
                )
                for index in range(depth)
            ]
        )
        foreground_slices = np.any(input_slices != 0, axis=1)
    elif in_channels == 3:
        normalized = normalized_volumes[modality]
        resized = np.stack([resize_2d(normalized[..., index], image_size) for index in range(depth)])
        input_slices = np.stack(
            [
                resized[[max(0, index - 1), index, min(depth - 1, index + 1)]]
                for index in range(depth)
            ]
        )
        raw = raw_volumes[modality]
        foreground_slices = np.stack(
            [resize_2d(raw[..., index], image_size) != 0 for index in range(depth)]
        )
    else:
        normalized = normalized_volumes[modality]
        input_slices = np.stack(
            [resize_2d(normalized[..., index], image_size) for index in range(depth)]
        )[:, None]
        raw = raw_volumes[modality]
        foreground_slices = np.stack(
            [resize_2d(raw[..., index], image_size) != 0 for index in range(depth)]
        )

    gt_slices = np.stack(
        [resize_2d(gt_volume[..., index].astype(np.uint8), image_size, nearest=True) > 0 for index in range(depth)]
    )
    return input_slices.astype(np.float32), foreground_slices, gt_slices, raw_volumes, channel_names


def _load_patient_data(raw_root: Path, patient_id: str, modality: str, in_channels: int,
                      modalities: list[str] | tuple[str, ...] | None, image_size: int):
    image_path = raw_root / "imagesTr" / f"{patient_id}.nii.gz"
    label_path = raw_root / "labelsTr" / f"{patient_id}.nii.gz"
    for path in (image_path, label_path):
        if not path.is_file():
            raise FileNotFoundError(f"Test-set NIfTI file not found: {path}")
    image_nii = nib.as_closest_canonical(nib.load(str(image_path)))
    label_nii = nib.as_closest_canonical(nib.load(str(label_path)))
    return _prepare_patient_data(
        np.asarray(image_nii.dataobj).astype(np.float32),
        np.asarray(label_nii.dataobj),
        modality,
        in_channels,
        modalities,
        image_size,
    )


def _display_patient_slice(raw_volumes: dict[str, np.ndarray], channel_names: tuple[str, ...],
                           modality: str, in_channels: int, slice_index: int, image_size: int):
    if in_channels == 4:
        images = {
            name: resize_2d(raw_volumes[name][..., slice_index], image_size)
            for name in channel_names
        }
        return images, images["FLAIR"]
    volume = raw_volumes[modality]
    if in_channels == 3:
        depth = volume.shape[2]
        indices = (max(0, slice_index - 1), slice_index, min(depth - 1, slice_index + 1))
        titles = (f"{modality} z-1", f"{modality} center", f"{modality} z+1")
        images = {
            title: resize_2d(volume[..., index], image_size)
            for title, index in zip(titles, indices)
        }
    else:
        images = {modality: resize_2d(volume[..., slice_index], image_size)}
    return images, resize_2d(volume[..., slice_index], image_size)


def _infer_volume(model: torch.nn.Module, inputs: np.ndarray, foreground: np.ndarray,
                  device: torch.device, batch_size: int, threshold: float, min_3d_voxels: int):
    probabilities = np.empty(foreground.shape, dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(inputs), batch_size):
            batch = torch.from_numpy(inputs[start:start + batch_size]).to(
                device, non_blocking=device.type == "cuda"
            )
            logits = model(batch).float()
            if not torch.isfinite(logits).all():
                raise RuntimeError(f"Non-finite model logits in volume batch starting at slice {start}")
            probabilities[start:start + len(batch)] = torch.sigmoid(logits)[:, 0].cpu().numpy()
    probabilities *= foreground
    return apply_postprocessing(probabilities, threshold, min_3d_voxels)


def _records_for_patient(patient_id: str, ground_truth: np.ndarray, prediction: np.ndarray):
    records = []
    for slice_index, (gt, pred) in enumerate(zip(ground_truth, prediction)):
        tp, fp, fn = confusion_counts(gt, pred)
        records.append(
            SliceMetrics(
                filename=f"{patient_id}_{slice_index:03d}.npz",
                patient_id=patient_id,
                slice_index=slice_index,
                tp=tp,
                fp=fp,
                fn=fn,
                gt_pixels=int(np.count_nonzero(gt)),
                predicted_pixels=int(np.count_nonzero(pred)),
                irregularity=slice_irregularity(gt),
            )
        )
    return records


def _full_volume_metrics(records: list[SliceMetrics], image_size: int):
    counts: dict[str, list[int]] = {}
    for record in records:
        patient = counts.setdefault(record.patient_id, [0, 0, 0])
        patient[0] += record.tp
        patient[1] += record.fp
        patient[2] += record.fn
    tp = sum(values[0] for values in counts.values())
    fp = sum(values[1] for values in counts.values())
    fn = sum(values[2] for values in counts.values())
    total_pixels = len(records) * image_size * image_size
    dice_by_patient = {pid: dice_from_counts(*values) for pid, values in counts.items()}
    values = list(dice_by_patient.values())
    return {
        "test_patients": len(counts),
        "test_slices": len(records),
        "dice": dice_from_counts(tp, fp, fn),
        "iou": float(tp / max(tp + fp + fn, 1)),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float((total_pixels - tp - fp - fn) / max(total_pixels - tp - fn, 1)),
        "per_patient_dice": {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "median": float(np.median(values)),
            "by_patient": dice_by_patient,
            "values": values,
        },
        "errors": {
            "true_positive_pixels": tp,
            "false_positive_pixels": fp,
            "false_negative_pixels": fn,
            "slices_with_false_positives": sum(record.fp > 0 for record in records),
            "slices_with_false_negatives": sum(record.fn > 0 for record in records),
        },
    }


def _validate_full_volume_reference(reference: dict, actual: dict, checkpoint: dict):
    if reference.get("evaluation_mode") != "full_volume":
        log.warning("Reference metrics are not a full-volume report; current predictions will be reported independently.")
        return
    ref_model = reference.get("model", {})
    ck_model = {
        "epoch": checkpoint.get("epoch"),
        "modality": checkpoint.get("modality"),
        "in_channels": int(checkpoint.get("config", {}).get("in_channels", 1)),
        "threshold": float(checkpoint.get("threshold", 0.5)),
        "min_3d_voxels": int(checkpoint.get("min_3d_voxels", 0)),
    }
    for key, value in ck_model.items():
        if key in ref_model and ref_model[key] != value:
            raise ValueError(f"Checkpoint {key}={value!r} does not match reference report {ref_model[key]!r}")
    for key in ("test_patients", "test_slices"):
        if reference.get(key) != actual[key]:
            raise ValueError(f"Reference report {key}={reference.get(key)}; current inference gives {actual[key]}")
    for key in ("dice", "iou", "sensitivity", "specificity"):
        if key in reference and not math.isclose(
            float(reference[key]), float(actual[key]), rel_tol=0.0, abs_tol=1e-5
        ):
            raise ValueError(f"Reference report {key} does not match current inference: {reference[key]} vs {actual[key]}")
    reference_patients = reference.get("per_patient_dice", {}).get("by_patient")
    actual_patients = actual["per_patient_dice"]["by_patient"]
    if isinstance(reference_patients, dict):
        if set(reference_patients) != set(actual_patients):
            raise ValueError("Patient IDs in per-patient metrics do not match the current test split.")
        for patient, observed in actual_patients.items():
            if not math.isclose(float(reference_patients[patient]), observed, rel_tol=0.0, abs_tol=1e-5):
                raise ValueError(f"Reference Dice for {patient} does not match current inference.")


def _display_bounds(image: np.ndarray) -> tuple[float, float]:
    foreground = image[image != 0]
    if foreground.size == 0:
        return 0.0, 1.0
    low, high = np.percentile(foreground, [1.0, 99.5])
    if high <= low:
        high = low + 1.0
    return float(low), float(high)


def _base_rgb(image: np.ndarray) -> np.ndarray:
    low, high = _display_bounds(image)
    gray = np.clip((image - low) / (high - low), 0.0, 1.0)
    gray[image == 0] = 0.0
    rgb = np.repeat((gray * 255).astype(np.uint8)[..., None], 3, axis=2)
    return rgb


def _overlay_rgb(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    base = _base_rgb(image).astype(np.float32)
    selected = np.asarray(mask, dtype=bool)
    tint = np.asarray(color, dtype=np.float32)
    base[selected] = 0.55 * base[selected] + 0.45 * tint
    return np.clip(base, 0, 255).astype(np.uint8)


def _error_map(ground_truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    gt = np.asarray(ground_truth, dtype=bool)
    pred = np.asarray(prediction, dtype=bool)
    result = np.zeros(gt.shape, dtype=np.uint8)
    result[gt & pred] = 1
    result[~gt & pred] = 2
    result[gt & ~pred] = 3
    return result


def _save_overlay(path: Path, image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_overlay_rgb(image, mask, color)).save(path, format="PNG")


def _save_slice_comparison(
    path: Path,
    image: np.ndarray,
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    record: SliceMetrics,
    threshold: float,
) -> None:
    gt = np.asarray(ground_truth, dtype=bool)
    pred = np.asarray(prediction, dtype=bool)
    gt_rgb = np.zeros((*gt.shape, 3), dtype=np.uint8)
    pred_rgb = np.zeros((*pred.shape, 3), dtype=np.uint8)
    error_rgb = np.zeros((*gt.shape, 3), dtype=np.uint8)
    gt_rgb[gt] = (0, 210, 80)
    pred_rgb[pred] = (255, 159, 10)
    errors = _error_map(gt, pred)
    error_rgb[errors == 1] = (0, 210, 80)
    error_rgb[errors == 2] = (255, 55, 55)
    error_rgb[errors == 3] = (45, 130, 255)
    panels = [
        ("Original FLAIR", _base_rgb(image)),
        ("Ground truth mask", gt_rgb),
        (f"Prediction ({threshold:.2f})", pred_rgb),
        ("Ground truth overlay (cyan)", _overlay_rgb(image, gt, (0, 220, 255))),
        ("Prediction overlay (magenta)", _overlay_rgb(image, pred, (255, 0, 220))),
        ("TP green | FP red | FN blue", error_rgb),
    ]
    panel_size, margin, gap, label_height = 320, 12, 12, 26
    header_height, footer_height = 38, 34
    canvas_width = margin * 2 + panel_size * 3 + gap * 2
    canvas_height = header_height + (panel_size + label_height) * 2 + gap + footer_height + margin
    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    from PIL import ImageDraw, ImageFont

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text(
        (margin, 8),
        f"{record.patient_id} | slice {record.slice_index} | slice Dice {record.dice:.4f}",
        fill="black",
        font=font,
    )
    for index, (label, array) in enumerate(panels):
        row, column = divmod(index, 3)
        x = margin + column * (panel_size + gap)
        y = header_height + row * (panel_size + label_height + gap)
        draw.text((x, y), label, fill="black", font=font)
        resampling = Image.Resampling.BILINEAR if index in (0, 3, 4) else Image.Resampling.NEAREST
        panel = Image.fromarray(array).resize((panel_size, panel_size), resampling)
        canvas.paste(panel, (x, y + label_height))
    draw.text(
        (margin, canvas_height - footer_height),
        f"TP {record.tp:,} | FP {record.fp:,} | FN {record.fn:,} | "
        f"GT {record.gt_pixels:,} px | prediction {record.predicted_pixels:,} px",
        fill="black",
        font=font,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="PNG")


def _save_comparison(
    path: Path,
    image: np.ndarray,
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    record: SliceMetrics,
    threshold: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    gt = np.asarray(ground_truth, dtype=bool)
    pred = np.asarray(prediction, dtype=bool)
    low, high = _display_bounds(image)
    error_colors = ["#000000", "#00d250", "#ff3737", "#2d82ff"]
    error_cmap = ListedColormap(error_colors)
    error_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], error_cmap.N)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
    fig.suptitle(
        f"{record.patient_id} | slice {record.slice_index} | "
        f"patient-independent test set | slice Dice {record.dice:.4f}",
        fontsize=13,
    )
    axes[0, 0].imshow(image, cmap="gray", vmin=low, vmax=high)
    axes[0, 0].set_title("Original FLAIR (resized for display)")
    axes[0, 1].imshow(gt, cmap=ListedColormap(["black", "#00d250"]), vmin=0, vmax=1)
    axes[0, 1].set_title("Ground-truth mask")
    axes[0, 2].imshow(pred, cmap=ListedColormap(["black", "#ff9f0a"]), vmin=0, vmax=1)
    axes[0, 2].set_title(f"Prediction (threshold {threshold:g})")
    axes[1, 0].imshow(_overlay_rgb(image, gt, (0, 220, 255)))
    axes[1, 0].set_title("Ground truth overlay (cyan)")
    axes[1, 1].imshow(_overlay_rgb(image, pred, (255, 0, 220)))
    axes[1, 1].set_title("Prediction overlay (magenta)")
    axes[1, 2].imshow(_error_map(gt, pred), cmap=error_cmap, norm=error_norm)
    axes[1, 2].set_title(
        f"TP green | FP red | FN blue\nTP {record.tp:,} | FP {record.fp:,} | FN {record.fn:,}",
        fontsize=10,
    )
    for axis in axes.flat:
        axis.axis("off")
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)


def _save_full_volume_comparison(
    path: Path,
    input_images: dict[str, np.ndarray],
    base_image: np.ndarray,
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    record: SliceMetrics,
    threshold: float,
    modality: str,
    in_channels: int,
) -> None:
    gt = np.asarray(ground_truth, dtype=bool)
    pred = np.asarray(prediction, dtype=bool)
    panels = [(name, image, "gray") for name, image in input_images.items()]
    panels.extend(
        [
            ("Ground-truth mask", gt, "gt"),
            (f"Prediction (threshold {threshold:g})", pred, "pred"),
            ("Ground truth overlay (cyan)", _overlay_rgb(base_image, gt, (0, 220, 255)), "rgb"),
            ("Prediction overlay (magenta)", _overlay_rgb(base_image, pred, (255, 0, 220)), "rgb"),
            ("TP green | FP red | FN blue", _error_map(gt, pred), "error"),
        ]
    )
    rows = math.ceil(len(panels) / 3)
    fig, axes = plt.subplots(rows, 3, figsize=(12, 4 * rows), squeeze=False, constrained_layout=True)
    fig.suptitle(
        f"{record.patient_id} | slice {record.slice_index} | test set | "
        f"{modality}, {in_channels} channels | slice Dice {record.dice:.4f}",
        fontsize=13,
    )
    error_cmap = ListedColormap(["#000000", "#00d250", "#ff3737", "#2d82ff"])
    error_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], error_cmap.N)
    for axis, (title, image, kind) in zip(axes.flat, panels):
        if kind == "rgb":
            axis.imshow(image)
        elif kind == "gt":
            axis.imshow(image, cmap=ListedColormap(["black", "#00d250"]), vmin=0, vmax=1)
        elif kind == "pred":
            axis.imshow(image, cmap=ListedColormap(["black", "#ff9f0a"]), vmin=0, vmax=1)
        elif kind == "error":
            axis.imshow(image, cmap=error_cmap, norm=error_norm)
            title += f"\nTP {record.tp:,} | FP {record.fp:,} | FN {record.fn:,}"
        else:
            low, high = _display_bounds(image)
            axis.imshow(image, cmap="gray", vmin=low, vmax=high)
        axis.set_title(title, fontsize=9)
        axis.axis("off")
    for axis in axes.flat[len(panels):]:
        axis.axis("off")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)


def _evaluate(
    model: torch.nn.Module,
    files: list[Path],
    device: torch.device,
    batch_size: int,
    workers: int,
    threshold: float,
) -> tuple[dict[str, tuple[int, int, int]], list[SliceMetrics], int]:
    loader = DataLoader(
        SegSliceDataset(files),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )
    patient_counts: dict[str, list[int]] = {}
    records: list[SliceMetrics] = []
    total_pixels = 0
    offset = 0
    with torch.inference_mode():
        for images, masks in loader:
            if not torch.isfinite(images).all() or not torch.isfinite(masks).all():
                raise ValueError(f"Non-finite input in test batch starting at {files[offset].name}")
            logits = model(images.to(device, non_blocking=device.type == "cuda")).float()
            if not torch.isfinite(logits).all():
                raise RuntimeError(f"Non-finite model logits in test batch starting at {files[offset].name}")
            predictions = (torch.sigmoid(logits) > threshold).cpu().numpy()[:, 0]
            ground_truths = (masks > 0.5).cpu().numpy()[:, 0]
            batch_files = files[offset:offset + len(images)]
            for filename, image_mask, prediction in zip(batch_files, ground_truths, predictions):
                patient_id = patient_id_from_file(filename)
                tp, fp, fn = confusion_counts(image_mask, prediction)
                counts = patient_counts.setdefault(patient_id, [0, 0, 0])
                counts[0] += tp
                counts[1] += fp
                counts[2] += fn
                total_pixels += int(image_mask.size)
                records.append(
                    SliceMetrics(
                        filename=filename.name,
                        patient_id=patient_id,
                        slice_index=int(filename.stem.rsplit("_", 1)[1]),
                        tp=tp,
                        fp=fp,
                        fn=fn,
                        gt_pixels=int(np.count_nonzero(image_mask)),
                        predicted_pixels=int(np.count_nonzero(prediction)),
                        irregularity=slice_irregularity(image_mask),
                    )
                )
            offset += len(images)
    if offset != len(files):
        raise RuntimeError(f"Inference processed {offset} of {len(files)} test slices")
    return {patient: tuple(values) for patient, values in patient_counts.items()}, records, total_pixels


def _metrics_from_counts(patient_counts: dict[str, tuple[int, int, int]], records: list[SliceMetrics], pixels: int):
    tp = sum(counts[0] for counts in patient_counts.values())
    fp = sum(counts[1] for counts in patient_counts.values())
    fn = sum(counts[2] for counts in patient_counts.values())
    tn = pixels - tp - fp - fn
    dice_values = {patient: dice_from_counts(*counts) for patient, counts in patient_counts.items()}
    metrics = {
        "test_patients": len(patient_counts),
        "test_slices": len(records),
        "dice": dice_from_counts(tp, fp, fn),
        "iou": float(tp / max(tp + fp + fn, 1)),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "per_patient_dice": {
            "mean": float(np.mean(list(dice_values.values()))),
            "std": float(np.std(list(dice_values.values()))),
            "median": float(np.median(list(dice_values.values()))),
        },
        "errors": {
            "true_positive_pixels": tp,
            "false_positive_pixels": fp,
            "false_negative_pixels": fn,
            "slices_with_false_positives": sum(record.fp > 0 for record in records),
            "slices_with_false_negatives": sum(record.fn > 0 for record in records),
        },
    }
    return metrics, dice_values


def _validate_reference_metrics(reference: dict, actual: dict, patient_order: list[str], dice_values: dict[str, float]):
    ref_model = reference.get("model", {})
    if ref_model.get("epoch") != 14 or ref_model.get("modality") != "FLAIR":
        raise ValueError(f"Evaluation report does not describe the expected epoch-14 FLAIR model: {ref_model}")
    for key in ("test_patients", "test_slices"):
        if reference.get(key) != actual[key]:
            raise ValueError(f"Evaluation report {key}={reference.get(key)}; current test data gives {actual[key]}")
    for key in ("dice", "iou", "sensitivity", "specificity"):
        if not math.isclose(float(reference[key]), float(actual[key]), rel_tol=0.0, abs_tol=1e-5):
            raise ValueError(f"Evaluation report {key} does not match current inference: {reference[key]} vs {actual[key]}")
    expected = reference.get("per_patient_dice", {}).get("values", [])
    observed = [dice_values[patient] for patient in patient_order]
    if len(expected) != len(patient_order):
        raise ValueError(
            "The number of per-patient Dice values in segmentation_metrics.json does not match the test patients."
        )
    if np.allclose(expected, observed, rtol=0.0, atol=1e-5):
        return
    if np.allclose(sorted(expected), sorted(observed), rtol=0.0, atol=1e-4):
        log.warning(
            "Per-patient Dice values match the evaluation report as a set, but the report does not include IDs; "
            "patient identities are attached from this run's sorted test files."
        )
        return
    max_difference = float(np.max(np.abs(np.sort(expected) - np.sort(observed))))
    raise ValueError(
        "Per-patient Dice values in segmentation_metrics.json do not match current inference "
        f"(maximum sorted-score difference {max_difference:.6g})."
    )


def _write_patient_csv(path: Path, patient_counts: dict[str, tuple[int, int, int]], dice_values: dict[str, float], records):
    slices_by_patient: dict[str, int] = {}
    for record in records:
        slices_by_patient[record.patient_id] = slices_by_patient.get(record.patient_id, 0) + 1
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = (
        "patient_id", "slices", "dice", "true_positive_pixels", "false_positive_pixels",
        "false_negative_pixels", "ground_truth_pixels", "predicted_pixels", "error_pixels",
    )
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for patient in sorted(patient_counts):
            tp, fp, fn = patient_counts[patient]
            writer.writerow(
                {
                    "patient_id": patient,
                    "slices": slices_by_patient[patient],
                    "dice": f"{dice_values[patient]:.10f}",
                    "true_positive_pixels": tp,
                    "false_positive_pixels": fp,
                    "false_negative_pixels": fn,
                    "ground_truth_pixels": tp + fn,
                    "predicted_pixels": tp + fp,
                    "error_pixels": fp + fn,
                }
            )


def _write_markdown(
    path: Path,
    metrics: dict,
    checkpoint_hash: str,
    patient_dice: dict[str, float],
    groups: dict[str, list[str]],
    group_slices: dict[str, SliceMetrics],
    patient_representatives: dict[str, SliceMetrics],
    patient_counts: dict[str, tuple[int, int, int]],
    records: list[SliceMetrics],
):
    def pct(value: float) -> str:
        return f"{100.0 * value:.2f}%"

    lines = [
        "# Segmentation visualization and test-set error analysis",
        "",
        "This report uses only the independent patient-level test split. Predictions were generated from the",
        f"epoch-{metrics['model']['epoch']} {metrics['model']['modality']} checkpoint with "
        f"{metrics['model']['in_channels']} input channel(s), full-volume preprocessing, and the checkpoint's "
        "threshold and 3D component filter.",
        "Predictions are verified against `reports/segmentation_metrics.json` when it contains full-volume metrics.",
        "",
        "## Evaluation summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Checkpoint | `models/segmentation/model.pt` (epoch {metrics['model']['epoch']}) |",
        f"| Checkpoint SHA-256 | `{checkpoint_hash}` |",
        f"| Input modality / channels | {metrics['model']['modality']} / {metrics['model']['in_channels']} |",
        f"| Threshold / minimum 3D component | {metrics['model']['threshold']:g} / {metrics['model']['min_3d_voxels']} voxels |",
        f"| Evaluation mode | Full volume; {metrics['test_slices']:,} axial slices |",
        f"| Patients / slices | {metrics['test_patients']} / {metrics['test_slices']:,} |",
        f"| Dice | {pct(metrics['dice'])} |",
        f"| IoU | {pct(metrics['iou'])} |",
        f"| Sensitivity | {pct(metrics['sensitivity'])} |",
        f"| Specificity | {pct(metrics['specificity'])} |",
        f"| Mean per-patient Dice | {pct(metrics['per_patient_dice']['mean'])} |",
        f"| Median per-patient Dice | {pct(metrics['per_patient_dice']['median'])} |",
        "",
        "Original NIfTI images and labels are read-only. Inputs use the same canonical axial orientation,",
        "non-zero-voxel z-score normalization, channel ordering, and 160x160 resize as full-volume evaluation.",
        "TP pixels are green, FP pixels red, and FN pixels blue; ground-truth overlays are cyan and prediction",
        "overlays are magenta. Pixel counts are on the resized 160x160 grid, not physical volumes.",
        "",
        "## Patient selection",
        "",
        "Best and worst groups are ranked by the same aggregate per-patient Dice as the evaluator. The average",
        "group contains the five patient scores closest to the overall mean per-patient Dice.",
        "",
    ]
    for group, title in (("best", "Best cases"), ("worst", "Worst cases"), ("average", "Closest to mean")):
        lines.extend([f"### {title}", "", "| Patient | Dice | Representative |", "| --- | ---: | --- |"])
        for patient in groups[group]:
            image = patient_representatives[patient]
            rel = f"../visualizations/{group}_cases/{patient}.png"
            lines.append(f"| {patient} | {patient_dice[patient]:.5f} | [largest-tumour slice {image.slice_index}]({rel}) |")
        lines.append("")
    lines.extend(["## Representative slice analysis", "", "| Category | Patient / slice | Slice Dice | Visualization |", "| --- | --- | ---: | --- |"])
    for category, record in group_slices.items():
        rel = f"../visualizations/slice_analysis/{category}.png"
        lines.append(f"| {category.replace('_', ' ').title()} | {record.patient_id} / {record.slice_index} | {record.dice:.5f} | [view]({rel}) |")
    lines.extend(
        [
            "",
            "Definitions: largest/smallest use ground-truth pixel area; irregularity ranks tumour-positive masks by",
            "perimeter-squared divided by four-pi-area (masks under 20 pixels are excluded where possible); best",
            "slice ranks tumour-positive slices by Dice; largest error ranks by FP+FN pixels.",
            "",
            "Every axial slice for the 15 selected patients has a comparison under",
            "`../visualizations/slice_analysis/patient_slices/`. Standalone cyan ground-truth and magenta prediction",
            "overlays are under `../visualizations/overlays/`.",
            "",
            "## Common segmentation errors",
            "",
            f"- False-positive pixels: **{metrics['errors']['false_positive_pixels']:,}** across "
            f"{metrics['errors']['slices_with_false_positives']:,} slices.",
            f"- False-negative pixels: **{metrics['errors']['false_negative_pixels']:,}** across "
            f"{metrics['errors']['slices_with_false_negatives']:,} slices.",
            "- False positives represent over-segmentation; false negatives represent missed ground-truth tumour.",
            "- These are pixel-level counts on the resized full-volume test set; they do not establish clinical significance.",
            "",
            "Patients with the most FP+FN pixels:",
            "",
            "| Patient | Dice | FP pixels | FN pixels |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    ranked_errors = sorted(
        patient_counts,
        key=lambda patient: (-(patient_counts[patient][1] + patient_counts[patient][2]), patient),
    )[:5]
    for patient in ranked_errors:
        _, fp, fn = patient_counts[patient]
        lines.append(f"| {patient} | {patient_dice[patient]:.5f} | {fp:,} | {fn:,} |")
    lines.extend(["", "## Patient-level performance", "", "| Patient | Slices | Dice |", "| --- | ---: | ---: |"])
    slices_by_patient: dict[str, int] = {}
    for record in records:
        slices_by_patient[record.patient_id] = slices_by_patient.get(record.patient_id, 0) + 1
    for patient in sorted(patient_dice):
        lines.append(f"| {patient} | {slices_by_patient[patient]} | {patient_dice[patient]:.5f} |")
    lines.extend(
        [
            "",
            "The complete patient-level table is in `patient_metrics.csv`. All figures and CSV values are derived",
            "from this run; no model weights, raw images, masks, or split files are written.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_html(path: Path, title: str, metrics: dict, groups: dict[str, list[str]], patient_dice: dict[str, float],
                patient_representatives: dict[str, SliceMetrics], group_slices: dict[str, SliceMetrics],
                visualization_root: Path):
    def embedded_image(image_path: Path, alt: str) -> str:
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        return f'<figure><img alt="{html.escape(alt)}" src="data:image/png;base64,{encoded}"><figcaption>{html.escape(alt)}</figcaption></figure>'

    figures = []
    for group in ("best", "worst", "average"):
        for patient in groups[group]:
            image = visualization_root / f"{group}_cases" / f"{patient}.png"
            figures.append(embedded_image(image, f"{group.title()} case {patient}, Dice {patient_dice[patient]:.5f}"))
    for category, record in group_slices.items():
        image = visualization_root / "slice_analysis" / f"{category}.png"
        figures.append(embedded_image(image, f"{category.replace('_', ' ').title()}: {record.patient_id}, slice {record.slice_index}"))
    patient_rows = "".join(
        f"<tr><td>{html.escape(patient)}</td><td>{patient_dice[patient]:.5f}</td>"
        f"<td>{patient_representatives[patient].slice_index}</td></tr>"
        for patient in sorted(patient_dice)
    )
    html_text = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;max-width:1200px;margin:2rem auto;padding:0 1rem;color:#172033}}
h1,h2{{color:#12345a}} table{{border-collapse:collapse;width:100%;margin:1rem 0 2rem}}
th,td{{border:1px solid #ccd4df;padding:.45rem;text-align:left}} th{{background:#edf3f9}}
.figures{{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:1rem}}
figure{{margin:0;border:1px solid #ccd4df;padding:.5rem;border-radius:.5rem}}
img{{width:100%;height:auto}} figcaption{{font-size:.9rem;margin-top:.4rem}}
.legend span{{display:inline-block;margin-right:1rem}} .tp{{color:#008b42}} .fp{{color:#c00}} .fn{{color:#1769c2}}
</style>
</head>
<body>
<h1>{html.escape(title)}</h1>
<p>Independent test split only; checkpoint epoch {metrics['model']['epoch']}, {html.escape(metrics['model']['modality'])},
{metrics['model']['in_channels']} input channel(s), {metrics['test_patients']} patients and {metrics['test_slices']:,} slices.
Threshold {metrics['model']['threshold']:g}; minimum 3D component {metrics['model']['min_3d_voxels']} voxels.</p>
<table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>
<tr><td>Dice</td><td>{metrics['dice']:.5f}</td></tr>
<tr><td>IoU</td><td>{metrics['iou']:.5f}</td></tr>
<tr><td>Sensitivity</td><td>{metrics['sensitivity']:.5f}</td></tr>
<tr><td>Specificity</td><td>{metrics['specificity']:.5f}</td></tr>
<tr><td>Mean patient Dice</td><td>{metrics['per_patient_dice']['mean']:.5f}</td></tr>
<tr><td>Median patient Dice</td><td>{metrics['per_patient_dice']['median']:.5f}</td></tr>
</tbody></table>
<p class="legend"><span class="tp">TP: green</span><span class="fp">FP: red</span><span class="fn">FN: blue</span>
Ground-truth overlay: cyan; prediction overlay: magenta.</p>
<h2>Patient-level Dice</h2>
<table><thead><tr><th>Patient</th><th>Dice</th><th>Representative slice</th></tr></thead><tbody>{patient_rows}</tbody></table>
<h2>Selected patient and slice visualizations</h2>
<div class="figures">{''.join(figures)}</div>
<p>All slice comparisons for the selected 15 patients and separate overlays are available beside this report
under <code>../visualizations/</code>.</p>
</body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html_text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed/segmentation")
    parser.add_argument("--raw-data", default="data/raw/msd/Task01_BrainTumour")
    parser.add_argument("--model", default="models/segmentation/model.pt")
    parser.add_argument("--metrics", default="reports/segmentation_metrics.json")
    parser.add_argument("--out", default="reports/segmentation_visualizations")
    parser.add_argument("--expected-epoch", type=int)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    data_root, raw_root = Path(args.data), Path(args.raw_data)
    checkpoint_path, reference_path = Path(args.model), Path(args.metrics)
    output_root = Path(args.out)
    visualization_root = output_root / "visualizations"
    report_root = output_root / "reports"
    for path in (checkpoint_path, reference_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    split_info = _read_split(data_root)
    files = sorted((data_root / "test").glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No cached test slices found under {data_root / 'test'}")
    validate_patient_files(files, split_info["patients"])
    patient_order = sorted(split_info["patients"]["test"])

    checkpoint_hash_before = sha256_file(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    epoch = checkpoint.get("epoch")
    if args.expected_epoch is not None and epoch != args.expected_epoch:
        raise ValueError(f"Expected epoch-{args.expected_epoch} checkpoint; found epoch {epoch}")
    config = checkpoint.get("config", {})
    in_channels = int(config.get("in_channels", 1))
    modality = checkpoint.get("modality", "FLAIR")
    modalities = checkpoint.get("modalities")
    if in_channels not in (1, 3, 4):
        raise ValueError(f"Unsupported checkpoint in_channels={in_channels}; expected 1, 3, or 4")
    if in_channels == 4 and modality != "ALL":
        raise ValueError(f"Four-channel checkpoint must declare modality='ALL', found {modality!r}")
    if in_channels in (1, 3) and modality not in CHANNELS:
        raise ValueError(f"Unsupported checkpoint modality for {in_channels} channels: {modality!r}")
    if in_channels == 4 and modalities and set(modalities) != set(ALL_MODALITIES):
        raise ValueError(f"Unsupported checkpoint modalities: {modalities}")
    image_size = int(checkpoint.get("img_size", split_info.get("size", 160)))
    if image_size <= 0:
        raise ValueError(f"Invalid checkpoint image size: {image_size}")
    threshold = float(checkpoint.get("threshold", 0.5))
    min_3d_voxels = int(checkpoint.get("min_3d_voxels", 0))
    if not 0.0 <= threshold <= 1.0 or min_3d_voxels < 0:
        raise ValueError(f"Invalid checkpoint post-processing settings: threshold={threshold}, "
                         f"min_3d_voxels={min_3d_voxels}")
    if not all(
        torch.isfinite(value).all()
        for value in checkpoint["state_dict"].values()
        if torch.is_floating_point(value)
    ):
        raise ValueError("Checkpoint contains non-finite floating-point weights")

    image_paths = [raw_root / "imagesTr" / f"{patient}.nii.gz" for patient in patient_order]
    label_paths = [raw_root / "labelsTr" / f"{patient}.nii.gz" for patient in patient_order]
    source_paths = image_paths + label_paths
    missing_raw = [path for path in source_paths if not path.is_file()]
    if missing_raw:
        raise FileNotFoundError(f"Test-set MRI or label volume is missing, for example: {missing_raw[0]}")

    device = torch.device("cuda" if args.device == "cuda" else "cpu") if args.device != "auto" else get_device()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    model = build_unet(config)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    source_before = {
        str(path.resolve()): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in source_paths
    }
    log.info(
        "Loaded epoch %s checkpoint (%s, in_channels=%s) on %s; threshold=%g, min_3d_voxels=%d; SHA-256 %s",
        epoch, modality, in_channels, device, threshold, min_3d_voxels, checkpoint_hash_before,
    )
    log.info("Evaluating all axial slices from %d independent test patients", len(patient_order))

    records: list[SliceMetrics] = []
    for patient_number, patient in enumerate(patient_order, start=1):
        inputs, foreground, ground_truth, _, _ = _load_patient_data(
            raw_root, patient, modality, in_channels, modalities, image_size
        )
        prediction = _infer_volume(
            model, inputs, foreground, device, args.batch_size, threshold, min_3d_voxels
        )
        records.extend(_records_for_patient(patient, ground_truth, prediction))
        if patient_number % 10 == 0 or patient_number == len(patient_order):
            log.info("Evaluated %d/%d test patients", patient_number, len(patient_order))

    metrics = _full_volume_metrics(records, image_size)
    metrics["evaluation_mode"] = "full_volume"
    metrics["model"] = {
        "epoch": epoch,
        "modality": modality,
        "modalities": list(modalities or (ALL_MODALITIES if in_channels == 4 else [modality])),
        "in_channels": in_channels,
        "threshold": threshold,
        "min_3d_voxels": min_3d_voxels,
        "label": checkpoint.get("label"),
    }
    _validate_full_volume_reference(reference, metrics, checkpoint)
    patient_dice = metrics["per_patient_dice"]["by_patient"]
    groups = rank_patients(patient_dice, metrics["per_patient_dice"]["mean"])
    slice_examples = choose_slice_examples(records)
    by_filename = {record.filename: record for record in records}
    selected_patients = set(groups["best"] + groups["worst"] + groups["average"])
    patient_representatives = {
        patient: min(
            (
                record for record in records
                if record.patient_id == patient and record.gt_pixels > 0
            ),
            key=lambda record: (-record.gt_pixels, record.filename),
        ) if any(record.patient_id == patient and record.gt_pixels > 0 for record in records)
        else min(
            (record for record in records if record.patient_id == patient),
            key=lambda record: record.filename,
        )
        for patient in sorted(patient_dice)
    }
    patient_counts = {
        patient: (
            sum(record.tp for record in records if record.patient_id == patient),
            sum(record.fp for record in records if record.patient_id == patient),
            sum(record.fn for record in records if record.patient_id == patient),
        )
        for patient in patient_dice
    }

    group_directories = {
        "best": visualization_root / "best_cases",
        "worst": visualization_root / "worst_cases",
        "average": visualization_root / "average_cases",
    }
    for directory in (*group_directories.values(), visualization_root / "slice_analysis",
                      visualization_root / "overlays"):
        directory.mkdir(parents=True, exist_ok=True)

    summary_destinations: dict[str, list[Path]] = {}
    for group, patients in groups.items():
        for patient in patients:
            summary_destinations.setdefault(patient, []).append(group_directories[group] / f"{patient}.png")
    category_destinations: dict[str, list[Path]] = {}
    for category, record in slice_examples.items():
        category_destinations.setdefault(record.filename, []).append(
            visualization_root / "slice_analysis" / f"{category}.png"
        )
    rendered_slices = 0
    render_patients = selected_patients | {record.patient_id for record in slice_examples.values()}
    for patient_number, patient in enumerate(sorted(render_patients), start=1):
        inputs, foreground, ground_truth, raw_volumes, channel_names = _load_patient_data(
            raw_root, patient, modality, in_channels, modalities, image_size
        )
        prediction = _infer_volume(
            model, inputs, foreground, device, args.batch_size, threshold, min_3d_voxels
        )
        selected_records = _records_for_patient(patient, ground_truth, prediction)
        for record, gt, pred in zip(selected_records, ground_truth, prediction):
            expected = by_filename[record.filename]
            if (record.tp, record.fp, record.fn) != (expected.tp, expected.fp, expected.fn):
                raise RuntimeError(f"Re-rendered prediction changed for {record.filename}")
            input_images, base_image = _display_patient_slice(
                raw_volumes, channel_names, modality, in_channels, record.slice_index, image_size
            )
            patient_slice_path = (
                visualization_root / "slice_analysis" / "patient_slices" / patient / f"{record.filename[:-4]}.png"
            )
            _save_full_volume_comparison(
                patient_slice_path, input_images, base_image, gt, pred, record, threshold, modality, in_channels
            )
            _save_overlay(
                visualization_root / "overlays" / patient / f"{patient}_{record.slice_index:03d}_ground_truth.png",
                base_image,
                gt,
                (0, 220, 255),
            )
            _save_overlay(
                visualization_root / "overlays" / patient / f"{patient}_{record.slice_index:03d}_prediction.png",
                base_image,
                pred,
                (255, 0, 220),
            )
            if patient_representatives[patient].filename == record.filename:
                for destination in summary_destinations.get(patient, []):
                    _save_full_volume_comparison(
                        destination, input_images, base_image, gt, pred, record, threshold, modality, in_channels
                    )
            for destination in category_destinations.get(record.filename, []):
                _save_full_volume_comparison(
                    destination, input_images, base_image, gt, pred, record, threshold, modality, in_channels
                )
        rendered_slices += len(selected_records)
        log.info("Rendered %d/%d selected patients and slice-example cases", patient_number, len(render_patients))

    checkpoint_hash_after = sha256_file(checkpoint_path)
    if checkpoint_hash_after != checkpoint_hash_before:
        raise RuntimeError("Checkpoint hash changed during visualization; model weights were modified.")
    source_after = {
        str(path.resolve()): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in source_paths
    }
    if source_after != source_before:
        raise RuntimeError("One or more original test NIfTI files changed during visualization.")

    _write_patient_csv(report_root / "patient_metrics.csv", patient_counts, patient_dice, records)
    _write_markdown(
        report_root / "visualization_report.md",
        metrics,
        checkpoint_hash_before,
        patient_dice,
        groups,
        slice_examples,
        patient_representatives,
        patient_counts,
        records,
    )
    _write_html(
        report_root / "visualization_report.html",
        "Segmentation visualization and test-set error analysis",
        metrics,
        groups,
        patient_dice,
        patient_representatives,
        slice_examples,
        visualization_root,
    )
    print(json.dumps({"checkpoint_epoch": epoch, "checkpoint_sha256": checkpoint_hash_after,
                      "device": str(device), "metrics": metrics, "patient_groups": groups,
                      "slice_examples": {k: {"patient": v.patient_id, "slice": v.slice_index}
                                         for k, v in slice_examples.items()},
                      "rendered_selected_slices": rendered_slices,
                      "outputs": str(output_root.resolve())}, indent=2))


if __name__ == "__main__":
    main()
