# Segmentation visualization and test-set error analysis

This report uses only the independent patient-level test split. Predictions were generated from the
epoch-14 ALL checkpoint with 4 input channel(s), full-volume preprocessing, and the checkpoint's threshold and 3D component filter.
Predictions are verified against `reports/segmentation_metrics.json` when it contains full-volume metrics.

## Evaluation summary

| Metric | Value |
| --- | ---: |
| Checkpoint | `models/segmentation/model.pt` (epoch 14) |
| Checkpoint SHA-256 | `ca341b24444908ed3c54a04bb1766a1dcf5f138b779dba1684bd9e132e14ec75` |
| Input modality / channels | ALL / 4 |
| Threshold / minimum 3D component | 0.5 / 150 voxels |
| Evaluation mode | Full volume; 11,315 axial slices |
| Patients / slices | 73 / 11,315 |
| Dice | 90.62% |
| IoU | 82.85% |
| Sensitivity | 90.61% |
| Specificity | 99.89% |
| Mean per-patient Dice | 88.28% |
| Median per-patient Dice | 90.46% |

Original NIfTI images and labels are read-only. Inputs use the same canonical axial orientation,
non-zero-voxel z-score normalization, channel ordering, and 160x160 resize as full-volume evaluation.
TP pixels are green, FP pixels red, and FN pixels blue; ground-truth overlays are cyan and prediction
overlays are magenta. Pixel counts are on the resized 160x160 grid, not physical volumes.

## Patient selection

Best and worst groups are ranked by the same aggregate per-patient Dice as the evaluator. The average
group contains the five patient scores closest to the overall mean per-patient Dice.

### Best cases

| Patient | Dice | Representative |
| --- | ---: | --- |
| BRATS_097 | 0.96155 | [largest-tumour slice 68](../visualizations/best_cases/BRATS_097.png) |
| BRATS_202 | 0.96130 | [largest-tumour slice 74](../visualizations/best_cases/BRATS_202.png) |
| BRATS_234 | 0.95963 | [largest-tumour slice 78](../visualizations/best_cases/BRATS_234.png) |
| BRATS_046 | 0.95777 | [largest-tumour slice 66](../visualizations/best_cases/BRATS_046.png) |
| BRATS_191 | 0.95742 | [largest-tumour slice 66](../visualizations/best_cases/BRATS_191.png) |

### Worst cases

| Patient | Dice | Representative |
| --- | ---: | --- |
| BRATS_381 | 0.60293 | [largest-tumour slice 70](../visualizations/worst_cases/BRATS_381.png) |
| BRATS_376 | 0.61528 | [largest-tumour slice 74](../visualizations/worst_cases/BRATS_376.png) |
| BRATS_197 | 0.70216 | [largest-tumour slice 98](../visualizations/worst_cases/BRATS_197.png) |
| BRATS_282 | 0.74278 | [largest-tumour slice 100](../visualizations/worst_cases/BRATS_282.png) |
| BRATS_005 | 0.74283 | [largest-tumour slice 100](../visualizations/worst_cases/BRATS_005.png) |

### Closest to mean

| Patient | Dice | Representative |
| --- | ---: | --- |
| BRATS_180 | 0.88363 | [largest-tumour slice 55](../visualizations/average_cases/BRATS_180.png) |
| BRATS_318 | 0.88157 | [largest-tumour slice 98](../visualizations/average_cases/BRATS_318.png) |
| BRATS_157 | 0.88557 | [largest-tumour slice 46](../visualizations/average_cases/BRATS_157.png) |
| BRATS_384 | 0.87876 | [largest-tumour slice 62](../visualizations/average_cases/BRATS_384.png) |
| BRATS_301 | 0.87843 | [largest-tumour slice 60](../visualizations/average_cases/BRATS_301.png) |

## Representative slice analysis

| Category | Patient / slice | Slice Dice | Visualization |
| --- | --- | ---: | --- |
| Largest Tumor | BRATS_022 / 86 | 0.96624 | [view](../visualizations/slice_analysis/largest_tumor.png) |
| Smallest Tumor | BRATS_005 / 134 | 0.00000 | [view](../visualizations/slice_analysis/smallest_tumor.png) |
| Most Irregular Boundary | BRATS_197 / 100 | 0.53924 | [view](../visualizations/slice_analysis/most_irregular_boundary.png) |
| Best Slice Dice | BRATS_097 / 83 | 0.98540 | [view](../visualizations/slice_analysis/best_slice_dice.png) |
| Largest Segmentation Error | BRATS_366 / 58 | 0.36916 | [view](../visualizations/slice_analysis/largest_segmentation_error.png) |

Definitions: largest/smallest use ground-truth pixel area; irregularity ranks tumour-positive masks by
perimeter-squared divided by four-pi-area (masks under 20 pixels are excluded where possible); best
slice ranks tumour-positive slices by Dice; largest error ranks by FP+FN pixels.

Every axial slice for the 15 selected patients has a comparison under
`../visualizations/slice_analysis/patient_slices/`. Standalone cyan ground-truth and magenta prediction
overlays are under `../visualizations/overlays/`.

## Common segmentation errors

- False-positive pixels: **300,949** across 5,525 slices.
- False-negative pixels: **301,765** across 4,950 slices.
- False positives represent over-segmentation; false negatives represent missed ground-truth tumour.
- These are pixel-level counts on the resized full-volume test set; they do not establish clinical significance.

Patients with the most FP+FN pixels:

| Patient | Dice | FP pixels | FN pixels |
| --- | ---: | ---: | ---: |
| BRATS_366 | 0.74681 | 21,552 | 3,184 |
| BRATS_197 | 0.70216 | 1,603 | 22,277 |
| BRATS_218 | 0.78089 | 4,021 | 19,628 |
| BRATS_090 | 0.78492 | 12,210 | 8,696 |
| BRATS_075 | 0.84030 | 18,543 | 2,097 |

## Patient-level performance

| Patient | Slices | Dice |
| --- | ---: | ---: |
| BRATS_005 | 155 | 0.74283 |
| BRATS_008 | 155 | 0.92722 |
| BRATS_022 | 155 | 0.95492 |
| BRATS_038 | 155 | 0.94507 |
| BRATS_042 | 155 | 0.85719 |
| BRATS_046 | 155 | 0.95777 |
| BRATS_051 | 155 | 0.95234 |
| BRATS_054 | 155 | 0.94361 |
| BRATS_060 | 155 | 0.90443 |
| BRATS_075 | 155 | 0.84030 |
| BRATS_089 | 155 | 0.95100 |
| BRATS_090 | 155 | 0.78492 |
| BRATS_093 | 155 | 0.93320 |
| BRATS_095 | 155 | 0.88847 |
| BRATS_097 | 155 | 0.96155 |
| BRATS_101 | 155 | 0.80345 |
| BRATS_110 | 155 | 0.93745 |
| BRATS_121 | 155 | 0.85526 |
| BRATS_128 | 155 | 0.90640 |
| BRATS_130 | 155 | 0.91683 |
| BRATS_142 | 155 | 0.95589 |
| BRATS_144 | 155 | 0.90346 |
| BRATS_145 | 155 | 0.95518 |
| BRATS_146 | 155 | 0.94661 |
| BRATS_155 | 155 | 0.93980 |
| BRATS_156 | 155 | 0.91601 |
| BRATS_157 | 155 | 0.88557 |
| BRATS_163 | 155 | 0.92328 |
| BRATS_164 | 155 | 0.93793 |
| BRATS_171 | 155 | 0.89522 |
| BRATS_176 | 155 | 0.80339 |
| BRATS_179 | 155 | 0.78376 |
| BRATS_180 | 155 | 0.88363 |
| BRATS_181 | 155 | 0.94765 |
| BRATS_183 | 155 | 0.78601 |
| BRATS_185 | 155 | 0.86638 |
| BRATS_191 | 155 | 0.95742 |
| BRATS_193 | 155 | 0.77084 |
| BRATS_197 | 155 | 0.70216 |
| BRATS_202 | 155 | 0.96130 |
| BRATS_208 | 155 | 0.92339 |
| BRATS_211 | 155 | 0.90460 |
| BRATS_212 | 155 | 0.90114 |
| BRATS_218 | 155 | 0.78089 |
| BRATS_224 | 155 | 0.77669 |
| BRATS_228 | 155 | 0.87382 |
| BRATS_229 | 155 | 0.93706 |
| BRATS_234 | 155 | 0.95963 |
| BRATS_238 | 155 | 0.87320 |
| BRATS_239 | 155 | 0.92488 |
| BRATS_247 | 155 | 0.89055 |
| BRATS_250 | 155 | 0.91033 |
| BRATS_264 | 155 | 0.87619 |
| BRATS_267 | 155 | 0.95383 |
| BRATS_282 | 155 | 0.74278 |
| BRATS_290 | 155 | 0.86042 |
| BRATS_292 | 155 | 0.90831 |
| BRATS_294 | 155 | 0.92616 |
| BRATS_301 | 155 | 0.87843 |
| BRATS_318 | 155 | 0.88157 |
| BRATS_327 | 155 | 0.94511 |
| BRATS_355 | 155 | 0.80948 |
| BRATS_366 | 155 | 0.74681 |
| BRATS_370 | 155 | 0.88973 |
| BRATS_376 | 155 | 0.61528 |
| BRATS_381 | 155 | 0.60293 |
| BRATS_384 | 155 | 0.87876 |
| BRATS_395 | 155 | 0.90605 |
| BRATS_402 | 155 | 0.90314 |
| BRATS_425 | 155 | 0.94549 |
| BRATS_461 | 155 | 0.95242 |
| BRATS_464 | 155 | 0.93155 |
| BRATS_476 | 155 | 0.94767 |

The complete patient-level table is in `patient_metrics.csv`. All figures and CSV values are derived
from this run; no model weights, raw images, masks, or split files are written.
