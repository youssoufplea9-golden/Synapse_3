# Segmentation engineering progression and ablation

## Executive summary

The segmentation workflow progressed from an unstable single-channel 2D baseline (v0), through a stabilized
2D baseline (v1) and 2.5D FLAIR model (v2), to the finalized four-modality 2D U-Net (v3). The v3 checkpoint
achieved **0.906178 Global Dice (0.9062 rounded)** and **0.906063 sensitivity** on the independent test set.
Compared with v2, it recovers more whole-tumour pixels, with a trade-off in false positives on healthy slices
and higher mean HD95.

No retraining was performed for this report. The active checkpoint remains
`models/segmentation/model.pt`; its SHA-256 is
`ca341b24444908ed3c54a04bb1766a1dcf5f138b779dba1684bd9e132e14ec75`, matching
the locally retained `ToKeepAway/backups/v3_multimodal_all/model.pt`.

## Version progression

| Version | Engineering change | Best checkpoint | Validation Dice | Test evaluation |
| --- | --- | ---: | ---: | --- |
| v0 | Initial single-channel FLAIR 2D U-Net; training became numerically unstable. NaNs were logged from epochs 16–21 and early stopping ended at epoch 21. | Epoch 14 | 0.869674 | Cached-slice report: 73 patients, 6,317 slices; Global Dice 0.882840 |
| v1 | Stabilized single-channel FLAIR 2D baseline, followed by full-volume inference with non-zero-brain masking. | Epoch 30 | 0.876145 | 73 patients, 11,315 slices; Global Dice 0.882683 |
| v2 | 2.5D FLAIR input (three adjacent axial slices) and DiceFocal loss, with threshold 0.45 and 150-voxel 3D component filtering. | Epoch 29 | 0.881404 | 73 patients, 11,315 slices; Global Dice 0.892829 |
| v3 | Four-channel FLAIR/T1w/T1gd/T2w 2D U-Net (`modality=ALL`); retains the existing U-Net family while adding multimodal input. | Epoch 14 | 0.891729 | 73 patients, 11,315 slices; Global Dice 0.906178 |

The v0 test report is based on 6,317 cached slices, whereas v1–v3 use the full-volume 11,315-slice
evaluation. Therefore, v0 test metrics are not a like-for-like comparison with the later versions. The
v1–v3 reports use the same 73 held-out patients and full-volume evaluation protocol.

The v1 checkpoint does not contain a `min_3d_voxels` setting; the evaluator therefore used its default of
zero. Its metrics represent full-volume thresholded inference, but do not evidence removal of small 3D
connected components. The explicit minimum-component setting is saved for v2 and v3.

## Full-volume test comparison

All values below are read from the respective saved evaluation reports. “Healthy-slice FP pixels” counts
predicted foreground pixels on slices with an empty ground-truth mask; it is not the total FP count across
all tumour and healthy slices.

| Metric | v1 baseline | v2 2.5D FLAIR | v3 multimodal |
| --- | ---: | ---: | ---: |
| Global Dice | 0.882683 | 0.892829 | **0.906178** |
| IoU | 0.790003 | 0.806405 | **0.828451** |
| Sensitivity | 0.890043 | 0.881384 | **0.906063** |
| Specificity | 0.998580 | 0.998957 | 0.998949 |
| Mean per-patient Dice | 0.850833 | 0.867264 | **0.882794** |
| Healthy-slice FP pixels | 55,269 | **8,112** | 29,659 |
| Mean HD95 (mm) | 20.719 | **7.051** | 12.869 |
| Median HD95 (mm) | 7.566 | **3.500** | 4.359 |

### Interpretation

- **v2 prioritizes conservative, spatially tighter predictions.** It has the fewest false-positive pixels on
  healthy slices and the lowest mean and median HD95 among the full-volume versions. This comes with lower
  sensitivity than v1 and v3.
- **v3 prioritizes whole-tumour coverage.** It improves Global Dice to 0.906178 and sensitivity to 0.906063,
  the best values in this comparison. Its healthy-slice FP count (29,659) and mean HD95 (12.869 mm) are
  higher than v2's, showing the expected coverage-versus-conservatism trade-off.
- v2 and v3 use the same held-out patient cohort and number of slices, so this comparison is directly
  supported by the saved reports. These aggregate metrics do not establish clinical utility or performance
  on external data.

## Checkpoint and evaluation settings

| Version | Input | Threshold | Minimum 3D component |
| --- | --- | ---: | ---: |
| v0 | 1 channel, FLAIR | 0.50 | Not saved |
| v1 | 1 channel, FLAIR | 0.50 | Not saved (evaluator default: 0) |
| v2 | 3 channels, FLAIR 2.5D | 0.45 | 150 voxels |
| v3 | 4 channels, FLAIR, T1w, T1gd, T2w | 0.50 | 150 voxels |

The v3 checkpoint is available at `models/segmentation/model.pt`. Its saved evaluation is
`reports/segmentation_metrics.json`; the corresponding backup artifacts are under
`ToKeepAway/backups/v0_epoch14/`, `ToKeepAway/backups/v1_baseline_30ep/`,
`ToKeepAway/backups/v2_25d_flair/`, and `ToKeepAway/backups/v3_multimodal_all/` in the local workspace.
