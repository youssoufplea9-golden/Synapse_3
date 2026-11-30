# Dataset report

## Medical Segmentation Decathlon Task01_BrainTumour (BraTS-derived)
- Source: http://medicaldecathlon.com/
- License: CC BY-SA 4.0 per the MSD site; confirm before redistributing
- Task: segmentation
- Samples: 484
```json
{
 "modalities": {
  "0": "FLAIR",
  "1": "T1w",
  "2": "t1gd",
  "3": "T2w"
 },
 "labels": {
  "0": "background",
  "1": "edema",
  "2": "non-enhancing tumor",
  "3": "enhancing tumour"
 },
 "processed": {
  "modality": "FLAIR",
  "size": 160,
  "seed": 42,
  "counts": {
   "test": {
    "patients": 73,
    "slices": 6317,
    "tumor_slices": 4912
   },
   "val": {
    "patients": 73,
    "slices": 6253,
    "tumor_slices": 4839
   },
   "train": {
    "patients": 338,
    "slices": 29314,
    "tumor_slices": 22709
   }
  }
 },
 "split_unit": "patient (no patient appears in more than one split)",
 "patient_overlap": 0
}
```
