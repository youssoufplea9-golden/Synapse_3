# Dataset sources

Datasets are downloaded into `data/raw/` (ignored by Git and Docker). Run `python scripts/download_datasets.py`,
then `python scripts/inspect_datasets.py`.

| Dataset | Used for | Access | Size | License (as listed by provider) |
|---|---|---|---|---|
| Brain Tumor MRI Dataset (Kaggle, `masoudnickparvar/brain-tumor-mri-dataset`) | 4-class classification: glioma, meningioma, pituitary, no tumour | Public; Kaggle account/API token may be required | ~150 MB | CC0 1.0 per Kaggle page |
| Medical Segmentation Decathlon, Task01_BrainTumour | Whole-tumour segmentation (BraTS 2016/2017-derived, 484 labelled 4-modality volumes) | Open download via MONAI `DecathlonDataset` | ~7 GB | CC BY-SA 4.0 per the MSD site |

Confirm each license on the provider page before redistributing any derived data.

## Why these two
- BraTS is the target for segmentation, but the official release (Synapse) needs registration and a data-use agreement,
  so it cannot be fetched automatically. MSD Task01 is derived from BraTS, has the same tumour sub-regions
  (labels 1-3 merged into one whole-tumour mask here), and downloads without credentials.
- The Kaggle dataset is the smallest public source with the four classes the classifier needs.
- IXI (healthy subjects, no tumour labels) and OASIS (neurodegeneration, registration required) were **not** downloaded:
  neither supports a task in this prototype.

## Known limitations
- The Kaggle dataset has no patient identifiers. Exact duplicate files are removed, and the provided `Testing` folder is
  the held-out test set, but patient-level separation cannot be guaranteed for this dataset.
- Segmentation splits are made per patient before slicing; `scripts/inspect_datasets.py` reports patient overlap (expected 0).
- The two datasets differ in sequence, resolution and acquisition; the classifier and segmenter are trained and evaluated separately.
