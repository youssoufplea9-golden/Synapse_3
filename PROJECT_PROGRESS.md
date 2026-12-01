# SYNAPSE 2.0 progress

Status updated 2026-12-01. "Verified" means executed, not just written.

## Latest verification
- Downloaded the Kaggle classification dataset and trained EfficientNet-B0 on the available CUDA GPU.
- Held-out classification evaluation: 1,584 images, 96.28% accuracy, 0.9618 macro F1, and 0.9837 macro one-vs-rest ROC AUC. Patient-level separation cannot be guaranteed because the dataset has no patient identifiers.
- Loaded the existing four-modality v3 segmentation checkpoint; the API reports both models available.
- Built and launched the Docker Compose stack. Backend, database, frontend, and Nginx health checks passed; a synthetic upload/inference smoke test completed and its test record was deleted.
- Added grouped tumour/no-tumour classifier scores to the results page. Frontend tests pass (10 tests) and the production build succeeds.
- Exported all 11 Mermaid architecture diagrams to individual PDFs and an 11-page combined PDF. Updated the README and project overview PDF.

## Original implementation environment note
The initial implementation was built in a restricted chat environment (1 CPU, 3.9 GB RAM, no GPU, no Docker, no browser; Kaggle and Synapse unreachable), not on the target RTX 2050 machine. The follow-up verification above was performed on the current Windows machine.

## Stages
- [x] 0 Inspection: environment checked, project skeleton created
- [x] 1 Datasets: download and inspection scripts written; Kaggle classification dataset downloaded
- [x] 2 Preprocessing: JPG/PNG/DICOM/NIfTI loading, normalisation, patient-level splits, augmentation (verified by tests)
- [x] 3 Models: classifier trained/evaluated on Kaggle data; v3 MONAI U-Net checkpoint loaded
- [x] 4 Backend: all required endpoints plus images, report, delete, stats, performance (21 tests)
- [x] 5 Frontend: 6 pages, typed API client, grouped tumour/no-tumour score; type check, 10 tests, production build verified
- [x] 6 Database: SQLAlchemy models, retention and deletion (verified on SQLite; **PostgreSQL not run**)
- [x] 7 Docker: Dockerfiles, compose, Nginx, GPU override; images built and services healthy
- [x] 8 Diagrams: 11 Mermaid diagrams exported as individual PDFs and one combined PDF
- [x] 9 README and project overview PDF updated
- [x] 10 Testing: `reports/FINAL_TEST_REPORT.md`
- [x] 11 Finalisation: `docs/DEPLOYMENT_GUIDE.md`

## Remaining limitations
- [ ] Clinical validation and evaluation on external scanners, populations, and Internet-sourced scans
- [ ] Patient-level separation for the Kaggle classifier cannot be verified because the dataset has no patient identifiers
- [ ] Validate GPU-enabled Docker deployment on the target NVIDIA machine

