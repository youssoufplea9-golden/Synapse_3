# SYNAPSE 2.0 progress

Status as of the last session. "Verified" means executed, not just written.

## Environment note
Built in a restricted chat sandbox (1 CPU, 3.9 GB RAM, no GPU, no Docker, no browser; Kaggle and Synapse unreachable), **not** on the target RTX 2050 machine. Everything that could run there was run; the rest is listed under "Not executed".

## Stages
- [x] 0 Inspection: environment checked, project skeleton created
- [x] 1 Datasets: `download_datasets.py`, `inspect_datasets.py`, `docs/DATASET_SOURCES.md` written; **downloads not executed**
- [x] 2 Preprocessing: JPG/PNG/DICOM/NIfTI loading, normalisation, patient-level splits, augmentation (verified by tests)
- [x] 3 Models: classifier factory (3 architectures), MONAI U-Net, training and evaluation scripts; pipelines verified end to end on **synthetic** data only
- [x] 4 Backend: all required endpoints plus images, report, delete, stats, performance (21 tests)
- [x] 5 Frontend: 6 pages, typed API client (type check, 8 tests, production build verified; **not viewed in a browser**)
- [x] 6 Database: SQLAlchemy models, retention and deletion (verified on SQLite; **PostgreSQL not run**)
- [x] 7 Docker: Dockerfiles, compose, Nginx, GPU override, `.env.example` written; compose YAML parses; **images not built**
- [x] 8 Diagrams: 11 Mermaid diagrams, all parse; **SVG/PNG export not done**
- [x] 9 README: complete; **no screenshots**
- [x] 10 Testing: `reports/FINAL_TEST_REPORT.md`
- [x] 11 Finalisation: `docs/DEPLOYMENT_GUIDE.md`

## Not executed (needs your machine)
- [ ] Download datasets (Kaggle account/token; MSD ~7 GB)
- [ ] Train and evaluate both models; no real weights or metrics exist yet
- [ ] `docker compose up --build` and the container health checks, PostgreSQL persistence
- [ ] Browser check of the UI and screenshots
- [ ] Optional: export diagrams to SVG with mermaid-cli

## Next commands
```bash
python scripts/download_datasets.py && bash scripts/train_all.sh
cp .env.example .env && docker compose up --build
```
