# Final test report

Every result below comes from a command that was actually executed in the build sandbox
(Python 3.12, torch 2.15 with CUDA wheels but **no GPU**, 1 CPU core, Node 22). Things that were not executed are listed explicitly.

## Executed

| Area | Command | Result |
|---|---|---|
| Backend API, validation, persistence | `pytest tests/backend` | 21 passed |
| ML preprocessing, splits, inference | `pytest tests/ml` (non-slow) | 19 passed |
| Training/evaluation pipelines (synthetic data) | `pytest tests/ml -m slow` | 2 passed |
| Full Python suite | `pytest` | **42 passed**, 1 deprecation warning (Starlette TestClient) |
| Frontend unit tests | `npx vitest run` | 8 passed (2 files) |
| Frontend type check | `npx tsc -b` | no errors |
| Frontend production build | `npm run build` | succeeded (one chunk-size warning: main bundle ~609 kB) |
| Live server smoke test | `uvicorn` + `curl` | health 200; upload returned 201 with images; `/docs` 200; 9 API paths in OpenAPI |
| Diagram syntax | Mermaid 11 `parse()` on all 11 diagrams | 11 of 11 valid |
| Compose files | YAML parse | both files valid |

### What the tests cover
- **API**: health ok/degraded, model listing, PNG/NIfTI (3D and 4D)/DICOM analysis, wrong DICOM modality, unsupported extension (415), content/extension mismatch (422), empty file (400), oversized upload (413), constant image (422), no-models (503), search and pagination, stats, report download, deletion with file removal, retention purge, inference failure handling (failed record stored, files removed), performance endpoint reading report files, model and dataset records persisted.
- **Preprocessing**: format detection and magic bytes, loading of all five file types, deterministic NIfTI orientation, size validation, z-score properties (background stays zero), min-max range, slice selection, patient-level split disjointness and reproducibility, classification split duplicate/leak removal.
- **Inference**: models load once and are in eval mode, single-slice and volume inference, determinism, missing and corrupt weights, segmentation-only mode.
- **Pipelines**: NIfTI -> slices with no patient crossing splits -> U-Net training (checkpoint, history) -> evaluation metrics in [0, 1]; image folder -> classifier training -> evaluation (confusion matrix sums to the test size, plots written).

### Defects found by testing and fixed
- Predicted tumour share of brain volume could exceed 100% because the mask was not restricted to brain voxels (found by `test_inference_volume_picks_a_valid_slice`). Predictions are now restricted to non-background voxels.

## Important limits of these results
- Inference and serving tests use **randomly initialised tiny checkpoints** created by the test helpers. They prove the code paths work. They say nothing about prediction quality.
- Training and evaluation smoke tests use **synthetic phantoms**. The metrics they produce are meaningless and are not reported anywhere.
- **No real model has been trained and no real performance metric exists yet.** The Model performance page stays empty until you run the training and evaluation scripts.

## Not executed
- Dataset downloads (Kaggle and MSD were unreachable from the sandbox)
- Training on real data, GPU execution, mixed precision on CUDA, automatic batch-size probing on a GPU (the code path is skipped on CPU)
- Docker image builds, container start-up, health checks, volume persistence
- PostgreSQL (tests use SQLite; the same SQLAlchemy models and the `psycopg2` driver are configured for compose)
- Frontend against a live backend in a browser, component tests of the page-level views, accessibility audit
- Nginx configuration test (`nginx -t`)
- Diagram export to SVG/PNG
