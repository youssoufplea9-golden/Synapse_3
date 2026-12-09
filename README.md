<div align="center">
  <img src="docs/assets/synapse-brain-loop.gif" alt="A detailed 3D human brain rotating through a full 360-degree turn under cool blue and cyan lighting" width="800">
  <br>
  <h1>SYNAPSE 2.0</h1>
</div>

---

> **Research use only.** SYNAPSE 2.0 is an academic research prototype, not a medical device or diagnostic service. Do not use its output to make clinical decisions. Upload only de-identified data you are authorized to process.

SYNAPSE 2.0 analyses brain MRI scans through two independent machine-learning workflows: a classifier predicts a tumour category, and the finalized v3 MONAI 2D U-Net segments whole-tumour regions from four registered MRI modalities (FLAIR, T1w, T1gd, and T2w). The project includes data preparation, training, evaluation, an API, and a web dashboard.

## Research workspace

| Workflow | What it provides |
| --- | --- |
| **MRI upload and review** | Upload JPG, PNG, DICOM, or NIfTI files; view scan details, slice previews, and segmentation overlays. |
| **Tumour classification** | Predict glioma, meningioma, pituitary tumour, or no tumour, with class scores and an aggregated tumour/no-tumour estimate. |
| **Tumour segmentation** | Generate a whole-tumour mask and overlay using the v3 four-modality model for supported MRI inputs. |
| **Model transparency** | Report model availability and show evaluation results from the reports on disk. |

Model outputs are only available when compatible trained checkpoints are present. Evaluation results are only meaningful when their report matches the checkpoint and held-out dataset being evaluated.

## Architecture

The application combines a React dashboard, a FastAPI backend, and standalone ML preprocessing, training, evaluation, and inference packages.

| Documentation | |
| --- | --- |
| [Architecture diagrams](docs/SYNAPSE_ARCHITECTURE_DIAGRAMS.md) | [Deployment guide](docs/DEPLOYMENT_GUIDE.md) |
| [Dataset sources](docs/DATASET_SOURCES.md) | [Project progress](PROJECT_PROGRESS.md) |

### Architecture diagrams (PDF)

The 11 Mermaid diagrams in [the architecture source](docs/SYNAPSE_ARCHITECTURE_DIAGRAMS.md) are exported as individual PDFs and as one combined document:

| Diagram | PDF |
| --- | --- |
| All diagrams | [00-all-project-diagrams.pdf](Diagrams/00-all-project-diagrams.pdf) |
| System architecture | [01-system-architecture.pdf](Diagrams/01-system-architecture.pdf) |
| **Deployment** | [02-deployment.pdf](Diagrams/02-deployment.pdf) |
| Component architecture | [03-component-architecture.pdf](Diagrams/03-component-architecture.pdf) |
| Use cases | [04-use-cases.pdf](Diagrams/04-use-cases.pdf) |
| Class model | [05-class-model.pdf](Diagrams/05-class-model.pdf) |
| Analysis sequence | [06-analysis-sequence.pdf](Diagrams/06-analysis-sequence.pdf) |
| Analysis activity | [07-analysis-activity.pdf](Diagrams/07-analysis-activity.pdf) |
| Data flow | [08-data-flow.pdf](Diagrams/08-data-flow.pdf) |
| Entity relationships | [09-entity-relationships.pdf](Diagrams/09-entity-relationships.pdf) |
| Machine-learning pipeline | [10-machine-learning-pipeline.pdf](Diagrams/10-machine-learning-pipeline.pdf) |
| Docker infrastructure | [11-docker-infrastructure.pdf](Diagrams/11-docker-infrastructure.pdf) |

## Technology

| Layer | Technologies |
| --- | --- |
| Web application | React, TypeScript, Vite, Tailwind CSS |
| API | Python, FastAPI, Pydantic, SQLAlchemy |
| Machine learning | PyTorch, MONAI, NiBabel, pydicom, OpenCV, NumPy, scikit-learn |
| Database | PostgreSQL, with SQLite for local development and tests |
| Infrastructure | Docker Compose, Nginx |

## Run locally

Prerequisites: Python 3.11 or later, Node.js 20 or later, and npm.

Cloning this GitHub repository does not start the API automatically. It includes the trained checkpoints at `models/classification/model.pt` and `models/segmentation/model.pt`; run both the backend and frontend below to use the dashboard. Check `http://localhost:8000/api/v1/health` and `http://localhost:8000/api/v1/models` if the dashboard cannot connect or reports that no models are loaded.

### Backend

From the repository root, create and activate a virtual environment, install the backend and ML dependencies, then start the API on `127.0.0.1:8000`:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r .\backend\requirements.txt -r .\requirements-ml.txt
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

The API is available at `http://localhost:8000`; interactive API documentation is at `http://localhost:8000/docs`.

### Frontend

In a second terminal, from the repository root:

```powershell
Set-Location .\frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

The dashboard is available at `http://localhost:5173`.

### Docker Compose

Create the environment file and set `POSTGRES_PASSWORD` before starting the application:

```powershell
Copy-Item .env.example .env
# Set POSTGRES_PASSWORD in .env
docker compose up --build
```

For NVIDIA GPU support, use the GPU Compose override and ensure the NVIDIA Container Toolkit is installed:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

See the [deployment guide](docs/DEPLOYMENT_GUIDE.md) for configuration details.

## Data and model artifacts

The segmentation workflow uses Medical Segmentation Decathlon Task01_BrainTumour, a BraTS-derived dataset. The classification workflow uses a separate brain-tumour image dataset. Review the [dataset sources and license notes](docs/DATASET_SOURCES.md) before obtaining or redistributing data.

Download and inspect available datasets with:

```powershell
python .\scripts\download_datasets.py
python .\scripts\inspect_datasets.py
```

The trained checkpoints are versioned in this repository and are available to anyone who can clone it:

| Workflow | Checkpoint |
| --- | --- |
| Classification | `models/classification/model.pt` |
| Segmentation | `models/segmentation/model.pt` |

Dataset files and local MRI data are not included in Git. Other `.pt` files, including candidate checkpoints, remain excluded. When replacing a shared checkpoint, update its matching evaluation report in `reports/` and verify the model before publishing. Review the dataset license notes before redistributing model artifacts. Do not commit identifiable medical data or credentials.

For this working copy, local MRI datasets and cached slices are kept outside the pushable tree under the ignored
`ToKeepAway/` folder. Restore them to `data/raw/` and `data/processed/`, or pass their `ToKeepAway/` paths
explicitly, before running data preparation or evaluation commands.

## Train and evaluate models

Training is intended for an NVIDIA GPU. Segmentation uses a 2D U-Net, mixed precision, and automatic batch-size probing to accommodate GPUs with limited memory. Prepare the patient-level segmentation splits before training:

```powershell
python -m ml.preprocessing.prepare_msd --size 160
python -m ml.training.train_segmentation
python -m ml.training.train_classifier --archs efficientnet_b0 resnet50 densenet121
```

The full pipeline is also available as `scripts/train_all.sh` in a Bash-compatible shell. Training writes checkpoints under `models/` and run artifacts under `reports/`.

Evaluate the saved models on their held-out test splits:

```powershell
python -m ml.evaluation.evaluate_segmentation
python -m ml.evaluation.evaluate_classifier
```

Evaluation reports should be regenerated after changing a checkpoint or dataset split so the displayed metrics correspond to the model being served.

### Classification benchmark

The current classifier checkpoint is `models/classification/model.pt` (`efficientnet_b0`, ImageNet initialization). On the held-out Kaggle Testing split (1,584 images), it achieved **96.28% accuracy**, **0.9618 macro F1**, and **0.9837 macro one-vs-rest ROC AUC**. The Results page also groups the three tumour-class scores as a tumour estimate and reports the `notumor` score separately.

These are dataset-specific, uncalibrated model scores, not clinical probabilities. The Kaggle dataset has no patient identifiers, so patient-level separation cannot be guaranteed; performance on external scanners, populations, and image sources is unestablished. Metrics are recorded in `reports/classification_metrics.json`.

### Finalized v3 segmentation benchmark

The finalized checkpoint is `models/segmentation/model.pt` (`unet2d_multimodal`, epoch 14,
`modality=ALL`, four input channels ordered FLAIR, T1w, T1gd, T2w). On the independent test set
(73 patients; 11,315 full-volume axial slices), it achieved **0.9062 Global Dice** (0.906178 before
rounding), IoU 0.828451, sensitivity 0.906063, and specificity 0.998949. Mean and median
per-patient Dice were 0.882794 and 0.904600. Evaluation used the saved threshold 0.5 and 3D
minimum-component size of 150 voxels, with whole tumor defined as labels 1, 2, and 3 merged.

These are test results for the current held-out patient split, not a clinical performance claim.
The benchmark is recorded in `reports/segmentation_metrics.json` and can be reproduced without
training with:

```powershell
python -m ml.evaluation.evaluate_segmentation --full-volume --data .\ToKeepAway\data\processed\segmentation --raw-data .\ToKeepAway\data\raw\msd\Task01_BrainTumour
```

## Segmentation visualization

Generate patient-level and slice-level comparisons from the saved checkpoint and independent test split.
The visualizer reads the checkpoint's modality/channel count, threshold, and 3D component-filter setting;
it supports 1-channel, 3-channel 2.5D, and 4-channel multimodal checkpoints:

```powershell
python -m ml.evaluation.visualize_segmentation --data .\ToKeepAway\data\processed\segmentation --raw-data .\ToKeepAway\data\raw\msd\Task01_BrainTumour
```

The command verifies test-patient membership and, when available, the full-volume metrics against
`reports/segmentation_metrics.json`. It does not retrain or save model weights. Outputs are written under
`reports/segmentation_visualizations/`. The default batch size of 32 matches the full-volume evaluator;
reduce it only if VRAM is insufficient (threshold-adjacent predictions can differ slightly across batch sizes):

```powershell
python -m ml.evaluation.visualize_segmentation --data .\ToKeepAway\data\processed\segmentation --raw-data .\ToKeepAway\data\raw\msd\Task01_BrainTumour --batch-size 16
```

## API

The FastAPI service exposes the following main endpoints:

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/api/v1/analyze` | Upload an MRI and run available models. |
| `GET` | `/api/v1/analyses` | List analysis records. |
| `GET` | `/api/v1/analyses/{id}` | Retrieve an analysis and its result. |
| `GET` | `/api/v1/analyses/{id}/images/{preview,overlay,mask}` | Retrieve analysis images. |
| `GET` | `/api/v1/analyses/{id}/report` | Download an HTML report. |
| `DELETE` | `/api/v1/analyses/{id}` | Delete an analysis record and its files. |
| `GET` | `/api/v1/models` | Check model availability and metadata. |
| `GET` | `/api/v1/models/performance` | Read model evaluation reports. |
| `GET` | `/api/v1/health` | Check API health. |

Interactive API documentation is available at `/docs` when the backend is running.

## Development checks

Run the backend and ML tests from the repository root:

```powershell
pytest
```

Run the frontend tests and production build from `frontend/`:

```powershell
npm test
npm run build
```

## Limitations

- SYNAPSE 2.0 is not clinically validated and must not be used to guide diagnosis or treatment.
- The finalized segmentation model is a 2D U-Net using aligned FLAIR, T1w, T1gd, and T2w channels. The reported benchmark does not establish reliability on other acquisitions or external datasets.
- Single-channel image uploads can use a channel-replicated fallback to the four-channel model, but this is not equivalent to four-modality input and produces a warning; treat such predictions as exploratory only.
- Classification and segmentation are trained on separate datasets and are not jointly evaluated.
- Model confidence values are not calibrated probabilities.
- The classification dataset does not provide patient identifiers, so patient-level separation cannot be guaranteed for that workflow.
- Do not expose the service to untrusted networks or upload identifiable patient data.

## Further reading

- [Architecture diagrams](docs/SYNAPSE_ARCHITECTURE_DIAGRAMS.md)
- [All architecture diagrams (PDF)](Diagram/00-all-project-diagrams.pdf)
- [Deployment diagram (PDF)](Diagram/02-deployment.pdf)
- [Project overview (PDF)](Synapse_2.0_Project_Overview.pdf)
- [Deployment guide](docs/DEPLOYMENT_GUIDE.md)
- [Dataset sources](docs/DATASET_SOURCES.md)
- [Final test report](reports/FINAL_TEST_REPORT.md)

---

<div align="center">
  <sub>AN ACADEMIC RESEARCH PROTOTYPE &nbsp;·&nbsp; NOT FOR CLINICAL USE</sub>
</div>
