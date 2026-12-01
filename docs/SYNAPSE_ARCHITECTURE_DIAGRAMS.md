# SYNAPSE 2.0 architecture diagrams

All diagrams are Mermaid and describe the code in this repository (names match modules, tables and compose services).
GitHub renders them natively. PDF exports for all 11 diagrams, including a combined PDF, are in the repository's `Diagram/` folder and linked from the README.

## 1. System architecture

```mermaid
flowchart LR
  user([Clinician or student<br/>in a browser]) --> nginx[Nginx gateway]
  nginx -->|/| fe[React + Vite SPA<br/>served by Nginx]
  nginx -->|/api, /docs| api[FastAPI backend]
  subgraph backend [Backend container]
    api --> val[Validation<br/>ml.preprocessing.io]
    val --> reg[ModelRegistry<br/>ml.inference.engine]
    reg --> cls[Classifier<br/>ResNet50 / EfficientNet-B0 / DenseNet121]
    reg --> seg[2D U-Net<br/>MONAI]
  end
  api --> pg[(PostgreSQL<br/>analyses, models, datasets)]
  api --> files[(mri_storage volume<br/>originals, preview, overlay, mask)]
  reg -.reads.-> weights[(models/*.pt<br/>read-only mount)]
  api -.reads.-> reports[(reports/*.json<br/>evaluation metrics)]
```

## 2. Deployment diagram

```mermaid
flowchart TB
  subgraph host [Docker host: CPU or NVIDIA GPU]
    subgraph edge [network: edge]
      nginx["nginx:1.27-alpine<br/>publishes HTTP_PORT:80"]
      fe["frontend<br/>nginx:1.27-alpine + static build"]
      be["backend<br/>python:3.11-slim + uvicorn :8000"]
    end
    subgraph data [network: data, internal]
      db["db<br/>postgres:16-alpine :5432"]
    end
    be --- data
    pgdata[("volume pgdata")] --- db
    st[("volume mri_storage")] --- be
    mw[/"bind mount ./models (ro)"/] --- be
    mr[/"bind mount ./reports (ro)"/] --- be
  end
  browser([Browser]) -->|HTTP| nginx
```

## 3. Component diagram

```mermaid
flowchart TB
  subgraph Frontend [frontend/src]
    pages["pages: Dashboard, Analyze, Results,<br/>History, Performance, About"]
    comps["components: Dropzone, Viewer, ConfidenceGauge,<br/>ProbabilityBars, ConfusionMatrix, ModelStatus"]
    apic["api.ts (fetch + XHR upload)"]
    pages --> comps
    pages --> apic
  end
  subgraph Backend [backend/app]
    routes["api/routes.py"]
    cfg["config.py (Settings)"]
    orm["models.py (SQLAlchemy)"]
    sto["services/storage.py<br/>retention + files"]
    rep["services/report.py"]
    rec["services/records.py<br/>model + dataset metadata"]
    main["main.py (create_app, lifespan)"]
    main --> routes
    main --> cfg
    routes --> orm
    routes --> sto
    routes --> rep
    main --> rec
  end
  subgraph ML [ml/]
    io["preprocessing/io.py<br/>JPG PNG DICOM NIfTI"]
    tr["preprocessing/transforms.py"]
    eng["inference/engine.py<br/>ModelRegistry"]
    cm["classification/model.py"]
    sm["segmentation/model.py"]
    eng --> cm
    eng --> sm
    eng --> tr
  end
  apic -->|REST /api/v1| routes
  routes --> io
  routes --> eng
```

## 4. Use case diagram

```mermaid
flowchart LR
  user([User])
  subgraph system [SYNAPSE 2.0]
    uc1([Upload MRI scan])
    uc2([View classification and confidence])
    uc3([View tumour segmentation overlay])
    uc4([Download report])
    uc5([Browse and search history])
    uc6([Delete an analysis])
    uc7([Review model performance])
    uc8([Read about limitations])
  end
  user --- uc1 & uc2 & uc3 & uc4 & uc5 & uc6 & uc7 & uc8
  uc1 -. includes .-> v([Validate file])
  uc2 -. extends .-> uc1
  uc3 -. extends .-> uc1
  admin([Operator]) --- t([Train and evaluate models])
  admin --- r([Run Docker deployment])
```

## 5. Class diagram

```mermaid
classDiagram
  class Settings {
    +database_url
    +storage_dir
    +models_dir
    +reports_dir
    +max_upload_mb
    +retention_days
    +device
  }
  class Analysis {
    +id : uuid
    +created_at
    +expires_at
    +filename
    +file_format
    +status
    +classification : JSON
    +segmentation : JSON
    +warnings : JSON
    +models_used : JSON
    +slice_index
    +inference_ms
  }
  class ModelRecord {
    +task
    +name
    +sha256
    +meta : JSON
    +metrics : JSON
  }
  class DatasetRecord {
    +name
    +task
    +source
    +license
    +num_samples
  }
  class MRIData {
    +volume : ndarray HxWxD
    +fmt
    +meta
    +depth
    +is_volume
  }
  class ModelRegistry {
    +load()
    +describe()
    +analyze(MRIData) InferenceResult
    +ready
  }
  class LoadedModel {
    +task
    +name
    +sha256
    +meta
    +module
  }
  class InferenceResult {
    +classification
    +segmentation
    +preview
    +overlay
    +mask
    +slice_index
    +warnings
  }
  ModelRegistry "1" o-- "0..2" LoadedModel
  ModelRegistry ..> MRIData : consumes
  ModelRegistry ..> InferenceResult : produces
  InferenceResult ..> Analysis : persisted as
  ModelRegistry ..> ModelRecord : synced at startup
```

## 6. Sequence diagram (POST /api/v1/analyze)

```mermaid
sequenceDiagram
  actor U as User
  participant F as Frontend
  participant N as Nginx
  participant B as FastAPI routes
  participant M as ModelRegistry
  participant D as PostgreSQL
  participant S as mri_storage
  U->>F: choose file, press Analyze scan
  F->>N: POST /api/v1/analyze (multipart, XHR progress)
  N->>B: proxy
  B->>B: extension, size limit, magic bytes
  alt invalid
    B-->>F: 415 / 413 / 400 / 422 with code and message
  else valid
    B->>S: write original
    B->>B: load_mri (decode, orient, validate)
    B->>M: analyze(MRIData) in thread pool
    M-->>B: InferenceResult
    B->>S: preview.png, overlay.png, mask.png
    B->>D: INSERT analyses (expires_at = now + retention)
    B-->>F: 201 AnalysisDetail
    F->>N: GET /api/v1/analyses/{id}/images/overlay
  end
```

## 7. Activity diagram

```mermaid
flowchart TD
  a([Start]) --> b{Models loaded?}
  b -- no --> b1[503 models_unavailable] --> z([End])
  b -- yes --> c{Supported extension?}
  c -- no --> c1[415] --> z
  c -- yes --> d{Within size limit and not empty?}
  d -- no --> d1[413 or 400] --> z
  d -- yes --> e{Magic bytes match format?}
  e -- no --> e1[422] --> z
  e -- yes --> f[Save original, decode, orient to axial]
  f --> g{Valid image?}
  g -- no --> g1[Delete files, 422] --> z
  g -- yes --> h[Segment every slice]
  h --> i[Pick slice with largest tumour<br/>or largest foreground]
  i --> j[Classify that slice]
  j --> k[Render preview, overlay, mask]
  k --> l{Inference error?}
  l -- yes --> l1[Store failed record, delete files, 500] --> z
  l -- no --> m[Store record and expiry] --> n[201 result] --> z
```

## 8. Data flow diagram (level 1)

```mermaid
flowchart LR
  user([User]) -- MRI file --> p1((1 Validate and decode))
  p1 -- axial volume --> p2((2 Segment))
  p2 -- masks and chosen slice --> p3((3 Classify))
  p3 -- labels and probabilities --> p4((4 Persist and render))
  p2 -- masks --> p4
  d1[(Model weights)] --> p2
  d1 --> p3
  p4 -- metadata --> d2[(PostgreSQL)]
  p4 -- images --> d3[(mri_storage)]
  d2 --> p5((5 Serve history, stats, reports))
  d3 --> p5
  d4[(reports/*.json)] --> p5
  p5 -- JSON, PNG, HTML --> user
  p6((6 Purge expired)) --> d2
  p6 --> d3
```

## 9. Entity relationship diagram

The tables are independent: `analyses.models_used` stores model names as JSON rather than a foreign key, so deleting or replacing a model never alters past results.

```mermaid
erDiagram
  ANALYSES {
    string id PK
    datetime created_at
    datetime expires_at
    string filename
    string file_format
    int file_size
    string status
    json classification
    json segmentation
    json warnings
    json models_used
    int slice_index
    int inference_ms
    text error
  }
  MODELS {
    int id PK
    string task
    string name
    string sha256 UK
    string path
    json meta
    json metrics
    datetime registered_at
  }
  DATASETS {
    int id PK
    string name UK
    string task
    string source
    string license
    int num_samples
    json details
    datetime registered_at
  }
```

## 10. Machine learning pipeline

```mermaid
flowchart LR
  dl["scripts/download_datasets.py<br/>Kaggle Brain Tumor MRI + MSD Task01"] --> ins[scripts/inspect_datasets.py]
  dl --> sp1["Classification splits<br/>dedupe, held-out Testing folder"]
  dl --> sp2["prepare_msd.py<br/>patient-level split, then 2D slices"]
  sp1 --> t1["train_classifier.py<br/>AMP, auto batch size, early stopping<br/>compare architectures"]
  sp2 --> t2["train_segmentation.py<br/>MONAI UNet, DiceCE loss"]
  t1 --> w1[(models/classification/model.pt)]
  t2 --> w2[(models/segmentation/model.pt)]
  w1 --> e1[evaluate_classifier.py]
  w2 --> e2[evaluate_segmentation.py]
  e1 --> r[(reports/*.json, *.png)]
  e2 --> r
  w1 & w2 --> srv[ModelRegistry in the backend]
  r --> perf[Model performance page]
```

## 11. Docker infrastructure

```mermaid
flowchart TB
  subgraph compose [docker compose]
    db["db<br/>healthcheck: pg_isready"]
    be["backend<br/>healthcheck: GET /api/v1/health"]
    fe["frontend<br/>healthcheck: wget /"]
    ng["nginx<br/>healthcheck: /nginx-health<br/>ports: HTTP_PORT:80"]
  end
  db -- service_healthy --> be
  be -- service_healthy --> ng
  fe -- service_healthy --> ng
  vol1[(pgdata)] --- db
  vol2[(mri_storage)] --- be
  bind1[/./models ro/] --- be
  bind2[/./reports ro/] --- be
  env[".env<br/>POSTGRES_*, SYNAPSE_*"] -.-> be
  env -.-> db
  gpu["docker-compose.gpu.yml<br/>NVIDIA device reservation,<br/>CUDA torch wheels"] -.override.-> be
```
