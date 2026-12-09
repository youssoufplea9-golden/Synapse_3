# Deployment guide

## Prerequisites
- Docker Engine 24+ with Compose v2
- The repository includes trained checkpoints at `models/classification/model.pt` and `models/segmentation/model.pt`. If both are missing or incompatible, the stack can start but analysis returns HTTP 503 `models_unavailable`.
- Optional GPU: NVIDIA driver and the NVIDIA Container Toolkit

## First start
```bash
cp .env.example .env            # set POSTGRES_PASSWORD, adjust HTTP_PORT if 8080 is taken
docker compose up --build
```
Open `http://localhost:8080`. Check `http://localhost:8080/api/v1/health`: `status` is `ok` when the database and at least one model are loaded, `degraded` when no model is loaded.

Startup order is enforced by health checks: `db` -> `backend` -> `nginx` (and `frontend` -> `nginx`). `docker compose ps` shows each service's health.

## GPU
```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```
This builds the backend with CUDA PyTorch wheels and reserves one GPU. `GET /api/v1/models` reports the device in use. CPU is the default and the fallback.

## Configuration
All backend options are `SYNAPSE_*` variables (`.env.example`): `RETENTION_DAYS` (uploaded files and results are deleted after this many days; 0 keeps them until deleted), `MAX_UPLOAD_MB` (also raise `client_max_body_size` in `nginx/nginx.conf` if you go above 200), `DEVICE`, `CORS_ORIGINS`.

## Data and persistence
| Data | Location |
|---|---|
| Analysis records, model and dataset metadata | volume `pgdata` (PostgreSQL) |
| Uploaded scans and generated images | volume `mri_storage` |
| Model weights and evaluation reports | bind mounts `./models`, `./reports` (read-only) |

Back up `pgdata` and `mri_storage` together, for example `docker run --rm -v synapse_pgdata:/d -v "$PWD":/b alpine tar czf /b/pgdata.tgz -C /d .` (volume names are prefixed with the compose project name `synapse`).

## Updating models
The production checkpoints are versioned at `models/classification/model.pt` and `models/segmentation/model.pt`, so they are included when the repository is cloned. To distribute a new model with the project, replace the relevant checkpoint, update its evaluation report in `reports/`, and commit those files. Candidate checkpoints and datasets are not included.

For a running Compose deployment, replace the `.pt` file under `models/`, update the matching report, then run `docker compose restart backend`. The models directory is mounted read-only in the container; update the host files, not the container. The registry records each model's SHA-256, so results can be traced to the weights that produced them.

## Security notes
- There is no authentication. Keep the service on a private network or behind a VPN or an authenticating reverse proxy.
- Do not upload identifiable patient data. Uploaded files are stored unencrypted in the `mri_storage` volume.
- Only Nginx publishes a port; PostgreSQL is on an internal network.

## Troubleshooting
| Symptom | Cause and fix |
|---|---|
| Frontend says it cannot reach the API | The frontend and backend are separate processes in local development. Start the backend from the repository root, then check `http://localhost:8000/api/v1/health`; with Compose, check `http://localhost:8080/api/v1/health` and run `docker compose ps`. |
| Analyses return 503 `models_unavailable` | No weights loaded. Check `GET /api/v1/models` for the reason, add weights, restart the backend. |
| Analysis fails with HTTP 500 | Use the analysis ID shown in the UI to find the matching `Inference failed for ...` entry in the backend logs (`docker compose logs --tail=100 backend` with Compose). For local development, inspect the terminal running Uvicorn. |
| `POSTGRES_PASSWORD` error on `compose up` | `.env` is missing; copy `.env.example`. |
| Upload fails with 413 | File exceeds `SYNAPSE_MAX_UPLOAD_MB` or Nginx's `client_max_body_size`. |
| Backend unhealthy at first start | Model loading can take a while on CPU; the health check allows 40 s plus retries. See `docker compose logs backend`. |
| Port already in use | Change `HTTP_PORT` in `.env`. |
