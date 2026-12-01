# Build context: repository root (the backend imports the shared `ml` package).
FROM python:3.11-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONPATH=/app
WORKDIR /app

# CPU wheels by default. For GPU, build with: --build-arg TORCH_INDEX_URL=  (empty -> default PyPI CUDA wheels)
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install torch torchvision ${TORCH_INDEX_URL:+--index-url ${TORCH_INDEX_URL}}

COPY backend/requirements.txt requirements-inference.txt ./
RUN pip install -r requirements.txt -r requirements-inference.txt

COPY backend ./backend
COPY ml ./ml

RUN useradd --create-home --uid 10001 synapse \
    && mkdir -p /app/data/storage /app/models /app/reports \
    && chown -R synapse:synapse /app/data
USER synapse

ENV SYNAPSE_STORAGE_DIR=/app/data/storage SYNAPSE_MODELS_DIR=/app/models SYNAPSE_REPORTS_DIR=/app/reports
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=4).status == 200 else 1)"
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
