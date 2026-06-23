# ── Base image ────────────────────────────────────────────────────────────────
# Python 3.11 slim keeps the image light while providing a recent runtime.
FROM python:3.11-slim

# ── System deps ───────────────────────────────────────────────────────────────
# libgomp1 is required by faiss-cpu for OpenMP parallelism.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Python deps ───────────────────────────────────────────────────────────────
# 1. INSTALL CPU-ONLY PYTORCH FIRST
# This prevents pip from downloading the massive 5GB+ CUDA binaries
RUN pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# 2. Copy requirements and install the rest
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Application code ──────────────────────────────────────────────────────────
COPY ingest.py .
COPY app/ ./app/

# Pre-download the embedding model so it is baked into the image and does not
# need to be fetched at runtime. This makes the container self-contained and
# avoids network calls during ingestion or API startup.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')"

# storage/ is intentionally NOT baked into the image.
# It must be mounted as a volume at runtime so that:
#  - the ingestion container can write the index there, and
#  - the API container can read it back.
VOLUME ["/app/storage"]

# Default command: start the API server.
# Override with `docker run … python ingest.py …` for ingestion.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]