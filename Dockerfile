FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SHEALTH_DEVICE=cpu

WORKDIR /app

# Runtime libs for Pillow/OpenCV/pydicom pipelines. Kept minimal; no GUI.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender1 libgomp1 bash curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# CPU-only torch wheels keep the image smaller and work on amd64 + arm64.
RUN pip install --upgrade pip \
    && pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt

# Baked-in code, packaged checkpoints (models/) and the sample pack
# (data/samples). Large raw/processed datasets are excluded by .dockerignore.
COPY . .

RUN chmod +x scripts/*.sh || true

EXPOSE 8501
CMD ["bash", "scripts/run_pipeline.sh"]
