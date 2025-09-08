# syntax=docker/dockerfile:1

ARG PYTHON_IMAGE=python:3.11-slim
FROM ${PYTHON_IMAGE} AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# System deps for FAISS and numerical libs
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      build-essential \
      git \
      curl \
      libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy only requirements first for better layer caching
COPY requirements.txt ./

# Install PyTorch CPU wheels first (faster/more reliable than transitive)
RUN pip install --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch torchvision torchaudio && \
    pip install --no-cache-dir -r requirements.txt

# Create runtime dirs
RUN mkdir -p /app/src /app/scripts /app/data/docs /app/indices/faiss /app/models

# Copy source code
COPY src ./src
COPY scripts ./scripts
COPY .env.example ./.env  \
    || true

# Expose Streamlit port
EXPOSE 8501

# Helpful defaults; override at runtime as needed
ENV INDEX_DIR=/app/indices/faiss \
    DOCS_DIR=/app/data/docs \
    MODELS_DIR=/app/models \
    APP_TITLE="SonoBot — Markdown RAG"

# Streams logs to stdout
ENV STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Persist data/models by default (optional; can also use bind mounts)
VOLUME ["/app/data", "/app/indices", "/app/models"]

# Default command runs the Streamlit app
CMD ["streamlit", "run", "src/sonobot/app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]

