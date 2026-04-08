# ── Base image ─────────────────────────────────────────────────────────────────
# Python 3.11 slim — small footprint, all standard library available
FROM python:3.11-slim

# ── System dependencies ────────────────────────────────────────────────────────
# curl   — used by Docker healthchecks
# git    — required by some LangChain/HuggingFace deps at install time
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ──────────────────────────────────────────────────────────
WORKDIR /app

# ── Python dependencies ────────────────────────────────────────────────────────
# Copy requirements first so Docker layer cache is reused when only
# source code changes (not dependencies).
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Application source ─────────────────────────────────────────────────────────
# Copy entire project. Individual services override specific directories
# via volume mounts in docker-compose.yml for hot-reload during development.
COPY . .

# ── Environment defaults ───────────────────────────────────────────────────────
# These are fallback values. Override in .env or docker-compose.yml environment
# block. Never put secrets here.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    QDRANT_URL=http://qdrant:6333 \
    LLM_PROVIDER=ollama \
    OLLAMA_MODEL=llama3.2

# ── Default command ────────────────────────────────────────────────────────────
# Overridden per-service in docker-compose.yml.
# Default runs the FastAPI API server.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]