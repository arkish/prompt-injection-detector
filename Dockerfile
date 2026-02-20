# ---------- Build stage ----------
FROM python:3.12-slim AS base

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential && \
    rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src/ src/

# Install core deps (no ML model to keep image small)
RUN pip install --no-cache-dir ".[ml]"

# ---------- Runtime ----------
FROM python:3.12-slim AS runtime

WORKDIR /app

COPY --from=base /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=base /usr/local/bin /usr/local/bin
COPY --from=base /app /app

# Pre-download model at build time for faster cold starts
RUN python -c "from prompt_guard.detector import MLClassifier; MLClassifier().load()" || true

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "prompt_guard.api:app", "--host", "0.0.0.0", "--port", "8000"]
