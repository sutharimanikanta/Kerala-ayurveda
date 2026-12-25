# syntax=docker/dockerfile:1

FROM node:20-alpine AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
ARG VITE_API_BASE_URL=
ENV VITE_API_BASE_URL=${VITE_API_BASE_URL}
RUN npm run build

FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=7860 \
    DATA_DIR=/data \
    HF_HOME=/data/.cache/huggingface \
    XDG_CACHE_HOME=/data/.cache \
    ANONYMIZED_TELEMETRY=False
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      libgomp1 \
      poppler-utils \
      tesseract-ocr \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 1000 app \
    && useradd --uid 1000 --gid 1000 --create-home --shell /usr/sbin/nologin app \
    && mkdir -p /data /app/frontend/dist \
    && chown -R 1000:1000 /data /app

COPY requirements-runtime.txt /tmp/requirements-runtime.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install \
      --index-url https://download.pytorch.org/whl/cpu \
      torch==2.2.1+cpu \
    && python -m pip install -r /tmp/requirements-runtime.txt \
    && rm /tmp/requirements-runtime.txt

COPY --from=frontend-builder --chown=1000:1000 /build/frontend/dist /app/frontend/dist
COPY --chown=1000:1000 compliance_rag /app/compliance_rag
COPY --chown=1000:1000 policy-packs /app/policy-packs
COPY --chown=1000:1000 api_main.py pyproject.toml /app/

USER 1000:1000
EXPOSE 7860
VOLUME ["/data"]
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
  CMD curl --fail --silent http://127.0.0.1:${PORT:-7860}/health/ready > /dev/null || exit 1

CMD ["sh", "-c", "exec uvicorn api_main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]
