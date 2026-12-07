###############################################################################
# Photo-QA Agent
#
# Python 3.12-slim image running a Chainlit chat UI. Deploys NO models: the
# Layer 1 encoders (bge-base-en-v1.5, Qwen3-Embedding-0.6B) and the vision-language
# backends are reached over HTTP through LiteLLM (Intel® Inference Toolkit). No
# torch, no transformers — the Layer 1 classifier (category_router.py) is pure Python.
###############################################################################
FROM python:3.12-slim

# Proxy build args (needed for pip in proxied/air-gapped environments)
ARG http_proxy
ARG https_proxy
ARG HTTP_PROXY
ARG HTTPS_PROXY
ARG no_proxy
ARG NO_PROXY

# apt-get upgrade patches base-image OS packages flagged by the image scan
# to their fixed Debian versions.
RUN apt-get update && apt-get upgrade -y && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir --upgrade "pip>=26.2"

# Numeric UID/GID 10001 so runAsNonRoot can be verified (PSS restricted).
RUN groupadd -r -g 10001 appuser && useradd -r -u 10001 -g appuser -d /app appuser
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application source and the Chainlit config.
COPY .chainlit/ ./.chainlit/
COPY chainlit.md config.py category_router.py layer1.py gateway.py telemetry.py ui.py app.py main.py ./

# Chainlit copies its UI translations into .chainlit/translations/ on startup
# when they are missing. Seed them now so the root filesystem can be read-only
# at runtime (the chart sets readOnlyRootFilesystem). Uploads go to .files/,
# which the chart (and docker-compose.yml) mount as writable scratch.
RUN CHAINLIT_APP_ROOT=/app python -c "from chainlit.config import init_config; init_config()" \
    && rm -rf /app/.files && mkdir -p /app/.files \
    && chown -R appuser:appuser /app

ENV PYTHONUNBUFFERED=1 \
    HOME=/app \
    PORT=8084
USER 10001
EXPOSE 8084

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python3 -c "import os,urllib.request; urllib.request.urlopen('http://localhost:%s/health' % os.getenv('PORT','8084'))"

CMD ["python", "main.py"]
