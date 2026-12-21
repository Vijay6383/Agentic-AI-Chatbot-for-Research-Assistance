# The API. Stages: uv (the installer), builder (packages and the program), models (the
# embedding and reranking models), runtime (what runs). Build from the project folder:
#   docker build -f docker/api.Dockerfile .
FROM ghcr.io/astral-sh/uv:0.14.0 AS uv

FROM python:3.12-slim AS builder
COPY --from=uv /uv /bin/uv
# libgomp1: the models run on ONNX Runtime, which needs the OpenMP library of the system.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1
WORKDIR /app
# The packages first, so changing the source code does not install them again.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --extra api
# The program itself, installed as a copy (not linked to this folder). The package build
# reads README.md and LICENSE, so they have to be here.
COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable --extra api

FROM builder AS models
ENV MODELS_DIR=/models \
    PATH="/opt/venv/bin:$PATH"
COPY docker/download_models.py ./docker/download_models.py
RUN python docker/download_models.py

FROM python:3.12-slim AS runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin app \
    && mkdir -p /data/files \
    && chown app /data/files
COPY --from=builder /opt/venv /opt/venv
COPY --from=models /models /models
# Models are read offline. The user can write only to the files folder and /tmp.
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    MODELS_DIR=/models \
    HF_HUB_OFFLINE=1
# An absolute folder: in an installed copy a relative one would depend on the current folder.
ENV FILES_DIR=/data/files
# Made here, as root: a missing WORKDIR is made with the owner that USER names at that point,
# and the app must not be able to put a file where `python -m` would import it from.
WORKDIR /app
USER app
EXPOSE 8000
CMD ["uvicorn", "--factory", "research_assistant.api.app:create_app", "--host", "0.0.0.0", "--port", "8000"]
