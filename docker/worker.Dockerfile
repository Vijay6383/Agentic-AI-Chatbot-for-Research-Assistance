# The worker: reads, chunks, embeds and indexes the uploaded files. Stages: uv (the installer),
# builder (packages and the program), models (the search models and Docling's layout and table
# models), runtime (what runs). Build from the project folder:
#   docker build -f docker/worker.Dockerfile .
# It has the packages of the "worker" extra (Docling, and PyTorch for the CPU) and not FastAPI.
FROM ghcr.io/astral-sh/uv:0.14.0 AS uv

FROM python:3.12-slim AS builder
COPY --from=uv /uv /bin/uv
# libgomp1: ONNX Runtime and PyTorch need the OpenMP library of the system. libglib2.0-0: the
# image libraries that Docling uses for pages.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1
WORKDIR /app
# The packages first, so changing the source code does not install them again. PyTorch comes
# from the CPU index that uv.lock names: the worker needs no graphics card.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --extra worker
# The program itself, installed as a copy (not linked to this folder). The package build
# reads README.md and LICENSE, so they have to be here.
COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable --extra worker

FROM builder AS models
ENV MODELS_DIR=/models \
    PATH="/opt/venv/bin:$PATH"
COPY docker/download_models.py ./docker/download_models.py
# The search models, and Docling's layout and table models (in /models/docling). Text
# recognition (OCR) is off, so its models are not downloaded.
RUN python docker/download_models.py --docling

FROM python:3.12-slim AS runtime
# fonts-liberation: a PDF may leave out its fonts (Arial, Times, Courier), and each page is drawn
# for Docling's layout model. With no fonts it sees boxes instead of letters, and headings and
# footnotes are lost. These fonts have the same widths as those three.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 fonts-liberation \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin app \
    && mkdir -p /data/files \
    && chown app /data/files
COPY --from=builder /opt/venv /opt/venv
COPY --from=models /models /models
# Models are read offline, by the worker and by the process that reads a file. The user can write
# only to the files folder and /tmp (each reading gets a temporary folder of its own).
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    MODELS_DIR=/models \
    HF_HUB_OFFLINE=1
# An absolute folder: the same one as the API, so both find the files of an upload.
ENV FILES_DIR=/data/files
# Made here, as root: a missing WORKDIR is made with the owner that USER names at that point,
# and the app must not be able to put a file where `python -m` would import it from.
WORKDIR /app
USER app
CMD ["python", "-m", "research_assistant.jobs.worker"]
