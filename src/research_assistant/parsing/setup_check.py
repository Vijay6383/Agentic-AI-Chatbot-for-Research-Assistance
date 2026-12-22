"""Whether Docling and its models are there, found out without importing Docling (which takes
seconds and gigabytes): the worker checks it when it starts, and the child before it reads.

A broken installation is not the fault of a person's file, so it has a code of its own."""

from importlib.util import find_spec
from pathlib import Path

MODELS_FOLDER = "docling"  # inside the models folder, next to the search models
# What the reading needs from the download, relative to the folder of the models of Docling: the
# layout model and the accurate table model.
NEEDED_FILES = (
    "docling-project--docling-layout-heron/model.safetensors",
    "docling-project--docling-models/model_artifacts/tableformer/accurate/"
    "tableformer_accurate.safetensors",
)
HOW_TO_FIX = (
    "Install the packages of the worker (uv sync --extra worker) and download the models "
    "with: uv run python docker/download_models.py --docling"
)

PACKAGE = "package"  # the answers of ``docling_problem``
MODELS = "models"


def docling_problem(models_dir: Path) -> str | None:
    """None when Docling and its models are there; "package" or "models" when not."""
    if find_spec("docling") is None:
        return PACKAGE
    folder = models_dir.expanduser() / MODELS_FOLDER
    if not all((folder / name).is_file() for name in NEEDED_FILES):
        return MODELS
    return None
