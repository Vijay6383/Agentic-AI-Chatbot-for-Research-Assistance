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
# What to do. Neither command takes anything away: "uv sync" with one extra only would remove the
# packages of the API and the screen.
INSTALL = "Install the packages with: uv sync --all-extras"
DOWNLOAD = "Download them with: uv run python docker/download_models.py --docling"

PACKAGE = "package"  # the answers of ``docling_problem``
MODELS = "models"


def problem_and_step(problem: str | None) -> tuple[str, str]:
    """What is wrong and the one step that mends it, for ``PACKAGE``, ``MODELS`` or the name of
    the error of a package that cannot be imported."""
    if problem == MODELS:
        return "The models of Docling are missing", DOWNLOAD
    if problem == PACKAGE:
        return "The Docling package is missing", INSTALL
    return "A package that Docling needs is missing or broken", INSTALL


def message_for(problem: str | None) -> str:
    what, step = problem_and_step(problem)
    return f"{what}. {step}"


def docling_problem(models_dir: Path) -> str | None:
    """None when Docling and its models are there; "package" or "models" when not."""
    if find_spec("docling") is None:
        return PACKAGE
    folder = models_dir.expanduser() / MODELS_FOLDER
    if not all((folder / name).is_file() for name in NEEDED_FILES):
        return MODELS
    return None
