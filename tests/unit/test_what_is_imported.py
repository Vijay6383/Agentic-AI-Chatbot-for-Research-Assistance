"""What each process loads. Docling and PyTorch take seconds and gigabytes: only the child that
reads a file imports them, and only ``docling_reader.py`` names them. The worker's image has no
FastAPI, so the worker must not need it (or any other package of the API)."""

import re
import subprocess
import sys
from pathlib import Path

import pytest
from service_support import own_output

SRC = Path(__file__).parents[2] / "src" / "research_assistant"
HEAVY = ("docling", "docling_core", "torch", "torchvision", "rapidocr")


def run(code: str) -> str:
    """Run code in a clean Python (``-I``; the source folder is put on its path)."""
    code = f"import sys; sys.path.insert(0, {str(SRC.parent)!r})\n" + code
    done = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return own_output(done.stdout).strip()


@pytest.mark.parametrize(
    "module",
    [
        "research_assistant.api.app",
        "research_assistant.jobs.worker",
        "research_assistant.jobs.handlers",
        "research_assistant.parsing.reader",
        "research_assistant.parsing.child",
        "research_assistant.documents.service",
        "research_assistant.cli",
        "research_assistant.jobs.reindex",
    ],
)
def test_the_api_the_worker_and_the_reader_import_neither_docling_nor_torch(module: str):
    loaded = run(f"import sys, {module}\nprint(sorted(m for m in {HEAVY!r} if m in sys.modules))")
    assert loaded == "[]"


def test_the_worker_starts_without_fastapi_or_any_other_package_of_the_api():
    """Its image has the ``worker`` extra only. The packages of the API are made unimportable."""
    blocked = (
        "fastapi", "starlette", "uvicorn", "multipart", "python_multipart", "argon2", "jwt",
        "langgraph", "tavily",
    )  # fmt: skip
    code = f"""
import sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {blocked!r}:
            raise ImportError("blocked: " + name)
sys.meta_path.insert(0, Block())
import research_assistant.jobs.worker as worker
import research_assistant.cli, research_assistant.jobs.reindex  # the command runs there too
print("worker", worker.main.__name__)
"""
    assert run(code) == "worker main"


def test_only_docling_reader_py_imports_docling_or_torch():
    pattern = re.compile(r"^\s*(?:import|from)\s+(docling|docling_core|torch|torchvision)\b", re.M)
    offenders = [
        str(path.relative_to(SRC))
        for path in SRC.rglob("*.py")
        if path.name != "docling_reader.py" and pattern.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []
    assert pattern.search((SRC / "parsing" / "docling_reader.py").read_text(encoding="utf-8"))


def test_the_child_only_imports_docling_when_it_is_asked_to_read_with_it():
    code = """
import sys
from research_assistant.parsing import child
print("docling" in sys.modules, sorted(child._MODES))
"""
    assert run(code) == "False ['docling', 'plain', 'probe']"
