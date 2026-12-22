"""What the tests of the readers share: the test documents, the tables they must give, and a
real child process that hangs, crashes or is stopped, with a way to see that nothing is left."""

import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from research_assistant.parsing import reader
from research_assistant.parsing.model import TableData

FIXTURES = Path(__file__).parent / "fixtures" / "documents"
STUB = Path(__file__).parent / "reader_child_stub.py"
BLOCKED_CHILD = Path(__file__).parent / "blocked_child.py"
PDF = "application/pdf"
WORD = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
MARKDOWN = "text/markdown"
MEDIA_TYPES = {"pdf": PDF, "docx": WORD, "md": MARKDOWN, "txt": "text/plain"}

# Written out here, not read from the script that makes the files: the tests check the files.
SALES_TABLE = TableData(
    header=["Region", "Q1", "Q2", "Total"],
    rows=[
        ["North", "120", "135", "255"],
        ["South", "98", "110", "208"],
        ["East", "143", "150", "293"],
        ["West", "87", "92", "179"],
    ],
    caption=None,  # the caption is checked on its own: Markdown has none
)
STAFF_TABLE = TableData(
    header=["Name", "Role", "Team", "Years"],
    rows=[
        ["Alice Moreau", "Analyst", "Finance", "4"],
        ["Ben Okafor", "Engineer", "Platform", "7"],
        ["Chandra Rao", "Designer", "Product", "3"],
        ["Dmitri Volkov", "Manager", "Operations", "11"],
        ["Elena Petrova", "Analyst", "Finance", "2"],
        ["Farid Haddad", "Engineer", "Platform", "5"],
    ],
    caption=None,
)
CAPTION = "Table 1: Sales by region"


def media_type(name: str) -> str:
    return MEDIA_TYPES[name.rsplit(".", 1)[1]]


def stub_command(behavior: str, pid_file: Path) -> list[str]:
    """A child that does what ``behavior`` says (see ``reader_child_stub.py``)."""
    return [sys.executable, "-I", str(STUB), behavior, str(pid_file)]


def read_pids(pid_file: Path) -> list[int]:
    return [int(part) for part in pid_file.read_text().split()]


def use_stub(monkeypatch: pytest.MonkeyPatch, behavior: str, pid_file: Path) -> None:
    """From now on the reading child is the stub (see ``stub_command``)."""
    monkeypatch.setattr(reader, "CHILD_COMMAND", stub_command(behavior, pid_file))


def record_modes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The modes of the children that are started from now on, in order (probe, docling, plain)."""
    modes: list[str] = []
    real = reader.run_child

    def recording(request: dict[str, Any], limit: float, **options: Any) -> dict[str, Any]:
        modes.append(request["mode"])
        return real(request, limit, **options)

    monkeypatch.setattr(reader, "run_child", recording)
    return modes


def alive(pid: int) -> bool:
    import psutil

    try:
        return bool(psutil.Process(pid).status() != psutil.STATUS_ZOMBIE)
    except psutil.NoSuchProcess:
        return False


def wait_until(condition: Callable[[], bool], what: str, seconds: float = 30) -> None:
    """Wait for the thing itself, with a deadline. Nothing here sleeps for a fixed time."""
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.02)


def wait_until_gone(pid_file: Path) -> None:
    pids = read_pids(pid_file)
    assert pids
    wait_until(lambda: not any(alive(pid) for pid in pids), "the processes to be gone")
