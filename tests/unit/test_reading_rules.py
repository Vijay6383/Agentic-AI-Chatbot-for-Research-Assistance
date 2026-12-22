"""Rules of the reading that need neither Docling nor a process: what counts as text, how a
child is ended, what the type check follows, how a broken installation is told, the README."""

import os
import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.exc import OperationalError

from research_assistant.db.setup import is_connection_failure
from research_assistant.parsing import reader, setup_check
from research_assistant.parsing.model import Block, ParsedDocument, TableData

ROOT = Path(__file__).parents[2]


def parsed_with(*blocks: Block) -> ParsedDocument:
    return ParsedDocument(title="t", blocks=list(blocks), page_count=None, reader="docling")


# ---- the type check ------------------------------------------------------------------------


def test_mypy_neither_needs_nor_follows_docling_so_it_says_the_same_with_and_without_it():
    """The job ``checks`` has no Docling: its imports must not be errors there, and where it is
    installed they are not followed, so the result is the same in both."""
    settings = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    overrides = settings["tool"]["mypy"]["overrides"]
    covered = {
        module: override
        for override in overrides
        for module in override["module"]
        if override.get("ignore_missing_imports") and override.get("follow_imports") == "skip"
    }
    assert {"docling.*", "docling_core.*"} <= set(covered)
    assert {"pypdfium2", "pypdfium2.*"} <= set(covered)


# ---- what counts as text ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "block",
    [
        Block(kind="table", text="", page=None, table=TableData(["Only"], [], None)),  # one row
        Block(kind="table", text="", page=None, table=TableData(None, [], "Table 1: Sales")),
        Block(kind="table", text="", page=None, table=TableData(None, [["a"]], None)),
        Block(kind="paragraph", text="x", page=None),
    ],
)
def test_a_header_or_a_caption_is_text_too(block: Block):
    assert reader._has_text(parsed_with(block))


@pytest.mark.parametrize(
    "block",
    [
        Block(kind="table", text="", page=None, table=TableData([""], [[""]], None)),
        Block(kind="paragraph", text="  \n", page=None),
    ],
)
def test_nothing_is_not_text(block: Block):
    assert not reader._has_text(parsed_with(block))


# ---- ending a child on Linux -------------------------------------------------------------------


class FakeChild:
    pid = 4242

    def __init__(self, events: list[Any]) -> None:
        self.events = events

    def poll(self) -> int:
        self.events.append("poll")  # a child that has ended: reading its end frees its number
        return 0

    def kill(self) -> None:
        self.events.append("kill")

    def wait(self, timeout: float | None = None) -> int:
        self.events.append("wait")
        return 0


def test_on_linux_the_group_is_ended_before_the_child_is_waited_for_even_if_it_has_ended(
    monkeypatch: pytest.MonkeyPatch,
):
    """What a child started stays when the child itself crashed. The number of the group is the
    child's own only until it is waited for, so the group is ended first, in every case."""
    events: list[Any] = []
    monkeypatch.setattr(reader, "_WINDOWS", False)
    monkeypatch.setattr(
        os, "killpg", lambda pid, sig: events.append(("killpg", pid)), raising=False
    )
    monkeypatch.setattr(reader.signal, "SIGKILL", 9, raising=False)
    reader._end(FakeChild(events))  # type: ignore[arg-type]
    assert events[0] == ("killpg", 4242)
    assert "wait" in events and events.index("wait") > 0
    assert "poll" not in events[:1]


def test_a_scratch_folder_that_cannot_be_removed_at_once_is_removed_a_moment_later(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    """On Windows a folder cannot go while a process that has just ended still holds it. Silence
    about it (``ignore_cleanup_errors``) is how folders were left in the temporary folder."""
    import shutil

    folder = tmp_path / "reading-x"
    (folder / "inner").mkdir(parents=True)
    real, calls = shutil.rmtree, []

    def busy_twice(path: Any) -> None:
        calls.append(path)
        if len(calls) <= 2:
            raise PermissionError("in use")
        real(path)

    monkeypatch.setattr(reader.shutil, "rmtree", busy_twice)
    reader._remove_folder(str(folder), attempts=5, pause=0)
    assert len(calls) == 3 and not folder.exists()

    def always_busy(path: Any) -> None:
        raise PermissionError("in use: SECRET-NAME")

    folder.mkdir()
    monkeypatch.setattr(reader.shutil, "rmtree", always_busy)
    with caplog.at_level("WARNING"):
        reader._remove_folder(str(folder), attempts=3, pause=0)  # no error: a reading is done
    assert "could not be removed" in caplog.text and "SECRET-NAME" not in caplog.text


def test_no_unused_wait_is_left_in_the_reader():
    assert not hasattr(reader, "_END_WAIT")


# ---- a broken installation ----------------------------------------------------------------------


def test_the_check_of_the_installation_finds_a_missing_package_and_missing_models(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from research_assistant.parsing import setup_check

    monkeypatch.setattr(setup_check, "find_spec", lambda name: None)
    assert setup_check.docling_problem(tmp_path) == "package"
    monkeypatch.setattr(setup_check, "find_spec", lambda name: object())
    assert setup_check.docling_problem(tmp_path) == "models"  # nothing downloaded yet
    for needed in setup_check.NEEDED_FILES:
        path = tmp_path / "docling" / needed
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    assert setup_check.docling_problem(tmp_path) is None


def test_the_check_does_not_import_docling():
    import subprocess
    import sys

    code = (
        f"import sys; sys.path.insert(0, {str(ROOT / 'src')!r}); "
        "from research_assistant.parsing import setup_check; "
        "setup_check.docling_problem(__import__('pathlib').Path('.')); "
        "print([m for m in ('docling', 'torch') if m in sys.modules])"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert done.stdout.strip().endswith("[]"), done.stderr[-500:]


# ---- the README ----


def readme_section(title: str) -> str:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    match = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    assert match, title
    return match.group(1)


def test_the_steps_without_docker_download_the_models_of_docling_and_say_why():
    steps = readme_section("Start it without Docker")
    assert "uv run python docker/download_models.py --docling" in steps
    assert "offline" in steps and "`worker` extra" in steps
    assert "Today only the `api` and `ui` extras" not in steps


def test_the_readme_lists_word_files_and_what_the_first_docker_build_downloads():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert re.search(r"Upload a .*Word", text.split("## ")[1])
    docker = readme_section("Start it with Docker")
    assert "PyTorch" in docker and "Docling" in docker


@pytest.mark.parametrize(
    ("problem", "what", "has", "has_not"),
    [
        ("package", "The Docling package is missing", "uv sync --all-extras", "download_models"),
        ("models", "The models of Docling are missing", "download_models.py --docling", "uv sync"),
    ],
)
def test_the_message_names_only_the_step_that_is_needed_and_removes_nothing(
    problem: str, what: str, has: str, has_not: str
):
    message = setup_check.message_for(problem)
    assert what in message and has in message
    assert has_not not in message and "--extra worker" not in message
    assert message in " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())


@pytest.mark.parametrize("sqlstate", ["57P01", "57P02", "57P03"])
def test_a_postgres_that_shuts_down_or_starts_is_a_connection_failure(sqlstate: str):
    class Refused(Exception):
        pass

    error = Refused()
    error.sqlstate = sqlstate  # type: ignore[attr-defined]
    assert is_connection_failure(OperationalError("select 1", {}, error))


def test_a_query_that_fails_for_another_reason_is_not_a_connection_failure():
    class Failed(Exception):
        sqlstate = "57014"  # a query that was cancelled

    assert not is_connection_failure(OperationalError("select 1", {}, Failed()))
