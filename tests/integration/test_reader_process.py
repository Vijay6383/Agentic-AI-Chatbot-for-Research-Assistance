"""Reading in a child process: a child that hangs, crashes, is stopped in the middle or whose
parent dies is staged for real, with real processes. Nothing here needs Docling: the child is the
real one, except that its "docling" mode is replaced by what ``reader_child_stub.py`` does."""

import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pytest
from reading_support import (
    FIXTURES,
    PDF,
    WORD,
    alive,
    read_pids,
    use_stub,
    wait_until,
    wait_until_gone,
)

from research_assistant.errors import PermanentError
from research_assistant.parsing import reader

psutil = pytest.importorskip("psutil")
pytestmark = pytest.mark.real_reading  # the reader is not replaced by a quick stand-in here

WAIT = 30


class Stopped(Exception):
    """What a ``watch`` raises to end a reading: stands for a stop, a lost job, a deleted file."""


@pytest.fixture
def scratch_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The folder where the reader makes its temporary folders, so a test can see it is empty."""
    root = tmp_path / "temp"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    return root


@pytest.fixture
def pid_file(tmp_path: Path) -> Path:
    return tmp_path / "pids"


def assert_nothing_is_left(pid_file: Path, scratch_root: Path) -> None:
    wait_until_gone(pid_file)
    assert list(scratch_root.iterdir()) == []


def read_pdf(**options: Any) -> Any:
    seen: list[int] = []
    result = reader.read_document(
        FIXTURES / "tables.pdf", "tables.pdf", PDF, max_pages=1000, on_progress=seen.append,
        **options,
    )  # fmt: skip
    return result, seen


# ---- the child ends, with everything it started -------------------------------------------------


def test_a_child_that_hangs_is_ended_at_the_limit_with_the_process_it_started(
    monkeypatch: pytest.MonkeyPatch, pid_file: Path, scratch_root: Path
):
    use_stub(monkeypatch, "hang", pid_file)
    started = time.monotonic()
    with pytest.raises(reader.ChildFailed) as failure:
        reader.run_child({"mode": "docling"}, 2.0)
    assert failure.value.code == "timeout"
    assert time.monotonic() - started < 20
    assert_nothing_is_left(pid_file, scratch_root)


def test_a_reading_that_is_stopped_in_the_middle_ends_the_child_at_once(
    monkeypatch: pytest.MonkeyPatch, pid_file: Path, scratch_root: Path
):
    use_stub(monkeypatch, "slow", pid_file)
    seen: list[int] = []

    def watch() -> None:
        if seen:  # the child has said it is at 10 percent: now the stop comes
            raise Stopped

    with pytest.raises(Stopped):
        reader.run_child({"mode": "docling"}, 600, on_progress=seen.append, watch=watch)
    assert seen == [10]
    assert_nothing_is_left(pid_file, scratch_root)


def test_a_child_that_crashes_is_a_failure_and_leaves_nothing(
    monkeypatch: pytest.MonkeyPatch, pid_file: Path, scratch_root: Path
):
    use_stub(monkeypatch, "crash", pid_file)
    with pytest.raises(reader.ChildFailed) as failure:
        reader.run_child({"mode": "docling"}, 600)
    assert failure.value.code == "crash"
    assert list(scratch_root.iterdir()) == []


def test_a_child_that_sends_an_error_code_is_a_failure_with_that_code(
    monkeypatch: pytest.MonkeyPatch, pid_file: Path
):
    use_stub(monkeypatch, "broken", pid_file)
    with pytest.raises(reader.ChildFailed) as failure:
        reader.run_child({"mode": "docling"}, 600)
    assert failure.value.code == "failed"


def test_what_a_library_prints_cannot_break_the_channel(
    monkeypatch: pytest.MonkeyPatch, pid_file: Path
):
    use_stub(monkeypatch, "noisy", pid_file)
    result = reader.run_child({"mode": "docling"}, 600)
    assert result["title"] == "t" and result["blocks"] == []


def test_a_child_ends_by_itself_when_its_parent_dies(tmp_path: Path, pid_file: Path):
    """A worker that is killed (no chance to end anything) leaves no reader behind."""
    script = tmp_path / "parent.py"
    script.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "from research_assistant.parsing import reader\n"
        "sys.path.insert(0, sys.argv[2])\n"
        "from reading_support import stub_command\n"
        "reader.CHILD_COMMAND = stub_command('hang', Path(sys.argv[1]))\n"
        "reader.run_child({'mode': 'docling'}, 600)\n"
    )
    tests_folder = str(Path(__file__).parents[1])
    parent = subprocess.Popen([sys.executable, str(script), str(pid_file), tests_folder])
    try:
        wait_until(
            lambda: pid_file.exists() and len(read_pids(pid_file)) == 2, "the child to start"
        )
        child_pid, grandchild_pid = read_pids(pid_file)
        parent.kill()  # no chance to end anything
        parent.wait(WAIT)
        wait_until(lambda: not alive(child_pid), "the child to notice that its parent is gone")
    finally:
        parent.kill()
        for pid in read_pids(pid_file) if pid_file.exists() else []:
            if alive(pid):  # the process the stub started itself has no reason to end
                psutil.Process(pid).kill()


# ---- what the child gets and does not get -------------------------------------------------------


def test_the_child_gets_no_key_no_database_address_and_a_folder_of_its_own(
    monkeypatch: pytest.MonkeyPatch, pid_file: Path, scratch_root: Path
):
    secrets = {
        "GROQ_API_KEY": "gsk_secret",
        "TAVILY_API_KEY": "tvly-secret",
        "JWT_SECRET": "jwt-secret",
        "DATABASE_URL": "postgresql+psycopg://me:hunter2@db/x",
        "QDRANT_URL": "http://qdrant:6333",
        "HTTPS_PROXY": "http://proxy:3128",
        "AWS_SECRET_ACCESS_KEY": "aws-secret",
    }
    for name, value in secrets.items():
        monkeypatch.setenv(name, value)
    use_stub(monkeypatch, "environment", pid_file)
    result = reader.run_child({"mode": "docling"}, 600)
    assert not set(secrets) & set(result["names"])
    assert not any("hunter2" in name for name in result["names"])
    assert {"HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "MODELS_DIR", "PATH"} <= set(result["names"])
    assert Path(result["temp"]).parent == scratch_root  # its own temporary folder ...
    assert list(scratch_root.iterdir()) == []  # ... which is gone afterwards


# ---- the fallback to the plain reader -----------------------------------------------------------


@pytest.mark.parametrize("behavior", ["crash", "broken"])
def test_docling_crash_falls_back_to_plain_reader(
    monkeypatch: pytest.MonkeyPatch, pid_file: Path, scratch_root: Path, behavior: str
):
    use_stub(monkeypatch, behavior, pid_file)
    (parsed, note), seen = read_pdf()
    assert note == "Tables may be incomplete."
    assert parsed.reader == "plain" and parsed.page_count == 2
    assert [b.page for b in parsed.blocks] == [1, 2]
    assert seen[-1] == 100 and seen == sorted(set(seen))
    assert list(scratch_root.iterdir()) == []


def test_docling_that_runs_out_of_time_falls_back_to_plain_reader(
    monkeypatch: pytest.MonkeyPatch, pid_file: Path, scratch_root: Path
):
    use_stub(monkeypatch, "hang", pid_file)
    monkeypatch.setattr(reader, "BASE_SECONDS", 3)
    monkeypatch.setattr(reader, "SECONDS_PER_PAGE", 0)
    started = time.monotonic()
    (parsed, note), _ = read_pdf()
    assert (parsed.reader, note) == ("plain", "Tables may be incomplete.")
    assert time.monotonic() - started < 60
    assert_nothing_is_left(pid_file, scratch_root)


def test_the_fallback_has_the_same_time_limit_and_then_the_file_is_damaged(
    monkeypatch: pytest.MonkeyPatch, pid_file: Path, scratch_root: Path
):
    use_stub(monkeypatch, "hang_both", pid_file)
    monkeypatch.setattr(reader, "BASE_SECONDS", 3)
    monkeypatch.setattr(reader, "SECONDS_PER_PAGE", 0)
    with pytest.raises(PermanentError, match="damaged and can't be opened"):
        read_pdf()
    assert len(read_pids(pid_file)) == 4  # both tries started and were ended
    assert_nothing_is_left(pid_file, scratch_root)


def test_the_time_limit_is_120_seconds_and_3_for_each_page_for_every_try(
    monkeypatch: pytest.MonkeyPatch, pid_file: Path
):
    assert reader.time_limit(0) == 120 and reader.time_limit(100) == 420
    use_stub(monkeypatch, "broken", pid_file)
    limits: list[tuple[str, float]] = []
    real = reader.run_child

    def recording(request: dict[str, Any], limit: float, **options: Any) -> dict[str, Any]:
        limits.append((request["mode"], limit))
        return real(request, limit, **options)

    monkeypatch.setattr(reader, "run_child", recording)
    read_pdf()
    assert limits == [("probe", 120), ("docling", 126), ("plain", 126)]  # tables.pdf: 2 pages


def test_a_word_file_that_docling_cannot_read_is_damaged_and_has_no_fallback(
    monkeypatch: pytest.MonkeyPatch, pid_file: Path
):
    use_stub(monkeypatch, "crash", pid_file)
    with pytest.raises(PermanentError, match="damaged and can't be opened"):
        reader.read_document(
            FIXTURES / "tables.docx", "tables.docx", WORD, max_pages=1000, on_progress=print
        )


def test_a_stop_during_the_reading_reaches_the_caller_and_ends_the_child(
    monkeypatch: pytest.MonkeyPatch, pid_file: Path, scratch_root: Path
):
    use_stub(monkeypatch, "slow", pid_file)
    seen: list[int] = []

    def watch() -> None:
        if seen:
            raise Stopped

    with pytest.raises(Stopped):
        reader.read_document(
            FIXTURES / "tables.pdf", "t", PDF, max_pages=1000, on_progress=seen.append, watch=watch
        )
    assert_nothing_is_left(pid_file, scratch_root)


def test_no_text_of_a_document_is_logged_when_docling_fails(
    monkeypatch: pytest.MonkeyPatch, pid_file: Path, caplog: pytest.LogCaptureFixture
):
    use_stub(monkeypatch, "crash", pid_file)
    with caplog.at_level("DEBUG"):
        read_pdf()
    assert "Docling could not read a PDF (crash)" in caplog.text
    assert "Quarterly" not in caplog.text and "Alice" not in caplog.text
