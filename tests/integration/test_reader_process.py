"""Reading in a child process: a child that hangs, crashes, is stopped in the middle or whose
parent dies is staged for real, with real processes. Nothing here needs Docling: the child is the
real one, except that its "docling" mode is replaced by what ``reader_child_stub.py`` does."""

import os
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
    record_modes,
    use_stub,
    wait_until,
    wait_until_gone,
)
from sqlalchemy.exc import OperationalError

from research_assistant.errors import PermanentError
from research_assistant.jobs.queue import LostJob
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
    # A parent that is killed cannot remove the folder it made for its child. It makes it in a
    # folder of this test (the real temporary folder would get one more each time).
    temp = tmp_path / "temp"
    temp.mkdir()
    environment = {**os.environ, "TMP": str(temp), "TEMP": str(temp), "TMPDIR": str(temp)}
    parent = subprocess.Popen(
        [sys.executable, str(script), str(pid_file), tests_folder], env=environment
    )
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


# ---- what a callback raises is not a bad answer of the child -----------------------------------

CALLBACK_ERRORS = [
    pytest.param(LostJob("the worker is stopping"), id="lost job"),
    pytest.param(Stopped("the document was deleted"), id="deleted document"),
    pytest.param(OperationalError("select 1", {}, Exception("connection refused")), id="database"),
]


@pytest.mark.parametrize("where", ["watch", "on_progress"])
@pytest.mark.parametrize("error", CALLBACK_ERRORS)
def test_what_a_callback_raises_once_leaves_the_reading_at_once_and_starts_no_second_child(
    monkeypatch: pytest.MonkeyPatch,
    pid_file: Path,
    scratch_root: Path,
    error: Exception,
    where: str,
):
    use_stub(monkeypatch, "slow", pid_file)
    modes = record_modes(monkeypatch)
    raised: list[int] = []

    def once(*_: Any) -> None:
        # once, in the reading itself, and when the stub runs its own process (one that is still
        # being started when the child is ended is not in the tree that is ended)
        started = pid_file.exists() and len(pid_file.read_text().split()) >= 2
        if "docling" in modes and started and not raised:
            raised.append(1)
            raise error

    options = {"watch": once} if where == "watch" else {}
    with pytest.raises(type(error)):
        reader.read_document(
            FIXTURES / "tables.pdf", "t", PDF, max_pages=1000,
            on_progress=once if where == "on_progress" else print, **options,
        )  # fmt: skip
    assert modes == ["probe", "docling"]  # no plain reader: the fallback is for bad answers only
    wait_until_gone(pid_file)  # the stub's own process is ended too
    assert list(scratch_root.iterdir()) == []


def test_an_answer_of_the_child_that_is_not_a_document_is_a_bad_answer_with_a_fallback(
    monkeypatch: pytest.MonkeyPatch, pid_file: Path, caplog: pytest.LogCaptureFixture
):
    """The one thing that goes to the plain reader besides a failure of the child itself."""
    use_stub(monkeypatch, "bad", pid_file)
    modes = record_modes(monkeypatch)
    with caplog.at_level("INFO"):
        (parsed, note), _ = read_pdf()
    assert (parsed.reader, note) == ("plain", "Tables may be incomplete.")
    assert modes == ["probe", "docling", "plain"]
    assert "KeyError" in caplog.text


# ---- the log says why a reading failed (the kind of error, never its text) ----------------------


@pytest.mark.parametrize(
    ("behavior", "expected"), [("broken", "failed (KeyError)"), ("crash", "crash")]
)
def test_the_log_has_the_code_and_the_kind_of_every_failure_of_a_child(
    monkeypatch: pytest.MonkeyPatch,
    pid_file: Path,
    caplog: pytest.LogCaptureFixture,
    behavior: str,
    expected: str,
):
    use_stub(monkeypatch, behavior, pid_file)
    with caplog.at_level("INFO"):
        read_pdf()
    child_lines = [r.getMessage() for r in caplog.records if "docling" in r.getMessage().lower()]
    assert any(expected in line for line in child_lines), caplog.text


def test_a_timeout_is_logged_as_a_timeout(
    monkeypatch: pytest.MonkeyPatch, pid_file: Path, caplog: pytest.LogCaptureFixture
):
    use_stub(monkeypatch, "hang", pid_file)
    monkeypatch.setattr(reader, "BASE_SECONDS", 2)
    monkeypatch.setattr(reader, "SECONDS_PER_PAGE", 0)
    with caplog.at_level("INFO"):
        read_pdf()
    assert "timeout" in caplog.text


def test_the_first_look_at_a_pdf_is_logged_when_it_fails(caplog: pytest.LogCaptureFixture):
    with caplog.at_level("INFO"), pytest.raises(PermanentError):
        reader.read_document(FIXTURES / "damaged.pdf", "d", PDF, max_pages=1000, on_progress=print)
    assert "probe" in caplog.text and "damaged" in caplog.text


def test_a_pdf_goes_to_the_plain_reader_when_docling_or_its_models_are_missing_and_the_log_says_so(
    monkeypatch: pytest.MonkeyPatch, pid_file: Path, caplog: pytest.LogCaptureFixture
):
    use_stub(monkeypatch, "setup", pid_file)
    with caplog.at_level("INFO"):
        (parsed, note), _ = read_pdf()
    assert (parsed.reader, note) == ("plain", "Tables may be incomplete.")
    errors = [r for r in caplog.records if r.levelname == "ERROR"]
    assert errors and "download_models.py --docling" in errors[0].getMessage()
    assert "(models)" in errors[0].getMessage()


@pytest.mark.parametrize("name", ["tables.docx", "tables.md"])
def test_a_word_or_markdown_file_is_not_called_damaged_when_docling_is_missing(
    monkeypatch: pytest.MonkeyPatch,
    pid_file: Path,
    caplog: pytest.LogCaptureFixture,
    name: str,
):
    use_stub(monkeypatch, "setup", pid_file)
    media = WORD if name.endswith("docx") else "text/markdown"
    with caplog.at_level("INFO"), pytest.raises(reader.ReaderUnavailable) as error:
        reader.read_document(FIXTURES / name, name, media, max_pages=1000, on_progress=print)
    assert not isinstance(error.value, PermanentError)  # the worker tries again, says "try again"
    assert any(r.levelname == "ERROR" for r in caplog.records)


def test_a_file_that_docling_itself_cannot_read_is_still_damaged_and_logged(
    monkeypatch: pytest.MonkeyPatch, pid_file: Path, caplog: pytest.LogCaptureFixture
):
    use_stub(monkeypatch, "broken", pid_file)
    with caplog.at_level("INFO"), pytest.raises(PermanentError, match="damaged and can't"):
        reader.read_document(FIXTURES / "tables.docx", "t", WORD, max_pages=1000, on_progress=print)
    assert "KeyError" in caplog.text


def test_a_result_that_is_not_an_object_is_a_bad_answer_with_a_fallback(
    monkeypatch: pytest.MonkeyPatch, pid_file: Path
):
    use_stub(monkeypatch, "not_an_object", pid_file)
    modes = record_modes(monkeypatch)
    (parsed, note), _ = read_pdf()
    assert (parsed.reader, note) == ("plain", "Tables may be incomplete.")
    assert modes == ["probe", "docling", "plain"]
