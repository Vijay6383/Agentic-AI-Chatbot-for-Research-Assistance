"""Reading a document: which reader, the limits, the child process, and the fallback.

PDF, Word and Markdown files go to Docling, and every reading of an uploaded file (it comes from
a stranger) happens in a child process of its own (``child.py``) that has no keys and no database
address, and a time limit. A PDF is looked at first, in a child without Docling, for a password,
damage, its page count and how much text it has, so a file that cannot be read is refused at once.
When Docling fails, crashes or runs out of time on a PDF, the plain reader takes over (also in a
child) and the person is told that tables may be incomplete. Plain text is read in this process.

Both ``on_progress`` (the percent read: it only goes up, and 100 comes last) and ``watch`` (called
several times a second) run in the caller's thread. When ``watch`` raises, the child and all it
started are ended at once and the error goes on to the caller: that is how a stop of the worker,
a lost job or a deleted document reach a reading that takes minutes.
"""

import json
import logging
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO

from research_assistant.config import get_settings
from research_assistant.errors import PermanentError, UserFacingError, safe_reason
from research_assistant.parsing import child as child_codes
from research_assistant.parsing.model import ParsedDocument
from research_assistant.parsing.plain_reader import read_plain

logger = logging.getLogger(__name__)

SCANNED = "This PDF is scanned, so it has no readable text."
PASSWORD = "This PDF is password-protected. Remove the password and upload it again."
DAMAGED = "This file is damaged and can't be opened."
EMPTY = "This file has no text."
TABLES_NOTE = "Tables may be incomplete."

BASE_SECONDS = 120  # the time a document gets, plus SECONDS_PER_PAGE for each page of it
SECONDS_PER_PAGE = 3
SCANNED_BELOW = 20  # characters a page, on average
PAGES_PER_BATCH = 20  # a PDF is read this many pages at a time
TICK = 0.2  # how often the parent looks at the child, at the deadline and at ``watch``
_END_WAIT = 5.0  # how long a child that has answered may take to end by itself

# How a child is started. Tests replace it with a child that hangs, crashes or is stopped.
CHILD_COMMAND = [sys.executable, "-I", "-m", "research_assistant.parsing.child"]

_PDF = "application/pdf"
_WORD = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_MARKDOWN = "text/markdown"
# What a child keeps of the environment of the worker: where programs and libraries are. Keys,
# the database address, proxies and the like are not in it. The rest is made up in ``_environment``.
_KEPT_VARIABLES = (
    "PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT", "LANG", "LC_ALL",
    "LC_CTYPE", "LD_LIBRARY_PATH", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "CUDA_VISIBLE_DEVICES",
)  # fmt: skip


class ChildFailed(Exception):
    """The child did not answer: it crashed, ran out of time, or sent a code. ``code`` is one of
    the codes of ``child.py``, ``"timeout"`` or ``"crash"``."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


# ---- the child process -----------------------------------------------------------------------


def time_limit(pages: int) -> float:
    return BASE_SECONDS + SECONDS_PER_PAGE * pages


def _environment(scratch: str, models_dir: Path) -> dict[str, str]:
    environment = {name: os.environ[name] for name in _KEPT_VARIABLES if name in os.environ}
    environment.update(
        {
            # Everything a library might write goes to the scratch folder, which is removed.
            "TEMP": scratch, "TMP": scratch, "TMPDIR": scratch, "HOME": scratch,
            "USERPROFILE": scratch, "APPDATA": scratch, "LOCALAPPDATA": scratch,
            "XDG_CACHE_HOME": scratch, "MODELS_DIR": str(models_dir),
            # Nothing may be fetched: not a model, not what a file points at.
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1", "PYTHONUNBUFFERED": "1",
        }
    )  # fmt: skip
    return environment


def _group_options() -> dict[str, Any]:
    """So that the child and everything it starts can be ended together."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    return {"start_new_session": True}


def _end(process: subprocess.Popen[bytes]) -> None:
    """End the child and everything it started, and wait until it is gone."""
    if process.poll() is None:
        try:
            if sys.platform == "win32":
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    capture_output=True,
                    check=False,
                    timeout=30,
                )
            else:
                os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, subprocess.TimeoutExpired):
            pass
        process.kill()  # also when the group was not there
    process.wait()


def _pump(stream: BinaryIO, messages: "queue.Queue[dict[str, Any] | None]") -> None:
    """Read the lines the child sends. None marks the end of its output."""
    try:
        for line in stream:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if isinstance(message, dict):
                messages.put(message)
    except (OSError, ValueError):
        pass
    finally:
        messages.put(None)


def run_child(
    request: dict[str, Any],
    limit: float,
    *,
    on_progress: Callable[[int], None] | None = None,
    watch: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Run one request in a child process and return what it sends as its result.

    Raises ``ChildFailed`` when it sends an error, ends without a result ("crash") or takes longer
    than ``limit`` seconds ("timeout"), and whatever ``watch`` raises. In every case the child and
    its own children are gone, and so is its scratch folder, before this returns or raises."""
    settings = get_settings()
    request = {
        **request,
        "models_dir": str(settings.models_dir.expanduser()),
        "parent_pid": os.getpid(),  # the child ends when this process is gone
    }
    with tempfile.TemporaryDirectory(prefix="reading-", ignore_cleanup_errors=True) as scratch:
        process = subprocess.Popen(
            CHILD_COMMAND,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=_environment(scratch, settings.models_dir.expanduser()),
            cwd=scratch,
            **_group_options(),
        )
        assert process.stdin is not None and process.stdout is not None
        messages: queue.Queue[dict[str, Any] | None] = queue.Queue()
        pump = threading.Thread(target=_pump, args=(process.stdout, messages), daemon=True)
        pump.start()
        try:
            return _converse(process, request, messages, limit, on_progress, watch)
        finally:
            _end(process)
            pump.join(timeout=10)
            for stream in (process.stdin, process.stdout):
                try:
                    stream.close()
                except OSError:
                    pass


def _converse(
    process: subprocess.Popen[bytes],
    request: dict[str, Any],
    messages: "queue.Queue[dict[str, Any] | None]",
    limit: float,
    on_progress: Callable[[int], None] | None,
    watch: Callable[[], None] | None,
) -> dict[str, Any]:
    assert process.stdin is not None
    deadline = time.monotonic() + limit
    try:
        process.stdin.write(json.dumps(request).encode() + b"\n")
        process.stdin.flush()
        process.stdin.close()
    except OSError:
        raise ChildFailed("crash") from None
    answer: dict[str, Any] | None = None
    while answer is None:
        try:
            message = messages.get(timeout=TICK)
        except queue.Empty:
            message = {}
        if watch is not None:
            watch()
        if message is None:
            raise ChildFailed("crash")  # its output ended before an answer
        if "progress" in message and on_progress is not None:
            on_progress(int(message["progress"]))
        elif "result" in message or "error" in message:
            answer = message
        if answer is None and time.monotonic() > deadline:
            raise ChildFailed("timeout")
    if "error" in answer:
        raise ChildFailed(str(answer["error"]))
    result = answer["result"]
    assert isinstance(result, dict)
    return result


# ---- reading ---------------------------------------------------------------------------------


class _Rising:
    """Passes on only values that are higher than the last one."""

    def __init__(self, target: Callable[[int], None]) -> None:
        self._target = target
        self._last = -1

    def __call__(self, percent: int) -> None:
        percent = min(max(percent, 0), 100)
        if percent > self._last:
            self._last = percent
            self._target(percent)


def _has_text(parsed: ParsedDocument) -> bool:
    return any(
        block.text.strip() or (block.table is not None and any(any(r) for r in block.table.rows))
        for block in parsed.blocks
    )


def _child_error(error: ChildFailed) -> PermanentError | None:
    """The message for a code that is about the file itself (None for the codes that are about
    the reading, which a fallback may still help)."""
    if error.code == child_codes.PASSWORD:
        return PermanentError(PASSWORD)
    if error.code == child_codes.DAMAGED:
        return PermanentError(DAMAGED)
    return None


def read_document(
    path: Path,
    title: str,
    media_type: str,
    *,
    max_pages: int,
    on_progress: Callable[[int], None],
    watch: Callable[[], None] | None = None,
) -> tuple[ParsedDocument, str | None]:
    """Read a document. Returns it, and a note for the person (or None).

    Raises ``PermanentError`` with a message that says what to do next when the file cannot be
    used. ``watch`` is called often; what it raises ends the reading (see the top of this file)."""
    progress = _Rising(on_progress)
    if media_type == _PDF:
        parsed, note = _read_pdf(path, title, max_pages, progress, watch)
    elif media_type in (_WORD, _MARKDOWN):
        parsed, note = _read_with_docling(path, title, media_type, 0, progress, watch), None
    else:
        parsed, note = _read_text(path, title), None
    if not _has_text(parsed):
        raise PermanentError(EMPTY)
    progress(100)
    return parsed, note


def _read_text(path: Path, title: str) -> ParsedDocument:
    try:
        return read_plain(path, title)
    except UserFacingError as error:
        raise PermanentError(error.message) from None


def _read_with_docling(
    path: Path,
    title: str,
    media_type: str,
    pages: int,
    progress: Callable[[int], None],
    watch: Callable[[], None] | None,
) -> ParsedDocument:
    """Word and Markdown: Docling is the only reader, so a file it cannot read is damaged."""
    try:
        return _docling(path, title, media_type, pages, progress, watch)
    except ChildFailed as error:
        raise _child_error(error) or PermanentError(DAMAGED) from None


def _docling(
    path: Path,
    title: str,
    media_type: str,
    pages: int,
    progress: Callable[[int], None],
    watch: Callable[[], None] | None,
) -> ParsedDocument:
    request = {
        "mode": "docling",
        "path": str(path.resolve()),
        "title": title,
        "media_type": media_type,
        "pages_per_batch": PAGES_PER_BATCH,
    }
    result = run_child(request, time_limit(pages), on_progress=progress, watch=watch)
    return ParsedDocument.from_json(result)


def _read_pdf(
    path: Path,
    title: str,
    max_pages: int,
    progress: Callable[[int], None],
    watch: Callable[[], None] | None,
) -> tuple[ParsedDocument, str | None]:
    path_text = str(path.resolve())
    try:
        looked = run_child(
            {"mode": "probe", "path": path_text, "max_pages": max_pages},
            time_limit(0),
            watch=watch,
        )
    except ChildFailed as error:
        raise _child_error(error) or PermanentError(DAMAGED) from None
    pages = int(looked["pages"])
    if pages > max_pages:
        raise PermanentError(
            f"This file has more than {max_pages:,} pages. Split it and upload the parts."
        )
    if pages == 0:
        raise PermanentError(DAMAGED)
    if looked["characters"] < SCANNED_BELOW * pages:
        raise PermanentError(SCANNED)
    try:
        parsed = _docling(path, title, _PDF, pages, progress, watch)
        if _has_text(parsed):
            return parsed, None
        logger.warning("Docling found no text in a PDF that has text; the plain reader takes over")
    except ChildFailed as error:
        logger.warning("Docling could not read a PDF (%s); the plain reader takes over", error.code)
    except PermanentError:
        raise
    except Exception as error:  # a bad answer of the child: the plain reader is still there
        logger.warning("Docling gave an unusable answer (%s)", safe_reason(error))
    try:
        result = run_child(
            {"mode": "plain", "path": path_text, "title": title}, time_limit(pages), watch=watch
        )
    except ChildFailed as error:
        raise _child_error(error) or PermanentError(DAMAGED) from None
    return ParsedDocument.from_json(result), TABLES_NOTE
