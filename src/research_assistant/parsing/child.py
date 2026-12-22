"""The child process that reads one file. Started by ``reader.py``; nothing else runs it:

    python -I -m research_assistant.parsing.child

It reads one JSON request from its input, and sends back lines of JSON on a channel of its own:
``{"progress": n}`` while it works, then ``{"result": ...}`` or ``{"error": "<code>", "kind":
"<name of the class of the error>"}`` (the name, never the text of an error). A library
that prints (to the normal output) cannot break the channel, because the normal output is
pointed at the error output, which the parent throws away: no text of a document is ever logged.

It ends by itself when its parent goes away, so a worker that is killed leaves no reader behind.
It has no keys and no database address, and Docling is only imported in the mode that needs it.
"""

import json
import os
import sys
import threading
import time
from typing import Any, TextIO

import pypdfium2

from research_assistant.errors import UserFacingError
from research_assistant.parsing.model import ParsedDocument, clean_text
from research_assistant.parsing.plain_reader import read_plain
from research_assistant.parsing.setup_check import docling_problem
from research_assistant.parsing.word_zip import BadWordFile, check_word_file

# The codes that go back to the parent.
PASSWORD = "password"
DAMAGED = "damaged"
FAILED = "failed"  # Docling could not read it: the parent may try the plain reader
SETUP = "setup"  # Docling or its models are not there: nothing is wrong with the file


def _send(channel: TextIO, message: dict[str, Any]) -> None:
    channel.write(json.dumps(message, ensure_ascii=True) + "\n")
    channel.flush()


def _send_error(channel: TextIO, code: str, kind: str) -> None:
    """The code, and the name of the class of the error (never its text) for the log."""
    _send(channel, {"error": code, "kind": kind})


def _pdf_error(error: pypdfium2.PdfiumError) -> str:
    # 4 is PDFium's "password required or wrong" (FPDF_ERR_PASSWORD).
    return PASSWORD if getattr(error, "err_code", None) == 4 else DAMAGED


def _probe(request: dict[str, Any], channel: TextIO) -> None:
    """The page count (a file with too many pages is not read any further), then how much text
    there is."""
    try:
        pdf = pypdfium2.PdfDocument(request["path"])
    except pypdfium2.PdfiumError as error:
        _send_error(channel, _pdf_error(error), type(error).__name__)
        return
    try:
        pages = len(pdf)
        if pages > request["max_pages"]:  # not read any further
            _send(channel, {"result": {"pages": pages, "characters": 0}})
            return
        characters = 0
        for number in range(pages):
            page = pdf[number]
            try:
                text_page = page.get_textpage()
                try:
                    characters += len("".join(clean_text(text_page.get_text_range()).split()))
                finally:
                    text_page.close()
            finally:
                page.close()
        _send(channel, {"result": {"pages": pages, "characters": characters}})
    finally:
        pdf.close()


def _docling(request: dict[str, Any], channel: TextIO) -> None:
    from pathlib import Path

    problem = docling_problem(Path(request["models_dir"]))
    if problem is not None:  # not the fault of the file: it is not even looked at
        _send_error(channel, SETUP, problem)
        return
    if request["media_type"].endswith("wordprocessingml.document"):
        try:
            check_word_file(Path(request["path"]))
        except BadWordFile as error:
            _send_error(channel, DAMAGED, type(error).__name__)
            return
    try:
        from research_assistant.parsing.docling_reader import read_docling
    except Exception as error:
        # No file has been looked at here, so whatever goes wrong is the installation: a package
        # that is missing (ImportError), or a library that cannot be loaded (OSError).
        _send_error(channel, SETUP, type(error).__name__)
        return

    parsed = read_docling(
        Path(request["path"]),
        request["title"],
        request["media_type"],
        lambda percent: _send(channel, {"progress": percent}),
        models_dir=Path(request["models_dir"]),
        pages_per_batch=request["pages_per_batch"],
    )
    _send(channel, {"result": parsed.to_json()})


def _plain(request: dict[str, Any], channel: TextIO) -> None:
    from pathlib import Path

    try:
        parsed: ParsedDocument = read_plain(Path(request["path"]), request["title"])
    except pypdfium2.PdfiumError as error:
        _send_error(channel, _pdf_error(error), type(error).__name__)
        return
    except UserFacingError as error:
        _send_error(channel, DAMAGED, type(error).__name__)
        return
    _send(channel, {"result": parsed.to_json()})


_MODES = {"probe": _probe, "docling": _docling, "plain": _plain}


def _parent_is_alive(pid: int) -> bool:
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined,unused-ignore]
        handle = kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return False
        try:
            return bool(kernel32.WaitForSingleObject(handle, 0) == 258)  # WAIT_TIMEOUT
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _end_with_the_parent(pid: int) -> None:
    """End at once, whatever the main thread is doing, when the parent is gone: a worker that is
    killed leaves no reader behind. (Waiting for the input to close would be simpler, but a thread
    that waits on the input pipe makes Windows hang the main thread in its next DLL load.)"""
    while _parent_is_alive(pid):
        time.sleep(1.0)
    os._exit(3)


def main() -> None:
    # The channel is a copy of the real output; the real one now leads to the error output.
    channel = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
    os.dup2(2, 1)
    request = json.loads(sys.stdin.buffer.readline())
    threading.Thread(
        target=_end_with_the_parent, args=(int(request["parent_pid"]),), daemon=True
    ).start()
    try:
        _MODES[request["mode"]](request, channel)
    except Exception as error:  # the parent decides what happens next; the text stays here
        setup = isinstance(error, ImportError)  # Docling's own parts that are missing
        # DoclingFailed brings the name of the error that Docling raised.
        kind = getattr(error, "kind", type(error).__name__)
        _send_error(channel, SETUP if setup else FAILED, str(kind))
    channel.close()
    os._exit(0)  # not a normal exit: libraries that are slow to close would only be waited for


if __name__ == "__main__":
    main()
