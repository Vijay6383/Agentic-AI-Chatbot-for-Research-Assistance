"""Looking inside a Word file (a zip) from a stranger before anything opens it for real.

A zip can lie about its size, hold millions of entries, or be encrypted. Two checks cover it: the
number of entries is read from the end of the file, before the zip reader builds a list of them,
and the size counts the bytes that really come out of each entry, not what the entry claims.
"""

import io
import struct
import zipfile
import zlib
from pathlib import Path
from typing import BinaryIO

MAX_ENTRIES = 10_000
MAX_UNPACKED_BYTES = 500 * 1024 * 1024
WORD_PART = "word/document.xml"

_END_RECORD = b"PK\x05\x06"
_END_RECORD_SIZE = 22
_END_SEARCH = _END_RECORD_SIZE + 0xFFFF  # the record is followed by a comment of up to 64 KiB
_CHUNK = 1024 * 1024
# What the zip reader raises for a file that is not a good zip: a wrong signature or checksum
# (BadZipFile), a compression it does not know (NotImplementedError), a name it cannot decode
# (UnicodeDecodeError), an encrypted entry (RuntimeError), a broken stream (zlib.error, EOFError,
# OSError) or a value out of range (ValueError, OverflowError).
_ZIP_ERRORS = (
    zipfile.BadZipFile,
    NotImplementedError,
    UnicodeDecodeError,
    RuntimeError,
    EOFError,
    OSError,
    ValueError,
    OverflowError,
    struct.error,
    KeyError,
    zlib.error,
)


class BadWordFile(Exception):
    """The file is not a Word file that can be opened safely. Nothing here is shown to a person."""


def _entry_count(source: BinaryIO) -> int:
    """How many entries the zip says it has, from its end-of-directory record."""
    source.seek(0, io.SEEK_END)
    size = source.tell()
    source.seek(max(0, size - _END_SEARCH))
    tail = source.read()
    start = tail.rfind(_END_RECORD)
    if start < 0 or len(tail) - start < _END_RECORD_SIZE:
        raise BadWordFile("no end-of-directory record")
    total = struct.unpack_from("<H", tail, start + 10)[0]
    if total == 0xFFFF:  # the 64-bit extension: no Word file is made like that
        raise BadWordFile("too many entries")
    return int(total)


def _open(source: BinaryIO) -> zipfile.ZipFile:
    if _entry_count(source) > MAX_ENTRIES:
        raise BadWordFile("too many entries")
    source.seek(0)
    archive = zipfile.ZipFile(source)
    if len(archive.infolist()) > MAX_ENTRIES:
        raise BadWordFile("too many entries")
    return archive


def check_word_file(path: Path) -> None:
    """Raise ``BadWordFile`` unless ``path`` is a zip with a Word document in it that has at most
    ``MAX_ENTRIES`` entries and unpacks to at most ``MAX_UNPACKED_BYTES`` in total (every entry is
    read to the end, which also checks its checksum)."""
    try:
        with path.open("rb") as source, _open(source) as archive:
            if WORD_PART not in archive.namelist():
                raise BadWordFile("no document part")
            unpacked = 0
            for info in archive.infolist():
                with archive.open(info) as entry:
                    while chunk := entry.read(_CHUNK):
                        unpacked += len(chunk)
                        if unpacked > MAX_UNPACKED_BYTES:
                            raise BadWordFile("unpacks to too much")
    except BadWordFile:
        raise
    except _ZIP_ERRORS as error:
        raise BadWordFile(type(error).__name__) from None


def looks_like_word_file(data: bytes) -> bool:
    """Whether these bytes are a zip that holds ``word/document.xml``. Only the list of names is
    read, so this is cheap enough for an upload. False for anything that cannot be read."""
    if not data.startswith(b"PK"):
        return False
    try:
        with _open(io.BytesIO(data)) as archive:
            return WORD_PART in archive.namelist()
    except BadWordFile:
        return False
    except _ZIP_ERRORS:
        return False
