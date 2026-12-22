"""Looking inside a Word file (a zip) from a stranger before anything opens it for real.

A zip can lie about its size, hold millions of entries, or be encrypted. Two checks cover it: the
entries are counted by walking through the central directory (at most ``MAX_ENTRIES`` + 1 steps,
before the zip reader builds a list of them), and the size counts the bytes that really come out
of each entry, not what the entry claims.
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
# The 64-bit end record and, between it and the usual one, the record that says where it is.
_END_64 = struct.Struct("<4sQHHLLQQQQ")
_LOCATOR = b"PK\x06\x07"
_LOCATOR_SIZE = 20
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


_DIRECTORY_ENTRY = 46  # the bytes of an entry of the central directory, before its name


def _directory_entries(source: BinaryIO) -> int:
    """How many entries the central directory really has, counted by walking through it, never
    past ``MAX_ENTRIES`` + 1 and without keeping any of them. The count the zip claims is checked
    against what the directory can hold, so that a claim of one entry cannot hide a million."""
    source.seek(0, io.SEEK_END)
    size = source.tell()
    tail_start = max(0, size - _END_SEARCH)
    source.seek(tail_start)
    tail = source.read()
    start = tail.rfind(_END_RECORD)
    if start < 0 or len(tail) - start < _END_RECORD_SIZE:
        raise BadWordFile("no end-of-directory record")
    claimed, directory_size = struct.unpack_from("<HL", tail, start + 10)
    directory_end = tail_start + start  # the directory ends where its end records start
    locator = directory_end - _LOCATOR_SIZE
    if locator >= 0:
        source.seek(locator)
        if source.read(4) == _LOCATOR:
            # The zip reader obeys the 64-bit record when there is one, so the limits are held
            # against its numbers. It is looked for where the zip reader looks: right in front.
            directory_end = locator - _END_64.size
            if directory_end < 0:
                raise BadWordFile("no 64-bit end record")
            source.seek(directory_end)
            record = _END_64.unpack(source.read(_END_64.size))
            if record[0] != b"PK\x06\x06":
                raise BadWordFile("no 64-bit end record")
            claimed, directory_size = record[7], record[8]
    if claimed == 0xFFFF or directory_size == 0xFFFFFFFF:  # no 64-bit record says how many
        raise BadWordFile("too many entries")
    if claimed * _DIRECTORY_ENTRY > directory_size:
        raise BadWordFile("the directory is too small for its entries")
    position = directory_end - directory_size
    if position < 0:
        raise BadWordFile("the directory is outside the file")
    end = position + directory_size
    counted = 0
    while position < end:
        if counted >= MAX_ENTRIES + 1:
            raise BadWordFile("too many entries")
        source.seek(position)
        header = source.read(_DIRECTORY_ENTRY)
        if len(header) < _DIRECTORY_ENTRY or header[:4] != b"PK\x01\x02":
            raise BadWordFile("a bad entry in the directory")
        name, extra, comment = struct.unpack_from("<HHH", header, 28)
        position += _DIRECTORY_ENTRY + name + extra + comment
        counted += 1
    if counted != claimed:
        raise BadWordFile("the entries are not the number that is claimed")
    return counted


def _open(source: BinaryIO) -> zipfile.ZipFile:
    _directory_entries(source)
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
