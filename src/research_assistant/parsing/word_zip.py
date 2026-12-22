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

_END_64 = b"PK\x06\x06"  # the 64-bit end record; its locator stands between it and the usual one
_END_64_SIZE = 56
_LOCATOR = struct.Struct("<4sLQL")  # signature, disk, offset of the 64-bit record, disks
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
    past ``MAX_ENTRIES`` + 1 and without keeping any of them.

    Where the directory is, is asked of the zip reader's own function for the end records, so
    that what is counted is what it will read: it looks at the end of the file, at a comment, at
    the 64-bit records and at data in front of the zip in ways of its own."""
    record = zipfile._EndRecData(source)  # type: ignore[attr-defined,unused-ignore]
    if record is None:
        raise BadWordFile("no end-of-directory record")
    signature, claimed, directory_size, location = record[0], record[4], record[5], record[9]
    if signature == _END_64:
        # The record that is obeyed is the one that the locator names, or the one in front of
        # the locator. Only a file in which they are the same place is accepted.
        source.seek(location + _END_64_SIZE)
        locator = source.read(_LOCATOR.size)
        if len(locator) < _LOCATOR.size or _LOCATOR.unpack(locator)[2] != location:
            raise BadWordFile("the 64-bit end record is not in front of its locator")
    if claimed * _DIRECTORY_ENTRY > directory_size:
        raise BadWordFile("the directory is too small for its entries")
    position = location - directory_size  # the directory ends where its end records start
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
