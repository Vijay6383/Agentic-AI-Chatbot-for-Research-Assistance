"""A Word file is a zip from a stranger: it is looked at before anything opens it for real, and
every way a zip can be wrong gives the same answer ("not a Word file"), never an error."""

import io
import random
import struct
import zipfile
from pathlib import Path

import pytest

from research_assistant.documents.detect import detect_type
from research_assistant.errors import UserFacingError
from research_assistant.parsing import word_zip
from research_assistant.parsing.word_zip import BadWordFile, check_word_file, looks_like_word_file

GOOD = Path(__file__).parents[1] / "fixtures" / "documents" / "tables.docx"


def make_zip(entries: dict[str, bytes], compression: int = zipfile.ZIP_DEFLATED) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression) as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def write(tmp_path: Path, data: bytes) -> Path:
    path = tmp_path / "file.docx"
    path.write_bytes(data)
    return path


def encrypted() -> bytes:
    data = bytearray(make_zip({"word/document.xml": b"<w/>"}))
    for signature, offset in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):  # the flags, twice
        struct.pack_into("<H", data, data.index(signature) + offset, 0x1)  # "encrypted"
    return bytes(data)


def unknown_compression() -> bytes:
    data = bytearray(make_zip({"word/document.xml": b"<w/>"}, zipfile.ZIP_STORED))
    for signature, offset in ((b"PK\x03\x04", 8), (b"PK\x01\x02", 10)):  # the method, twice
        start = data.index(signature)
        struct.pack_into("<H", data, start + offset, 99)
    return bytes(data)


def bad_name() -> bytes:
    """An entry whose name is marked as UTF-8 and is not."""
    data = bytearray(make_zip({"word/document.xml": b"<w/>", "\u00e9\u00e9\u00e9": b"x"}))
    while (start := data.find("\u00e9\u00e9\u00e9".encode())) != -1:
        data[start : start + 6] = b"\xff\xfe\xfd\xfc\xfb\xfa"
    return bytes(data)


def many(count: int) -> bytes:
    entries = {f"f{n}.txt": b"" for n in range(count)}
    entries["word/document.xml"] = b"<w/>"
    return make_zip(entries, zipfile.ZIP_STORED)


BAD = {
    "not a zip": b"PK\x03\x04 this is not a zip at all",
    "cut short": GOOD.read_bytes()[:-30],
    "no document part": make_zip({"notes.txt": b"hello"}),
    "encrypted entry": encrypted(),
    "unknown compression": unknown_compression(),
    "name that is not UTF-8": bad_name(),
    "too many entries": many(word_zip.MAX_ENTRIES + 1),
}


def test_a_good_word_file_passes():
    check_word_file(GOOD)
    assert looks_like_word_file(GOOD.read_bytes())


@pytest.mark.parametrize("data", BAD.values(), ids=BAD.keys())
def test_every_way_a_zip_can_be_wrong_is_one_plain_answer_when_it_is_read(
    data: bytes, tmp_path: Path
):
    with pytest.raises(BadWordFile):
        check_word_file(write(tmp_path, data))


@pytest.mark.parametrize("data", BAD.values(), ids=BAD.keys())
def test_an_upload_like_that_never_gives_an_error(data: bytes):
    """Only the list of names is read at upload: an encrypted entry or an unknown compression is
    found when the file is read. Whatever the bytes are, the answer is a type or a message."""
    try:
        detected = detect_type(data, "report.docx")
    except UserFacingError:
        return
    assert detected in ("docx", "txt")


@pytest.mark.parametrize(
    "name", ["cut short", "no document part", "name that is not UTF-8", "too many entries"]
)
def test_an_upload_that_is_not_a_readable_zip_with_a_word_part_is_not_a_word_file(name: str):
    assert looks_like_word_file(BAD[name]) is False
    with pytest.raises(UserFacingError, match="not supported"):
        detect_type(BAD[name], "report.docx")


def test_the_number_of_entries_is_read_from_the_end_before_the_zip_is_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    path = write(tmp_path, many(word_zip.MAX_ENTRIES + 1))

    def never(*args: object, **kwargs: object) -> None:
        raise AssertionError("the zip reader was started for a file with too many entries")

    monkeypatch.setattr(word_zip.zipfile, "ZipFile", never)
    with pytest.raises(BadWordFile):
        check_word_file(path)


def test_the_limit_on_entries_allows_exactly_the_maximum(tmp_path: Path):
    check_word_file(write(tmp_path, many(word_zip.MAX_ENTRIES - 1)))  # plus the document part


def test_the_size_counts_what_really_comes_out_and_not_what_the_entry_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(word_zip, "MAX_UNPACKED_BYTES", 10_000)
    bomb = make_zip({"word/document.xml": b"<w/>", "padding.bin": b"\x00" * 50_000})
    assert len(bomb) < 1_000  # it is small as a file, and large unpacked
    with pytest.raises(BadWordFile):
        check_word_file(write(tmp_path, bomb))


def forged_directory(entries: int, claimed: int) -> bytes:
    """A zip made of a central directory of ``entries`` entries that says it has ``claimed``."""
    entry = struct.pack(
        "<4sHHHHHHLLLHHHHHLL", b"PK\x01\x02", 20, 20, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0
    )
    entry += b"a"
    directory = entry * entries
    end = struct.pack("<4sHHHHLLH", b"PK\x05\x06", 0, 0, claimed, claimed, len(directory), 0, 0)
    return directory + end


def test_a_file_with_200000_entries_that_says_it_has_one_is_refused_quickly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The zip reader would list every entry (seconds, hundreds of MB). The directory is
    compared with the number it claims before that, so the claim cannot hide the size."""
    import time

    def never(*args: object, **kwargs: object) -> None:
        raise AssertionError("the zip reader was started")

    monkeypatch.setattr(word_zip.zipfile, "ZipFile", never)
    path = write(tmp_path, forged_directory(200_000, claimed=1))
    started = time.monotonic()
    with pytest.raises(BadWordFile):
        check_word_file(path)
    assert time.monotonic() - started < 1.0
    assert looks_like_word_file(path.read_bytes()) is False


def with_a_64_bit_end_record(data: bytes, entries: int | None = None) -> bytes:
    """The same zip with the 64-bit end record and its locator in front of the usual end record,
    as some writers add them also when the sizes are small."""
    end = data.rfind(b"PK\x05\x06")
    total, size, offset = struct.unpack_from("<HLL", data, end + 10)
    total = total if entries is None else entries
    record = struct.pack(
        "<4sQHHLLQQQQ", b"PK\x06\x06", 44, 45, 45, 0, 0, total, total, size, offset
    )
    locator = struct.pack("<4sLQL", b"PK\x06\x07", 0, end, 1)
    return data[:end] + record + locator + data[end:]


def test_a_word_file_with_a_64_bit_end_record_is_accepted(tmp_path: Path):
    data = with_a_64_bit_end_record(GOOD.read_bytes())
    check_word_file(write(tmp_path, data))
    assert looks_like_word_file(data) is True


@pytest.mark.parametrize("claimed", [1, 200_000])
def test_the_limits_hold_for_a_64_bit_end_record_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, claimed: int
):
    def never(*args: object, **kwargs: object) -> None:
        raise AssertionError("the zip reader was started")

    monkeypatch.setattr(word_zip.zipfile, "ZipFile", never)
    # The usual record claims one entry; the 64-bit one, which the zip reader obeys, says more.
    data = with_a_64_bit_end_record(forged_directory(200_000, claimed=1), entries=claimed)
    with pytest.raises(BadWordFile):
        check_word_file(write(tmp_path, data))
    assert looks_like_word_file(data) is False


def record_64(entries: int, size: int, offset: int, extra: int = 0) -> bytes:
    """A 64-bit end record; ``extra`` bytes of "extensible data" follow it and belong to it."""
    return struct.pack(
        "<4sQHHLLQQQQ", b"PK\x06\x06", 44 + extra, 45, 45, 0, 0, entries, entries, size, offset
    )


def with_a_locator_that_names_another_record(entries: int) -> bytes:
    """A large directory, then its 64-bit record, which the locator names and the zip reader
    obeys. Hidden in that record's extensible data is a directory of one entry with a record of
    its own, which is the one that stands right in front of the locator."""
    large = forged_directory(entries, claimed=1)[:-22]
    small = forged_directory(1, claimed=1)[:-22]
    named_at = len(large)
    small_at = named_at + 56
    hidden = small + record_64(1, len(small), small_at)
    locator = struct.pack("<4sLQL", b"PK\x06\x07", 0, named_at, 1)
    end = struct.pack("<4sHHHHLLH", b"PK\x05\x06", 0, 0, 1, 1, len(small), small_at, 0)
    return large + record_64(entries, len(large), 0, extra=len(hidden)) + hidden + locator + end


def test_a_locator_that_names_another_record_is_refused_before_the_zip_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    data = with_a_locator_that_names_another_record(20_000)
    # The file does what it is meant to do: the zip reader would list the large directory.
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert len(archive.infolist()) == 20_000

    def never(*args: object, **kwargs: object) -> None:
        raise AssertionError("the zip reader was started")

    path = write(tmp_path, data)
    monkeypatch.setattr(word_zip.zipfile, "ZipFile", never)
    with pytest.raises(BadWordFile):
        check_word_file(path)
    assert looks_like_word_file(data) is False


def test_what_is_counted_is_what_the_zip_reader_reads_or_the_file_is_refused():
    """Damaged and doctored files: whenever the count is accepted, the zip reader must list that
    many entries (or refuse the file itself)."""
    good = make_zip({"word/document.xml": b"<a/>", "b": b"two"})
    end = good[-22:]
    zip_64 = with_a_64_bit_end_record(good)
    cases = [
        good,
        zip_64,
        b"prefix" * 9 + good,
        b"prefix" * 9 + zip_64,
        good[:-2] + struct.pack("<H", len(end)) + end,  # an end record inside the comment
        zip_64[:-2] + struct.pack("<H", len(end)) + end,
        good + b"trailing bytes",
        with_a_locator_that_names_another_record(3),
    ]
    pick = random.Random(1)
    for base in (good, zip_64):
        for _ in range(1500):
            data = bytearray(base)
            for _ in range(pick.randint(1, 3)):
                at = pick.randrange(max(0, len(data) - 130), len(data))
                data[at] = pick.choice([0, 1, 0x2C, 0xFF, pick.randrange(256)])
            cases.append(bytes(data))
    accepted = 0
    for data in cases:
        try:
            counted = word_zip._directory_entries(io.BytesIO(data))
        except word_zip._ZIP_ERRORS + (BadWordFile,):
            continue
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                listed = len(archive.infolist())
        except word_zip._ZIP_ERRORS:
            continue
        assert counted == listed, data.hex()
        accepted += 1
    assert accepted > 100  # the comparison was made, not only refusals


def test_a_directory_too_small_for_the_entries_it_claims_is_refused(tmp_path: Path):
    with pytest.raises(BadWordFile):
        check_word_file(write(tmp_path, forged_directory(1, claimed=500)))  # 500 x 46 bytes


def test_the_limits_are_the_agreed_ones():
    assert word_zip.MAX_ENTRIES == 10_000
    assert word_zip.MAX_UNPACKED_BYTES == 500 * 1024 * 1024
