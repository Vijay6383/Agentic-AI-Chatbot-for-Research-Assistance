import asyncio
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from research_assistant.api.upload import read_upload
from research_assistant.errors import UserFacingError

BOUNDARY = "xyz123"
CONTENT_TYPE = f"multipart/form-data; boundary={BOUNDARY}"
PIECE = 16 * 1024


def read(body: "Body", content_type: str, **options: Any) -> tuple[str, bytes]:
    return asyncio.run(read_upload(body, content_type, **options))


def form(filename: str, data: bytes, field: str = "file") -> bytes:
    return (
        (
            f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="{field}"; '
            f'filename="{filename}"\r\nContent-Type: text/plain\r\n\r\n'
        ).encode()
        + data
        + f"\r\n--{BOUNDARY}--\r\n".encode()
    )


class Body:
    """A request body in small pieces that counts how many pieces were taken."""

    def __init__(self, content: bytes) -> None:
        self.pieces = [content[i : i + PIECE] for i in range(0, len(content), PIECE)]
        self.taken = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for piece in self.pieces:
            self.taken += 1
            yield piece


def test_the_file_and_its_name_are_returned():
    body = Body(form("a b.txt", b"hello\r\nworld"))
    assert read(body, CONTENT_TYPE, max_mb=1) == ("a b.txt", b"hello\r\nworld")


def test_a_file_just_over_the_limit_is_refused_without_reading_the_rest():
    body = Body(form("big.bin", b"x" * (1024 * 1024 + 1)) + b"y" * 50 * 1024 * 1024)
    with pytest.raises(UserFacingError) as error:
        read(body, CONTENT_TYPE, max_mb=1)
    assert error.value.status == 413
    assert "1 MB" in error.value.message
    assert body.taken <= 1024 * 1024 // PIECE + 3  # about 65 pieces, out of over 3000


def test_a_file_exactly_at_the_limit_is_accepted():
    _, data = read(Body(form("a.bin", b"x" * 1024 * 1024)), CONTENT_TYPE, max_mb=1)
    assert len(data) == 1024 * 1024


def test_a_declared_length_far_over_the_limit_is_refused_before_reading():
    body = Body(form("a.txt", b"hi"))
    with pytest.raises(UserFacingError) as error:
        read(body, CONTENT_TYPE, max_mb=1, declared_length=60 * 1024 * 1024)
    assert error.value.status == 413
    assert body.taken == 0


def test_other_fields_are_ignored_and_a_missing_file_is_explained():
    with pytest.raises(UserFacingError, match="Choose a file") as error:
        read(Body(form("a.txt", b"hi", field="other")), CONTENT_TYPE, max_mb=1)
    assert error.value.status == 422


def test_a_body_that_is_not_a_form_is_refused():
    with pytest.raises(UserFacingError) as error:
        read(Body(b"plain"), "text/plain", max_mb=1)
    assert error.value.status == 415


def test_a_cut_off_form_is_refused_in_plain_words():
    with pytest.raises(UserFacingError):
        read(Body(form("a.txt", b"hello")[:-40]), CONTENT_TYPE, max_mb=1)


def empty_part(number: int) -> bytes:
    return (
        f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="f{number}"\r\n\r\n\r\n'
    ).encode()


@pytest.mark.parametrize("declared", [None, 1000])  # no Content-Length, or one that is too small
def test_bytes_after_the_final_boundary_are_counted(declared: int | None):
    body = Body(form("a.txt", b"hi") + b"y" * 60 * 1024 * 1024)
    with pytest.raises(UserFacingError) as error:
        read(body, CONTENT_TYPE, max_mb=1, declared_length=declared)
    assert error.value.status == 413
    assert body.taken <= (1024 * 1024 + 64 * 1024) // PIECE + 3


@pytest.mark.parametrize("declared", [None, 1000])
def test_endless_empty_parts_are_cut_off_at_the_limit(declared: int | None):
    body = Body(b"".join(empty_part(n) for n in range(150_000)))  # about 20 MB
    with pytest.raises(UserFacingError) as error:
        read(body, CONTENT_TYPE, max_mb=1, declared_length=declared)
    assert error.value.status == 413
    assert body.taken <= (1024 * 1024 + 64 * 1024) // PIECE + 3


NAMES = [
    "Résumé.pdf",
    "paper – final.pdf",
    "论文.pdf",
    "отчёт.docx",
    "🎲 rules.txt",
    'the "best".pdf',
]


@pytest.mark.parametrize("name", NAMES)
def test_a_name_keeps_all_its_letters(name: str):
    """As httpx sends it, which is what the screen uses, and as a browser does."""
    request = httpx.Request("POST", "http://api/documents", files={"file": (name, b"hi")})
    assert read(Body(request.read()), request.headers["content-type"], max_mb=1) == (name, b"hi")
    browser = Body(form(name.replace('"', "%22"), b"hi"))
    assert read(browser, CONTENT_TYPE, max_mb=1) == (name, b"hi")


def test_a_name_in_another_encoding_is_still_a_name():
    sent = form("NAME.txt", b"hi").replace(b"NAME", "Résumé".encode("latin-1"))
    assert read(Body(sent), CONTENT_TYPE, max_mb=1) == ("R\ufffdsum\ufffd.txt", b"hi")
