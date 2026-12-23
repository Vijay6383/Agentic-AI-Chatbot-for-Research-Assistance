"""Reading an uploaded file from the request body without ever holding more than the limit."""

from collections.abc import AsyncIterable
from typing import TYPE_CHECKING

from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import MultipartParser, parse_options_header

from research_assistant.errors import UserFacingError, file_too_big

if TYPE_CHECKING:
    from python_multipart.multipart import MultipartCallbacks

FILE_FIELD = "file"
# Room for the form's own boundaries and headers on top of the file.
_OVERHEAD_BYTES = 64 * 1024
_MEGABYTE = 1024 * 1024
# What a form writes in place of a character that would end the name too early.
_ESCAPED = {"%22": '"', "%0D": "\r", "%0A": "\n"}


class _Collector:
    """Receives the pieces the multipart parser finds. Keeps only the bytes of the file field."""

    def __init__(self, max_bytes: int, max_mb: int) -> None:
        self._max_bytes = max_bytes
        self._max_mb = max_mb
        self._field = bytearray()
        self._value = bytearray()
        self._headers: dict[str, bytes] = {}
        self._in_file = False
        self.filename: str | None = None
        self.data = bytearray()

    def callbacks(self) -> "MultipartCallbacks":
        return {
            "on_part_begin": self._part_begin,
            "on_header_field": lambda data, start, end: self._field.extend(data[start:end]),
            "on_header_value": lambda data, start, end: self._value.extend(data[start:end]),
            "on_header_end": self._header_end,
            "on_headers_finished": self._headers_finished,
            "on_part_data": self._part_data,
        }

    def _part_begin(self) -> None:
        self._headers = {}
        self._in_file = False

    def _header_end(self) -> None:
        # The value stays as it came: the library that takes it apart gives bytes back, and only
        # the name in it is known to be UTF-8.
        self._headers[self._field.decode("latin-1").lower()] = bytes(self._value)
        self._field.clear()
        self._value.clear()

    def _headers_finished(self) -> None:
        _, options = parse_options_header(self._headers.get("content-disposition"))
        name = options.get(b"name", b"").decode("utf-8", errors="replace")
        filename = options.get(b"filename")
        if name == FILE_FIELD and filename is not None and self.filename is None:
            self._in_file = True
            self.filename = _file_name(filename)

    def too_big(self) -> UserFacingError:
        """A new exception each time, so none is kept alive with its traceback."""
        return file_too_big(self._max_mb)

    def _part_data(self, data: bytes, start: int, end: int) -> None:
        if self._in_file:
            self.data.extend(data[start:end])
            if len(self.data) > self._max_bytes:
                raise self.too_big()


def _file_name(sent: bytes) -> str:
    name = sent.decode("utf-8", errors="replace")
    for escaped, character in _ESCAPED.items():
        name = name.replace(escaped, character)
    return name


async def read_upload(
    body: AsyncIterable[bytes],
    content_type: str,
    *,
    max_mb: int,
    declared_length: int | None = None,
) -> tuple[str, bytes]:
    """The filename and bytes of the form field "file".

    Reading stops as soon as the file is over the limit; the rest of the body is not read.
    """
    max_bytes = max_mb * _MEGABYTE
    collector = _Collector(max_bytes, max_mb)
    if declared_length is not None and declared_length > max_bytes + _OVERHEAD_BYTES:
        raise collector.too_big()
    mime, options = parse_options_header(content_type)
    if mime != b"multipart/form-data" or b"boundary" not in options:
        raise UserFacingError(
            f"Send the file as a form upload (multipart/form-data), field name '{FILE_FIELD}'.",
            status=415,
        )
    parser = MultipartParser(options[b"boundary"], collector.callbacks())
    try:
        received = 0
        async for piece in body:
            # Every byte counts, the form's own parts and anything after its end too.
            received += len(piece)
            if received > max_bytes + _OVERHEAD_BYTES:
                raise collector.too_big()
            parser.write(piece)
        parser.finalize()
    except MultipartParseError:
        raise UserFacingError("The upload could not be read. Try again.") from None
    if collector.filename is None:
        raise UserFacingError(f"Choose a file to upload (form field '{FILE_FIELD}').", status=422)
    return collector.filename, bytes(collector.data)
