"""Nothing in a file may cause a network request: a picture or a link that points at a server is
not followed, the models are only ever read from disk, and a missing model is not downloaded.
A server on this computer counts every request it gets."""

import http.server
import os
import stat
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import docx
import pytest
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import parse_xml
from reading_support import FIXTURES, MARKDOWN, PDF, WORD

from research_assistant.parsing import reader

pytestmark = pytest.mark.real_reading


class CountingServer:
    def __init__(self) -> None:
        self.requests: list[str] = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 (the name the server looks for)
                outer.requests.append(self.path)
                self.send_response(404)
                self.end_headers()

            do_HEAD = do_POST = do_GET  # noqa: N815

            def log_message(self, *args: object) -> None:
                pass

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.address = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def server() -> Iterator[CountingServer]:
    counting = CountingServer()
    yield counting
    counting.stop()


LINKED_PICTURE = """
<w:r xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
     xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
     xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
     xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"
     xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">
  <w:drawing><wp:inline><wp:extent cx="990000" cy="790000"/><wp:docPr id="1" name="p"/>
    <a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">
      <pic:pic><pic:nvPicPr><pic:cNvPr id="1" name="p"/><pic:cNvPicPr/></pic:nvPicPr>
        <pic:blipFill><a:blip r:link="{rid}"/></pic:blipFill>
        <pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="990000" cy="790000"/></a:xfrm>
          <a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>
    </a:graphicData></a:graphic></wp:inline></w:drawing>
</w:r>
"""


def word_file_that_points_at(address: str, path: Path) -> Path:
    document = docx.Document()
    document.add_heading("Linked", level=1)
    paragraph = document.add_paragraph("Some text before the links. ")
    link = document.part.relate_to(f"{address}/more.html", RT.HYPERLINK, is_external=True)
    picture = document.part.relate_to(f"{address}/logo.png", RT.IMAGE, is_external=True)
    paragraph._p.append(
        parse_xml(
            '<w:hyperlink xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            f'r:id="{link}"><w:r><w:t>a link</w:t></w:r></w:hyperlink>'
        )
    )
    paragraph._p.append(parse_xml(LINKED_PICTURE.format(rid=picture)))
    document.save(str(path))
    return path


def test_a_markdown_file_that_points_at_a_server_does_not_reach_it(
    server: CountingServer, tmp_path: Path
):
    path = tmp_path / "linked.md"
    path.write_text(
        f"# Linked\n\nA picture follows.\n\n![logo]({server.address}/logo.png)\n\n"
        f"Read [more]({server.address}/more.html) later.\n",
        encoding="utf-8",
    )
    parsed, _ = reader.read_document(path, "linked.md", MARKDOWN, max_pages=1000, on_progress=print)
    assert [b.text for b in parsed.blocks if b.kind == "heading"] == ["Linked"]
    assert [(b.kind, b.text) for b in parsed.blocks if b.kind != "heading"] == [
        ("paragraph", "A picture follows."),
        ("paragraph", "logo"),  # the picture is dropped, its description is text as a caption is
        ("paragraph", "Read more later."),  # the link is text; it is not followed
    ]
    assert server.requests == []


def test_a_word_file_that_points_at_a_server_does_not_reach_it(
    server: CountingServer, tmp_path: Path
):
    path = word_file_that_points_at(server.address, tmp_path / "linked.docx")
    parsed, _ = reader.read_document(path, "linked.docx", WORD, max_pages=1000, on_progress=print)
    assert any("Some text before the links" in b.text for b in parsed.blocks)  # it was read
    assert server.requests == []


def test_a_model_that_is_missing_is_not_downloaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    """No layout and table models in the folder: Docling fails, the plain reader takes over, and
    nothing is fetched (the folder stays empty)."""
    empty = tmp_path / "models"
    empty.mkdir()
    monkeypatch.setenv("MODELS_DIR", str(empty))
    from research_assistant.config import get_settings

    get_settings.cache_clear()
    with caplog.at_level("INFO"):
        parsed, note = reader.read_document(
            FIXTURES / "tables.pdf", "tables.pdf", PDF, max_pages=1000, on_progress=print
        )
    assert (parsed.reader, note) == ("plain", "Tables may be incomplete.")
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert errors and "download_models.py --docling" in errors[0]  # the log says what is wrong
    assert [path for path in empty.rglob("*") if path.is_file()] == []


def test_a_word_file_is_not_called_damaged_when_the_models_are_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    empty = tmp_path / "models"
    empty.mkdir()
    monkeypatch.setenv("MODELS_DIR", str(empty))
    from research_assistant.config import get_settings

    get_settings.cache_clear()
    with caplog.at_level("INFO"), pytest.raises(reader.ReaderUnavailable):
        reader.read_document(
            FIXTURES / "tables.docx", "tables.docx", WORD, max_pages=1000, on_progress=print
        )
    assert any(r.levelname == "ERROR" for r in caplog.records)


SHAPE = (
    '<w:r xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:drawing>'
    '<wp:inline xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">'
    '<wp:extent cx="914400" cy="914400"/><wp:docPr id="{n}" name="shape"/>'
    '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
    '<a:graphicData uri="http://schemas.microsoft.com/office/word/2010/wordprocessingShape">'
    '<wps:wsp xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape">'
    '<wps:spPr><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></wps:spPr><wps:bodyPr/></wps:wsp>'
    "</a:graphicData></a:graphic></wp:inline></w:drawing></w:r>"
)


def test_a_word_file_with_a_shape_never_starts_another_program(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Docling would start LibreOffice (``soffice``) to draw a shape, if it were on the PATH. A
    stand-in that writes a line each time it is started is put on the PATH."""
    office = tmp_path / "office"
    office.mkdir()
    started = office / "started.txt"
    if sys.platform == "win32":
        (office / "soffice.bat").write_text(
            f'@echo off\r\necho started>> "{started}"\r\nexit /b 1\r\n'
        )
    else:
        script = office / "soffice"
        script.write_text(f'#!/bin/sh\necho started >> "{started}"\nexit 1\n')
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", str(office) + os.pathsep + os.environ["PATH"])
    document = docx.Document()
    document.add_heading("Plan", 1)
    document.add_paragraph("Before the drawing.")
    for number in range(3):
        document.add_paragraph()._p.append(parse_xml(SHAPE.format(n=number + 1)))
    document.add_paragraph("After the drawing.")
    path = tmp_path / "drawing.docx"
    document.save(str(path))
    parsed, _ = reader.read_document(path, "drawing.docx", WORD, max_pages=1000, on_progress=print)
    assert [b.text for b in parsed.blocks] == ["Plan", "Before the drawing.", "After the drawing."]
    assert not started.exists(), started.read_text()  # not once
