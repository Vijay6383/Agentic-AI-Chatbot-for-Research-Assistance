"""Make the test documents in ``tests/fixtures/documents/``. Run it again to remake them:

    uv run python tests/fixtures/make_documents.py

Everything is written here: the text is invented, the PDFs use the standard fonts that every
reader has (nothing is embedded, so no font licence applies) and contain no pictures. The Word
files come from python-docx's own empty template. The same report is made as PDF, Word and
Markdown, so the readers can be compared cell by cell; then one file per kind of bad file.
"""

import datetime
import hashlib
import io
import struct
import zipfile
from pathlib import Path

import docx

OUT = Path(__file__).parent / "documents"

TITLE = "Quarterly Report"
INTRO = "This report sums up sales and staffing for the year. All figures are invented."
SALES_HEADING = "Sales by region"
SALES_CAPTION = "Table 1: Sales by region"
SALES = [
    ["Region", "Q1", "Q2", "Total"],
    ["North", "120", "135", "255"],
    ["South", "98", "110", "208"],
    ["East", "143", "150", "293"],
    ["West", "87", "92", "179"],
]
SALES_NOTE = "Totals are in thousands of units."
STAFF_HEADING = "Staff"
STAFF = [
    ["Name", "Role", "Team", "Years"],
    ["Alice Moreau", "Analyst", "Finance", "4"],
    ["Ben Okafor", "Engineer", "Platform", "7"],
    ["Chandra Rao", "Designer", "Product", "3"],
    ["Dmitri Volkov", "Manager", "Operations", "11"],
    ["Elena Petrova", "Analyst", "Finance", "2"],
    ["Farid Haddad", "Engineer", "Platform", "5"],
]
CLOSING = "That is the end of the report."


# ---- PDF ---------------------------------------------------------------------------------------

_FONTS = {"regular": "Helvetica", "bold": "Helvetica-Bold", "italic": "Helvetica-Oblique"}


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class Page:
    """One page: text and lines are added with PDF's own coordinates (0,0 is bottom left)."""

    def __init__(self) -> None:
        self.ops: list[str] = []

    def text(self, x: float, y: float, size: float, text: str, style: str = "regular") -> None:
        font = {"regular": "F1", "bold": "F2", "italic": "F3"}[style]
        self.ops.append(f"BT /{font} {size} Tf {x} {y} Td ({_escape(text)}) Tj ET")

    def line(self, x1: float, y1: float, x2: float, y2: float) -> None:
        self.ops.append(f"0.7 w {x1} {y1} m {x2} {y2} l S")

    def box(self, x: float, y: float, width: float, height: float, grey: float) -> None:
        self.ops.append(f"{grey} g {x} {y} {width} {height} re f 0 g")

    def stream(self) -> bytes:
        return "\n".join(self.ops).encode("latin-1")


def _rc4(key: bytes, data: bytes) -> bytes:
    box = list(range(256))
    j = 0
    for i in range(256):
        j = (j + box[i] + key[i % len(key)]) % 256
        box[i], box[j] = box[j], box[i]
    out = bytearray()
    i = j = 0
    for byte in data:
        i = (i + 1) % 256
        j = (j + box[i]) % 256
        box[i], box[j] = box[j], box[i]
        out.append(byte ^ box[(box[i] + box[j]) % 256])
    return bytes(out)


_PAD = bytes.fromhex("28BF4E5E4E758A4164004E56FFFA01082E2E00B6D0683E802F0CA9FE6453697A")


def _write_pdf(pages: list[Page], password: str | None = None) -> bytes:
    """A PDF 1.4 file. With ``password`` it is encrypted (RC4, 40 bit) and needs it to open."""
    count = len(pages)
    kids = " ".join(f"{6 + 2 * n} 0 R" for n in range(count))
    # Objects 1 catalog, 2 pages, 3-5 fonts, then a page and its content for every page.
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {count} >>".encode(),
    ]
    for name in _FONTS.values():
        objects.append(
            f"<< /Type /Font /Subtype /Type1 /BaseFont /{name} /Encoding /WinAnsiEncoding >>".encode()  # noqa: E501
        )
    for number in range(count):
        objects.append(
            (
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font "
                f"<< /F1 3 0 R /F2 4 0 R /F3 5 0 R >> >> /Contents {7 + 2 * number} 0 R >>"
            ).encode()
        )
        objects.append(b"")  # the content, filled in below
    streams = {7 + 2 * n: page.stream() for n, page in enumerate(pages)}

    file_id = hashlib.md5(b"research-assistant test documents").digest()
    key = b""
    encrypt = b""
    if password is not None:
        owner = _rc4(hashlib.md5(_PAD).digest()[:5], (password.encode() + _PAD)[:32])
        permissions = struct.pack("<i", -4)
        key = hashlib.md5((password.encode() + _PAD)[:32] + owner + permissions + file_id).digest()[
            :5
        ]
        user = _rc4(key, _PAD)
        encrypt = (
            b"<< /Filter /Standard /V 1 /R 2 /P -4 /O <"
            + owner.hex().encode()
            + b"> /U <"
            + user.hex().encode()
            + b"> >>"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    all_objects = list(objects)
    for number, body in enumerate(all_objects, start=1):
        offsets.append(len(out))
        if number in streams:
            data = streams[number]
            if password is not None:
                object_key = hashlib.md5(
                    key + struct.pack("<I", number)[:3] + b"\x00\x00"
                ).digest()[: len(key) + 5]
                data = _rc4(object_key, data)
            body = b"<< /Length %d >>\nstream\n" % len(data) + data + b"\nendstream"
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    total = len(all_objects)
    if password is not None:
        total += 1
        offsets.append(len(out))
        out += b"%d 0 obj\n" % total + encrypt + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (total + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    trailer = f"trailer\n<< /Size {total + 1} /Root 1 0 R /ID [<{file_id.hex()}> <{file_id.hex()}>]"
    if password is not None:
        trailer += f" /Encrypt {total} 0 R"
    out += trailer.encode() + b" >>\nstartxref\n%d\n%%%%EOF\n" % xref
    return bytes(out)


def report_pages() -> list[Page]:
    """Page 1: title, text, a ruled table with a caption. Page 2: a table with no lines."""
    first, second = Page(), Page()
    first.text(72, 730, 20, TITLE, "bold")
    first.text(72, 695, 11, INTRO)
    first.text(72, 640, 14, SALES_HEADING, "bold")
    first.text(72, 612, 10, SALES_CAPTION, "italic")
    left, width, height, top = 72, 100, 24, 596
    for row, cells in enumerate(SALES):
        for column, cell in enumerate(cells):
            first.text(
                left + column * width + 8,
                top - (row + 1) * height + 8,
                11,
                cell,
                "bold" if row == 0 else "regular",
            )
    for row in range(len(SALES) + 1):
        first.line(left, top - row * height, left + 4 * width, top - row * height)
    for column in range(5):
        first.line(left + column * width, top, left + column * width, top - len(SALES) * height)
    first.text(72, top - len(SALES) * height - 30, 11, SALES_NOTE)

    second.text(72, 730, 14, STAFF_HEADING, "bold")
    for row, cells in enumerate(STAFF):
        for column, cell in enumerate(cells):
            second.text(
                72 + column * 120,
                700 - row * 16,
                10,
                cell,
                "bold" if row == 0 else "regular",
            )
    second.text(72, 700 - len(STAFF) * 16 - 8, 11, CLOSING)
    return [first, second]


def scanned_pages() -> list[Page]:
    """Pages that are only grey boxes, as a scan would be: no text to read at all."""
    pages = []
    for _ in range(2):
        page = Page()
        page.box(72, 600, 468, 100, 0.8)
        page.box(72, 450, 468, 100, 0.6)
        pages.append(page)
    return pages


# ---- Word and Markdown -------------------------------------------------------------------------


def _word_table(document: "docx.document.Document", rows: list[list[str]]) -> None:
    table = document.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    for r, cells in enumerate(rows):
        for c, value in enumerate(cells):
            table.cell(r, c).text = value
    for cell in table.rows[0].cells:  # a bold first row, as a person would make a header row
        for run in cell.paragraphs[0].runs:
            run.bold = True


def _set_fixed_properties(document: "docx.document.Document") -> None:
    properties = document.core_properties
    properties.author = "Test"
    properties.last_modified_by = "Test"
    properties.title = ""
    moment = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
    properties.created = properties.modified = properties.last_printed = moment


def _save(document: "docx.document.Document") -> bytes:
    _set_fixed_properties(document)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def report_docx() -> bytes:
    document = docx.Document()
    document.add_heading(TITLE, level=1)
    document.add_paragraph(INTRO)
    document.add_heading(SALES_HEADING, level=2)
    document.add_paragraph(SALES_CAPTION, style="Caption")
    _word_table(document, SALES)
    document.add_paragraph(SALES_NOTE)
    document.add_heading(STAFF_HEADING, level=2)
    _word_table(document, STAFF)
    document.add_paragraph(CLOSING)
    return _save(document)


def merged_docx() -> bytes:
    """A table whose first column has one cell over two rows."""
    document = docx.Document()
    document.add_heading("Cities", level=1)
    table = document.add_table(rows=4, cols=3)
    table.style = "Table Grid"
    rows = [["Region", "City", "Sales"], ["North", "Oslo", "10"], ["", "Bergen", "20"],
            ["South", "Rome", "30"]]  # fmt: skip
    for r, cells in enumerate(rows):
        for c, value in enumerate(cells):
            table.cell(r, c).text = value
    table.cell(1, 0).merge(table.cell(2, 0))
    return _save(document)


def empty_docx() -> bytes:
    document = docx.Document()
    document.add_paragraph("   ")
    return _save(document)


def _markdown_table(rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    lines += ["| " + " | ".join(row) + " |" for row in rows[1:]]
    return "\n".join(lines)


def report_markdown() -> str:
    return (
        f"# {TITLE}\n\n{INTRO}\n\n## {SALES_HEADING}\n\n{_markdown_table(SALES)}\n\n"
        f"{SALES_NOTE}\n\n"
        f"## {STAFF_HEADING}\n\n{_markdown_table(STAFF)}\n\n{CLOSING}\n"
    )


def with_links_markdown(address: str) -> str:
    """Markdown that points at ``address`` (a picture and a link): nothing may be fetched."""
    return (
        f"# Linked\n\nA picture follows.\n\n![logo]({address}/logo.png)\n\n"
        f"Read [more]({address}/more.html) later.\n"
    )


# ---- the files ---------------------------------------------------------------------------------


def make_all(out: Path = OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    report = _write_pdf(report_pages())
    (out / "tables.pdf").write_bytes(report)
    (out / "tables.docx").write_bytes(report_docx())
    (out / "tables.md").write_text(report_markdown(), encoding="utf-8", newline="\n")
    (out / "merged.docx").write_bytes(merged_docx())
    # One file for each kind of bad file.
    (out / "scanned.pdf").write_bytes(_write_pdf(scanned_pages()))
    (out / "protected.pdf").write_bytes(_write_pdf(report_pages(), password="secret"))
    (out / "damaged.pdf").write_bytes(report[: len(report) // 3] + b"\x00\xff garbage")
    docx_bytes = report_docx()
    (out / "damaged.docx").write_bytes(docx_bytes[: len(docx_bytes) // 2])
    (out / "empty.docx").write_bytes(empty_docx())
    (out / "empty.md").write_text("   \n\n\t\n", encoding="utf-8", newline="\n")
    with zipfile.ZipFile(io.BytesIO(docx_bytes)):  # the Word file must be a good zip
        pass


if __name__ == "__main__":
    make_all()
    for path in sorted(OUT.iterdir()):
        print(f"{path.name}: {path.stat().st_size} bytes")
