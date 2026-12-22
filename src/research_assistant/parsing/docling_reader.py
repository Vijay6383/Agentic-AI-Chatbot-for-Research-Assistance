"""The Docling reader: headings, page numbers and tables cell by cell, from PDF, Word and Markdown.

This is the only file that imports Docling and PyTorch, and it is only imported in the child
process that does the reading (``parsing/child.py``), so the API and the worker never load them.
Layout and table models come from ``<models folder>/docling`` and are loaded offline; text
recognition (OCR) is off and its models are never downloaded.
"""

import gc
import io
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pypdfium2
from docling.backend import md_backend, msword_backend
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.backend_options import MarkdownBackendOptions
from docling.datamodel.base_models import ConversionStatus, DocumentStream, InputFormat
from docling.datamodel.pipeline_options import (
    HeadingHierarchyOptions,
    PdfPipelineOptions,
    TableFormerMode,
    TableStructureOptions,
)
from docling.document_converter import (
    DocumentConverter,
    MarkdownFormatOption,
    PdfFormatOption,
)
from docling.utils.model_downloader import download_models
from docling.utils.text_decoding import decode_text
from docling_core.types.doc.document import ContentLayer, DoclingDocument
from docling_core.types.doc.items.code import CodeItem
from docling_core.types.doc.items.group import InlineGroup
from docling_core.types.doc.items.picture.picture import PictureItem
from docling_core.types.doc.items.table.table import TableItem
from docling_core.types.doc.items.table.table_data import RichTableCell
from docling_core.types.doc.items.text import ListItem, SectionHeaderItem, TitleItem
from docling_core.types.doc.labels import DocItemLabel

from research_assistant.config import get_settings
from research_assistant.parsing.model import Block, ParsedDocument, TableData, clean_text
from research_assistant.parsing.reader import PAGES_PER_BATCH
from research_assistant.parsing.setup_check import MODELS_FOLDER

_PDF = "application/pdf"
_WORD = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_MARKDOWN = "text/markdown"
# What is left out: pictures (their captions stay), and the furniture of a page.
_DROPPED_LABELS = {DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER}
# The footnotes and endnotes of a Word file are in the layer of the furniture, with its headers.
_LAYERS = {ContentLayer.BODY, ContentLayer.FURNITURE}
_TABLE_CAPTION = re.compile(r"^Table\s+\w+\s*[.:\u2013\u2014-]", re.IGNORECASE)

_converters: dict[Path, DocumentConverter] = {}


class DoclingFailed(Exception):
    """Docling could not read the file (or only some of it). Its text is never shown; ``kind`` is
    the name of the class of the error that Docling raised, for the log."""

    def __init__(self, reason: str, kind: str = "DoclingFailed") -> None:
        super().__init__(reason)
        self.kind = kind


def docling_models_dir(models_dir: Path | None = None) -> Path:
    return (models_dir or get_settings().models_dir).expanduser() / MODELS_FOLDER


def download_docling_models(models_dir: Path | None = None) -> Path:
    """Download the layout and table models (nothing happens when they are there already)."""
    target = docling_models_dir(models_dir)
    download_models(
        target,
        with_layout=True,
        with_tableformer=True,
        with_tableformer_v2=False,
        with_form_field_classifier=False,
        with_code_formula=False,
        with_picture_classifier=False,
        with_rapidocr=False,
    )
    return target


def _no_other_program() -> None:
    """Docling draws the shapes of a Word file by converting the file with LibreOffice, a program
    that it starts when it finds one on the PATH (in a group of its own, which a time limit or a
    stop does not reach). Pictures are dropped here anyway, so it is never needed: switch it off,
    and the text around a shape is read as before."""
    msword_backend.get_docx_to_pdf_converter = lambda: None


def _converter(models_dir: Path | None) -> DocumentConverter:
    _no_other_program()
    artifacts = docling_models_dir(models_dir)
    converter = _converters.get(artifacts)
    if converter is None:
        pdf_options = PdfPipelineOptions(
            do_ocr=False,
            do_table_structure=True,
            table_structure_options=TableStructureOptions(mode=TableFormerMode.ACCURATE),
            # Levels of headings come from the outline of the PDF, from numbering and from style
            # (the font size). The style is judged within one batch of pages: in a file of more
            # than one batch, an unnumbered heading may get another level in another batch.
            heading_hierarchy_options=HeadingHierarchyOptions(enabled=True),
            generate_page_images=False,
            generate_picture_images=False,
            accelerator_options=AcceleratorOptions(device="cpu"),
            enable_remote_services=False,
            allow_external_plugins=False,
            artifacts_path=artifacts,
        )
        converter = DocumentConverter(
            allowed_formats=[InputFormat.PDF, InputFormat.DOCX, InputFormat.MD],
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options),
                # Pictures and links are never fetched, whatever the file points at.
                InputFormat.MD: MarkdownFormatOption(
                    backend_options=MarkdownBackendOptions(
                        fetch_images=False, enable_remote_fetch=False, enable_local_fetch=False
                    )
                ),
            },
        )
        _converters[artifacts] = converter
    return converter


def read_docling(
    path: Path,
    title: str,
    media_type: str,
    on_progress: Callable[[int], None],
    *,
    models_dir: Path | None = None,
    pages_per_batch: int = PAGES_PER_BATCH,
) -> ParsedDocument:
    """Read a PDF, Word or Markdown file. ``on_progress`` gets the percent read, going up, and
    only a PDF reports before the end; the last value, 100, is the caller's to send. Raises
    ``DoclingFailed`` when Docling cannot read the file, and ``ImportError`` when a package that
    it needs cannot be imported, which is not the fault of the file."""
    try:
        if media_type == _PDF:
            return _read_pdf(path, title, on_progress, models_dir, pages_per_batch)
        return _read_other(path, title, media_type, models_dir)
    except DoclingFailed:
        raise
    except Exception as error:
        missing = _import_error(error)
        if missing is not None:
            raise missing from None
        kind = type(error).__name__
        raise DoclingFailed(kind, kind) from None


def _import_error(error: BaseException) -> ImportError | None:
    """The failed import behind an error, if there is one: Docling loads most of its parts only
    when it first needs them, and wraps what they raise."""
    node: BaseException | None = error
    seen: set[int] = set()
    while node is not None and id(node) not in seen:
        if isinstance(node, ImportError):
            return node
        seen.add(id(node))
        node = node.__cause__ or (None if node.__suppress_context__ else node.__context__)
    return None


def _read_pdf(
    path: Path,
    title: str,
    on_progress: Callable[[int], None],
    models_dir: Path | None,
    pages_per_batch: int,
) -> ParsedDocument:
    converter = _converter(models_dir)
    data = path.read_bytes()
    pdf = pypdfium2.PdfDocument(data)
    try:
        pages = len(pdf)
    finally:
        pdf.close()
    blocks: list[Block] = []
    for first in range(1, pages + 1, pages_per_batch):
        last = min(first + pages_per_batch - 1, pages)
        # The stored file has no extension, and Docling would tell a PDF by its first bytes, so a
        # PDF that starts with white space would not be one. It is named instead.
        source = DocumentStream(name="document.pdf", stream=io.BytesIO(data))
        result = converter.convert(source, page_range=(first, last))
        if result.status != ConversionStatus.SUCCESS:
            raise DoclingFailed(f"status {result.status.value}")
        blocks += _blocks(result.document, markdown=False)
        del result
        gc.collect()
        on_progress(min(99, last * 100 // pages))
    return ParsedDocument(title=title, blocks=blocks, page_count=pages, reader="docling")


def _read_other(path: Path, title: str, media_type: str, models_dir: Path | None) -> ParsedDocument:
    markdown = media_type == _MARKDOWN
    if not markdown and media_type != _WORD:
        raise DoclingFailed("unsupported type")
    # The stored file has no extension, and Docling tells Word from Markdown by the name.
    name = "document.md" if markdown else "document.docx"
    data = path.read_bytes()
    front: list[Block] = []
    if markdown:
        front, data = _front_matter(data)
    source = DocumentStream(name=name, stream=io.BytesIO(data))
    result = _converter(models_dir).convert(source)
    if result.status != ConversionStatus.SUCCESS:
        raise DoclingFailed(f"status {result.status.value}")
    blocks = front + _blocks(result.document, markdown=markdown)
    return ParsedDocument(title=title, blocks=blocks, page_count=None, reader="docling")


def _front_matter(data: bytes) -> tuple[list[Block], bytes]:
    """The title and authors at the top of a Markdown file, and what Docling is given to read.

    Docling drops them, and they are text of the document, so they come first as they were
    written, without the lines around them. Docling's own function says whether it drops
    anything, so nothing comes twice. It also fails on a value that YAML refuses (a date that
    does not exist), and the file would be called damaged: then the top is taken off here, with
    an empty line in its place so that nothing after it is taken for a second top."""
    text = decode_text(io.BytesIO(data))
    found = md_backend._FRONTMATTER_PATTERN.match(text)
    if found is None:
        return [], data
    try:
        if md_backend._strip_frontmatter(text) == text:
            return [], data
    except Exception:
        data = ("\n" + text[found.end() :]).encode("utf-8")
    front = clean_text(found.group(1)).strip()
    return ([Block(kind="paragraph", text=front, page=None)] if front else []), data


# ---- from Docling's document to blocks -----------------------------------------------------


def _page(item: Any) -> int | None:
    provenance = getattr(item, "prov", None)
    return int(provenance[0].page_no) if provenance else None


def _inside(item: Any, document: DoclingDocument, kinds: tuple[type, ...]) -> bool:
    """Whether the item belongs to a table or a picture (its cell text, the text in a figure)."""
    parent = getattr(item, "parent", None)
    seen = 0
    while parent is not None and seen < 100:
        seen += 1
        node = parent.resolve(document)
        if isinstance(node, kinds):
            return True
        parent = getattr(node, "parent", None)
    return False


def _cell(text: str) -> str:
    return " ".join(clean_text(text).split())


def _header_rows(grid: list[list[Any]]) -> int:
    """How many rows at the top are header rows, as Docling counts them: a row with marked cells
    whose cells with text are all marked (an empty corner cell has no mark, and is no reason to
    say the row is data)."""
    heads = 0
    for row in grid:
        marked = any(cell.column_header for cell in row)
        if not (marked and all(cell.column_header for cell in row if cell.text.strip())):
            break
        heads += 1
    return heads


def _cell_text(cell: Any, document: DoclingDocument) -> str:
    """The text of a cell. A cell with more than plain text in it (Docling: a rich cell) has a
    group of what it holds, and its text can lack some of it: a table inside it, the text of a
    box (a table of one cell, which Docling takes apart), a content control. It can also hold an
    inner table's text already (HTML). So when there is a table, or the group holds other text
    than the cell's, the text is taken from the group, once and in its order."""
    if not isinstance(cell, RichTableCell):
        return str(cell.text)
    parts, has_table = _texts_in(cell.ref.resolve(document), document)
    if not has_table and _bare("".join(parts)) == _bare(cell.text):
        return str(cell.text)
    return " ".join(parts)


def _bare(text: str) -> str:
    """Without white space and the "$" around an equation, to compare what two texts say."""
    return "".join(text.split()).replace("$", "")


def _texts_in(node: Any, document: DoclingDocument) -> tuple[list[str], bool]:
    """The texts of a node and of all that is in it, in order, and whether a table is there."""
    if isinstance(node, TableItem):
        # Its caption is no child of the cell, so it is put in front of the texts of the cells.
        caption = node.caption_text(document)
        cells = [_cell_text(cell, document) for cell in node.data.table_cells]
        return ([caption] if caption.strip() else []) + cells, True
    if isinstance(node, InlineGroup):
        return [_join_runs(_runs_of(node, document)[0])], False
    text = getattr(node, "text", "") or ""
    if not text.strip() and getattr(node, "label", None) == DocItemLabel.FORMULA:
        text = getattr(node, "orig", "") or ""
    parts, has_table = [text] if text.strip() else [], False
    for child in node.children:
        inner, inner_table = _texts_in(child.resolve(document), document)
        parts += inner
        has_table = has_table or inner_table
    return parts, has_table


def _table(item: TableItem, document: DoclingDocument) -> TableData | None:
    grid = item.data.grid
    # A merged cell is one cell in several places of the grid, so its value repeats in each.
    rows = [[_cell(_cell_text(cell, document)) for cell in row] for row in grid]
    heads = _header_rows(grid)
    header: list[str] | None = None
    if heads:
        # More than one header row (a group above the columns) is joined column by column.
        header = []
        for column in range(len(rows[0])):
            parts: list[str] = []
            for row in rows[:heads]:
                if row[column] and row[column] not in parts:
                    parts.append(row[column])
            header.append(" ".join(parts))
        rows = rows[heads:]
    if not rows and header is None:
        return None
    caption = _cell(item.caption_text(document)) or None
    return TableData(header=header, rows=rows, caption=caption)


def _join_runs(runs: list[str]) -> str:
    """The runs of one sentence (bold, italic, code, a link) as the sentence reads. Docling keeps
    the spaces of a Word and a Markdown file in the runs, so two runs with no space between them
    are one word ("H", "2", "O")."""
    return " ".join(clean_text("".join(runs)).split())


def _with_marker(item: Any, text: str) -> str:
    """A numbered item keeps its number ("[1]", "2.", "(a)"): Docling moves it out of the text.
    A bullet (a dash, a dot) is not part of what the text says."""
    marker = (getattr(item, "marker", "") or "").strip()
    return f"{marker} {text}" if marker and any(ch.isalnum() for ch in marker) else text


def _runs_of(group: Any, document: DoclingDocument) -> tuple[list[str], int | None]:
    """The texts of the runs in a group (also in groups inside it), and the page of the first."""
    runs: list[str] = []
    page: int | None = None
    for child in group.children:
        node = child.resolve(document)
        if isinstance(node, InlineGroup):
            inner, inner_page = _runs_of(node, document)
            runs += inner
            page = page or inner_page
        else:
            runs.append(getattr(node, "text", "") or "")
            page = page or _page(node)
    return runs, page


def _kind_of_holder(
    holder: Any, text: str, page: int | None, markdown: bool, numbered: set[str]
) -> Block:
    """The block that an inline group makes, of the kind of what holds it (a heading, a list
    item) when that has no text of its own, and a paragraph otherwise. A list item is made once
    (``numbered`` holds those that were): its further paragraphs are paragraphs."""
    if not (getattr(holder, "text", "") or "").strip():
        if isinstance(holder, TitleItem):
            return Block(kind="heading", text=text, page=page, level=1)
        if isinstance(holder, SectionHeaderItem):
            return Block(kind="heading", text=text, page=page, level=_level(holder, markdown))
        if isinstance(holder, ListItem) and holder.self_ref not in numbered:
            numbered.add(holder.self_ref)
            return Block(kind="list_item", text=_with_marker(holder, text), page=page)
    return Block(kind="paragraph", text=text, page=page)


def _level(item: Any, markdown: bool) -> int:
    # In Markdown the "#" line is the title, so "##" arrives as level 1.
    level = item.level + 1 if markdown else item.level
    return min(max(level, 1), 6)


def _skipped(item: Any, document: DoclingDocument, aside: set[str]) -> bool:
    """Items that are not blocks of their own: a picture, the furniture of a page, what a table or
    a group already holds, and what is put after a table or a picture (notes, captions)."""
    label = getattr(item, "label", None)
    if isinstance(item, PictureItem) or label in _DROPPED_LABELS or item.self_ref in aside:
        return True
    if getattr(item, "content_layer", None) == ContentLayer.FURNITURE:
        # The furniture keeps only the notes of a Word file (or a group of runs of one).
        if isinstance(item, InlineGroup):
            kept = any(
                getattr(child.resolve(document), "label", None) == DocItemLabel.FOOTNOTE
                for child in item.children
            )
        else:
            kept = label == DocItemLabel.FOOTNOTE
        if not kept:
            return True
    if _inside(item, document, (TableItem, InlineGroup)):
        return True
    # What is inside a picture is dropped, but its caption is text of the document.
    return label != DocItemLabel.CAPTION and _inside(item, document, (PictureItem,))


def _tied(refs: list[Any], document: DoclingDocument, page: int | None) -> list[Block]:
    """Paragraphs for what Docling ties to a table or a picture: notes, captions of a picture."""
    blocks = []
    for ref in refs:
        node = ref.resolve(document)
        text = clean_text(getattr(node, "text", "")).strip()
        if text:
            blocks.append(Block(kind="paragraph", text=text, page=_page(node) or page))
    return blocks


def _blocks(document: DoclingDocument, *, markdown: bool) -> list[Block]:
    # The captions that Docling has tied to a table are in the table; its notes follow it.
    aside = {caption.cref for table in document.tables for caption in table.captions}
    aside |= {note.cref for table in document.tables for note in table.footnotes}
    pictures = {
        picture.self_ref: [*picture.captions, *picture.footnotes]
        for picture in document.pictures
        if picture.content_layer != ContentLayer.FURNITURE
        and not _inside(picture, document, (TableItem,))
    }
    aside |= {ref.cref for refs in pictures.values() for ref in refs}
    numbered: set[str] = set()
    blocks: list[Block] = []
    for item, _ in document.iterate_items(with_groups=True, included_content_layers=_LAYERS):
        page = _page(item)
        if isinstance(item, PictureItem):  # the picture stays out, its caption and notes don't
            blocks += _tied(pictures.get(item.self_ref, []), document, page)
        if _skipped(item, document, aside):
            continue
        if isinstance(item, InlineGroup):
            runs, page = _runs_of(item, document)
            text = _join_runs(runs)
            if text:
                holder = item.parent.resolve(document) if item.parent else None
                blocks.append(_kind_of_holder(holder, text, page, markdown, numbered))
            continue
        if isinstance(item, TableItem):
            data = _table(item, document)
            if data is not None:
                data = _caption_from_text_before(data, blocks)
                blocks.append(Block(kind="table", text="", page=page, table=data))
            # "* ..." under a table, after it so that the table is exact.
            blocks += _tied(item.footnotes, document, page)
            continue
        text = getattr(item, "text", "") or ""
        if not text.strip() and getattr(item, "label", None) == DocItemLabel.FORMULA:
            text = getattr(item, "orig", "") or ""  # an equation: Docling keeps its characters here
        if isinstance(item, CodeItem):
            code = clean_text(text).strip("\n")
            if code.strip():
                blocks.append(Block(kind="code", text=code, page=page))
            continue
        text = clean_text(text).strip()
        if not text:
            continue
        if isinstance(item, TitleItem):
            blocks.append(Block(kind="heading", text=text, page=page, level=1))
        elif isinstance(item, SectionHeaderItem):
            blocks.append(Block(kind="heading", text=text, page=page, level=_level(item, markdown)))
        elif isinstance(item, ListItem):
            blocks.append(Block(kind="list_item", text=_with_marker(item, text), page=page))
        else:
            blocks.append(Block(kind="paragraph", text=text, page=page))
    return blocks


def _caption_from_text_before(data: TableData, blocks: list[Block]) -> TableData:
    """Word and Markdown do not tie a caption to its table: a paragraph that starts with "Table 1:"
    right before the table is its caption. (In a PDF, Docling does it.)"""
    if data.caption is None and blocks and blocks[-1].kind == "paragraph":
        if _TABLE_CAPTION.match(blocks[-1].text):
            caption = blocks.pop().text
            return TableData(header=data.header, rows=data.rows, caption=caption)
    return data
