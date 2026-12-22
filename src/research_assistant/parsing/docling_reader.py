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
from docling_core.types.doc.document import DoclingDocument
from docling_core.types.doc.items.code import CodeItem
from docling_core.types.doc.items.picture.picture import PictureItem
from docling_core.types.doc.items.table.table import TableItem
from docling_core.types.doc.items.text import ListItem, SectionHeaderItem, TitleItem
from docling_core.types.doc.labels import DocItemLabel

from research_assistant.config import get_settings
from research_assistant.parsing.model import Block, ParsedDocument, TableData, clean_text
from research_assistant.parsing.reader import PAGES_PER_BATCH

MODELS_FOLDER = "docling"  # inside the models folder, next to the search models
_PDF = "application/pdf"
_WORD = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_MARKDOWN = "text/markdown"
# What is left out: pictures, and the furniture of a page.
_DROPPED_LABELS = {DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER}
_TABLE_CAPTION = re.compile(r"^Table\s+\w+\s*[.:\u2013\u2014-]", re.IGNORECASE)

_converters: dict[Path, DocumentConverter] = {}


class DoclingFailed(Exception):
    """Docling could not read the file (or only some of it). Its text is never shown."""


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


def _converter(models_dir: Path | None) -> DocumentConverter:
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
    ``DoclingFailed`` when Docling cannot read the file."""
    try:
        if media_type == _PDF:
            return _read_pdf(path, title, on_progress, models_dir, pages_per_batch)
        return _read_other(path, title, media_type, models_dir)
    except DoclingFailed:
        raise
    except Exception as error:
        raise DoclingFailed(type(error).__name__) from None


def _read_pdf(
    path: Path,
    title: str,
    on_progress: Callable[[int], None],
    models_dir: Path | None,
    pages_per_batch: int,
) -> ParsedDocument:
    converter = _converter(models_dir)
    pdf = pypdfium2.PdfDocument(path)
    try:
        pages = len(pdf)
    finally:
        pdf.close()
    blocks: list[Block] = []
    for first in range(1, pages + 1, pages_per_batch):
        last = min(first + pages_per_batch - 1, pages)
        result = converter.convert(path, page_range=(first, last))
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
    source = DocumentStream(name=name, stream=io.BytesIO(path.read_bytes()))
    result = _converter(models_dir).convert(source)
    if result.status != ConversionStatus.SUCCESS:
        raise DoclingFailed(f"status {result.status.value}")
    blocks = _blocks(result.document, markdown=markdown)
    return ParsedDocument(title=title, blocks=blocks, page_count=None, reader="docling")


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


def _table(item: TableItem, document: DoclingDocument) -> TableData | None:
    grid = item.data.grid
    # A merged cell is one cell in several places of the grid, so its value repeats in each.
    rows = [[_cell(cell.text) for cell in row] for row in grid]
    heads = 0
    while heads < len(grid) and grid[heads] and all(cell.column_header for cell in grid[heads]):
        heads += 1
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


def _blocks(document: DoclingDocument, *, markdown: bool) -> list[Block]:
    caption_refs = {caption.cref for table in document.tables for caption in table.captions}
    blocks: list[Block] = []
    for item, _ in document.iterate_items():
        label = getattr(item, "label", None)
        if isinstance(item, PictureItem) or label in _DROPPED_LABELS:
            continue
        if item.self_ref in caption_refs or _inside(item, document, (TableItem, PictureItem)):
            continue
        page = _page(item)
        if isinstance(item, TableItem):
            data = _table(item, document)
            if data is not None:
                data = _caption_from_text_before(data, blocks)
                blocks.append(Block(kind="table", text="", page=page, table=data))
            continue
        text = getattr(item, "text", "")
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
            # In Markdown the "#" line is the title, so "##" arrives as level 1.
            level = item.level + 1 if markdown else item.level
            blocks.append(Block(kind="heading", text=text, page=page, level=min(max(level, 1), 6)))
        elif isinstance(item, ListItem):
            blocks.append(Block(kind="list_item", text=text, page=page))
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
