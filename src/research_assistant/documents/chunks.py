"""The chunks of a document as the database keeps them, for the parts of the program that work on
them without it."""

from research_assistant.chunking.model import Chunk as ChunkData
from research_assistant.db.models import Chunk


def chunk_data(row: Chunk) -> ChunkData:
    return ChunkData(
        ordinal=row.ordinal,
        kind="table" if row.kind == "table" else "text",
        display_text=row.display_text,
        search_text=row.search_text,
        page_start=row.page_start,
        page_end=row.page_end,
        section=row.section,
        label=row.label,
        table_index=row.table_index,
        part_index=row.part_index,
        token_count=row.token_count,
    )
