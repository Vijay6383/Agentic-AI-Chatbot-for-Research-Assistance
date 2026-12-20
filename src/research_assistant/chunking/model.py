"""What a chunker produces."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Chunk:
    ordinal: int
    kind: Literal["text", "table"]
    display_text: str  # what the language model reads
    search_text: str  # what gets embedded and keyword-indexed
    page_start: int | None
    page_end: int | None
    section: str | None
    label: str | None  # "Table 3"
    table_index: int | None
    part_index: int | None
    token_count: int


CountTokens = Callable[[str], int]

# A chunk never holds more than this many characters per allowed token. The token count alone
# does not bound size: a tokenizer may count a very long word, such as base64, as one token.
MAX_CHARACTERS_PER_TOKEN = 10
