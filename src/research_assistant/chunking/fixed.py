"""Fixed-size chunks: the document as one stream of text, cut into overlapping windows."""

import re
from bisect import bisect_left, bisect_right

from research_assistant.chunking.model import MAX_CHARACTERS_PER_TOKEN, Chunk, CountTokens
from research_assistant.parsing.model import Block, ParsedDocument

_WORD = re.compile(r"\S+")
_BLOCK_SEPARATOR = "\n\n"


def chunk_fixed(
    doc: ParsedDocument, count: CountTokens, size: int = 350, overlap: int = 50
) -> list[Chunk]:
    """Cut the text of ``doc`` into windows of at most ``size`` tokens.

    Each window starts about ``overlap`` tokens before the previous one ended. Structure is
    ignored on purpose, except that tables are flattened into the text so no cell is lost.
    ``count`` is the only access to the tokenizer; the limit is checked on the finished text.
    """
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("size must be positive and overlap must be at least 0 and below size")
    text, spans = _stream(doc.blocks)
    words = [(m.start(), m.end()) for m in _WORD.finditer(text)]
    if not words:
        return []
    starts = [w[0] for w in words]
    ends = [w[1] for w in words]
    span_starts = [s[0] for s in spans]
    last_end = ends[-1]

    chunks: list[Chunk] = []
    start = starts[0]
    while True:
        end = _furthest_end(text, start, starts, ends, size, count)
        first_span = bisect_right(span_starts, start) - 1
        last_span = bisect_right(span_starts, end - 1)
        pages = [page for _, _, page in spans[first_span:last_span] if page is not None]
        piece = text[start:end]
        chunks.append(
            Chunk(
                ordinal=len(chunks),
                kind="text",
                display_text=piece,
                search_text=piece,
                page_start=min(pages) if pages else None,
                page_end=max(pages) if pages else None,
                section=None,
                label=None,
                table_index=None,
                part_index=None,
                token_count=count(piece),
            )
        )
        if end >= last_end:
            return chunks
        start = _next_start(text, start, end, starts, ends, size, overlap, count)


def _stream(blocks: list[Block]) -> tuple[str, list[tuple[int, int, int | None]]]:
    """The text of all blocks, and for each block its (start, end, page) in that text."""
    parts: list[str] = []
    spans: list[tuple[int, int, int | None]] = []
    position = 0
    for block in blocks:
        body = _flatten_table(block) if block.table is not None else block.text
        if not body.strip():
            continue
        if parts:
            position += len(_BLOCK_SEPARATOR)
        spans.append((position, position + len(body), block.page))
        parts.append(body)
        position += len(body)
    return _BLOCK_SEPARATOR.join(parts), spans


def _flatten_table(block: Block) -> str:
    table = block.table
    assert table is not None
    lines = [block.text] if block.text else []
    if table.caption:
        lines.append(table.caption)
    if table.header:
        lines.append(" | ".join(table.header))
    lines.extend(" | ".join(row) for row in table.rows)
    return "\n".join(line for line in lines if line.strip())


def _furthest_end(
    text: str, start: int, starts: list[int], ends: list[int], size: int, count: CountTokens
) -> int:
    """The largest end, at a word end if possible, for which ``text[start:end]`` fits.

    "Fits" means at most ``size`` tokens and at most ``size * MAX_CHARACTERS_PER_TOKEN``
    characters. ``count`` never sees more text than that, however long the next word is.
    """
    limit = start + size * MAX_CHARACTERS_PER_TOKEN
    first = bisect_right(ends, start)  # the word holding ``start``
    high = bisect_right(ends, limit)  # word ends past here are too long to try
    if first >= high or count(text[start : ends[first]]) > size:
        return _cut_inside_word(text, start, min(ends[first], limit), size, count)
    low, step = first, 16  # ends[low] fits; ends[high] does not (or is past the limit)
    while True:  # gallop forward until a word end does not fit
        probe = min(low + step, high - 1)
        if probe == low:
            return ends[low]
        if count(text[start : ends[probe]]) > size:
            high = probe
            break
        low, step = probe, step * 2
    while high - low > 1:
        middle = (low + high) // 2
        if count(text[start : ends[middle]]) <= size:
            low = middle
        else:
            high = middle
    return ends[low]


def _cut_inside_word(text: str, start: int, stop: int, size: int, count: CountTokens) -> int:
    """A word too long for one chunk: take as many of its characters as fit, up to ``stop``."""
    if count(text[start:stop]) <= size:
        return stop
    if count(text[start : start + 1]) > size:
        raise ValueError("size is too small to hold a single character")
    low, high = 1, stop - start  # text[start:start+low] fits; text[start:start+high] does not
    while high - low > 1:
        middle = (low + high) // 2
        if count(text[start : start + middle]) <= size:
            low = middle
        else:
            high = middle
    return start + low


def _next_start(
    text: str,
    start: int,
    end: int,
    starts: list[int],
    ends: list[int],
    size: int,
    overlap: int,
    count: CountTokens,
) -> int:
    """Where the next chunk begins: about ``overlap`` tokens before ``end``.

    It is always after ``start``, and early enough that the next chunk still reaches the
    end of the word after ``end`` (so it always holds new text).
    """
    after = bisect_right(starts, end - 1)  # the first word starting at or after ``end``
    new_text_end = ends[bisect_right(ends, end)]  # end of the word after ``end``
    candidates = starts[bisect_right(starts, start) : after]  # word starts inside the chunk
    # Where the previous chunk ended inside a word, the next one continues from that point.
    word_end = bisect_left(ends, end)
    fallback = starts[after] if ends[word_end] == end else end

    def fits(position: int) -> bool:
        return (
            end - position <= overlap * MAX_CHARACTERS_PER_TOKEN
            and new_text_end - position <= size * MAX_CHARACTERS_PER_TOKEN
            and count(text[position:end]) <= overlap
            and count(text[position:new_text_end]) <= size
        )

    low, high = 0, len(candidates)  # candidates[high] is the fallback, which always fits
    while low < high:
        middle = (low + high) // 2
        if fits(candidates[middle]):
            high = middle
        else:
            low = middle + 1
    return candidates[low] if low < len(candidates) else fallback
