"""What the model reads to make one summary of all parts, up to the longest document."""

import re
import threading
from dataclasses import replace

import pytest

from research_assistant.agent.evidence import make_counter
from research_assistant.agent.llm import ScriptedLLM
from research_assistant.agent.model_call import Patience
from research_assistant.chunking.structural import chunk_structural
from research_assistant.config import Settings
from research_assistant.parsing.model import Block, ParsedDocument
from research_assistant.summaries.service import PART_TOKENS, split_for_summary
from research_assistant.summaries.writer import Passage, Writer, Written

LONGEST = Settings.model_json_schema()["properties"]["max_summary_tokens"]["maximum"]
FIRST = (
    "The repair of the northern pier after the storm of 1987 cost 153,000 crowns, and the town "
    "paid a third of it with a loan"
)
SECOND = "The bridge was closed for 212 days, and 1,480 people a day took the ferry"


count = make_counter(lambda text: len(re.findall(r"\w+|[^\w\s]", text)))


def writer(llm: ScriptedLLM) -> Writer:
    patience = Patience(threading.Event(), lambda seconds: None)
    return Writer(llm, "history.pdf", count, patience, lambda: None)


def texts_of_parts(llm: ScriptedLLM) -> list[str]:
    """The text about each part, as the model reads it at the end."""
    prompt = str(llm.calls[-1][-1].content)
    return re.findall(r"^Part \d+:\n(.*?)(?=\n\n|\n</source)", prompt, re.MULTILINE | re.DOTALL)


@pytest.mark.parametrize("words", [40, 20], ids=["short sections", "slides"])
def test_every_part_of_the_longest_document_keeps_a_statement_with_its_source(words: int):
    """Many short sections make the most parts, because each source has its marks around it."""
    blocks: list[Block] = []
    for number in range(1, LONGEST // words + 100):
        page = number // 8 + 1
        blocks.append(Block("heading", f"The year {number}", page, level=1))
        blocks.append(Block("paragraph", "Rain fell on boats. " * (words // 4), page))
    chunks, tokens = [], 0
    for chunk in chunk_structural(ParsedDocument("", blocks, None, "docling"), count):
        tokens += chunk.token_count
        if tokens > LONGEST:
            break
        chunks.append(chunk)
    assert tokens > LONGEST

    llm = ScriptedLLM([f"- {FIRST} [1].\n- {SECOND} [2]."])
    writes = writer(llm)
    passages = {
        c.ordinal: Passage(
            str(c.ordinal), c.kind, c.display_text, c.page_start, None, c.section, None
        )
        for c in chunks
    }
    measured = [replace(c, token_count=writes.tokens(passages[c.ordinal])) for c in chunks]
    parts = split_for_summary(measured, PART_TOKENS)
    written = [
        writes.about_part([passages[c.ordinal] for c in part], number, len(parts))
        for number, part in enumerate(parts, start=1)
    ]
    writes.combined(written)
    texts = texts_of_parts(llm)
    assert len(texts) == len(parts) > 50
    for number, text in enumerate(texts, start=1):
        assert text.startswith(f"- {FIRST} [{number}].")


def test_what_is_too_long_about_a_part_is_cut_between_its_statements():
    """A torn number would be a wrong one: of "153,000 crowns", qwen3:8b made "15"."""
    llm = ScriptedLLM(["All of it [1]."])
    passages = [Passage(str(n), "text", "Rain.", n, n, None, None) for n in (1, 2)]
    lines = [f"- {FIRST} [1].", f"- {SECOND} [2]."]
    for parts in (2, 60, 70, 80):
        writer(llm).combined([Written("\n".join(lines), passages)] * parts)
        for text in texts_of_parts(llm):
            whole = [re.sub(r" \[\d+\]", "", line) for line in text.split("\n")]
            assert whole in ([f"- {FIRST}."], [f"- {FIRST}.", f"- {SECOND}."])
