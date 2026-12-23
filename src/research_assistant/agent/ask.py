"""Answering one question from the user's documents: search, ask the model, check the citations.

This is the thin version (search, then one model call). Task 13 replaces it with the agent.
"""

import threading
import time
from dataclasses import dataclass
from uuid import UUID

from langchain_core.language_models import BaseChatModel

from research_assistant.agent.citations import check_citations
from research_assistant.agent.llm import no_model_message
from research_assistant.agent.model_call import Patience
from research_assistant.agent.prompts import NOT_COVERED, build_prompt
from research_assistant.config import get_settings
from research_assistant.db.models import AnswerLabel
from research_assistant.errors import UserFacingError
from research_assistant.search.service import SearchHit, SearchService

EMPTY_ANSWER_MESSAGE = (
    "The language model gave an empty answer. Ask again, or rephrase the question."
)


@dataclass(frozen=True)
class Answer:
    text: str
    label: AnswerLabel
    cited: list[tuple[int, SearchHit]]  # (source number, source) for the numbers the text uses
    timings_ms: dict[str, int]


def answer_question(
    question: str,
    *,
    user_id: UUID,
    document_ids: list[UUID] | None,
    search: SearchService,
    llm: BaseChatModel | None,
) -> Answer:
    if llm is None:
        raise UserFacingError(no_model_message(get_settings()), status=503)
    started = time.perf_counter()
    result = search.search(user_id, question, document_ids=document_ids)
    timings = dict(result.timings_ms)
    if not result.hits:  # nothing to read, so nothing to ask the model
        timings["total"] = _since(started)
        return Answer(NOT_COVERED, AnswerLabel.NOT_FOUND, [], timings)

    asked = time.perf_counter()
    prompt = build_prompt(question, result.hits)
    reply = Patience(threading.Event(), lambda _: None).ask(lambda: llm.invoke(prompt))
    timings["model"] = _since(asked)

    text = _text_of(reply.content).strip()
    if not text:
        raise UserFacingError(EMPTY_ANSWER_MESSAGE, status=502)
    checked = check_citations(text, set(range(1, len(result.hits) + 1)))
    cited = [(number, result.hits[number - 1]) for number in checked.used]
    timings["total"] = _since(started)
    label = AnswerLabel.DOCUMENTS if cited else AnswerLabel.NOT_FOUND
    return Answer(checked.text, label, cited, timings)


def _since(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def _text_of(content: str | list[str | dict[str, object]]) -> str:
    """The text of a model reply, which some providers return as a list of parts."""
    if isinstance(content, str):
        return content
    return "".join(
        part if isinstance(part, str) else str(part.get("text", ""))
        for part in content
        if isinstance(part, str) or part.get("type", "text") == "text"
    )
