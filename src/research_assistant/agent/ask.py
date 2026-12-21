"""Answering one question from the user's documents: search, ask the model, check the citations.

This is the thin version (search, then one model call). Task 13 replaces it with the agent.
"""

import logging
import time
from dataclasses import dataclass
from uuid import UUID

from langchain_core.language_models import BaseChatModel

from research_assistant.agent.citations import check_citations
from research_assistant.agent.prompts import NOT_COVERED, build_prompt
from research_assistant.config import Settings, get_settings, redact_url
from research_assistant.db.models import AnswerLabel
from research_assistant.errors import UserFacingError
from research_assistant.search.service import SearchHit, SearchService

logger = logging.getLogger(__name__)


def no_model_message(settings: Settings) -> str:
    """What to do when no model works, naming only what ``LLM_PROVIDER`` allows."""
    intro = "No language model is set up, so questions can't be answered yet. "
    groq = "Put a GROQ_API_KEY in the .env file and restart the app."
    ollama = (
        f"Start Ollama and run `ollama pull {settings.ollama_model}` "
        f"(Ollama must answer at {redact_url(settings.ollama_base_url)}); no restart is needed."
    )
    if settings.llm_provider == "groq":
        return intro + "LLM_PROVIDER is 'groq'. " + groq
    if settings.llm_provider == "ollama":
        return intro + "LLM_PROVIDER is 'ollama'. " + ollama
    return intro + f"Either: {groq} Or: {ollama}"


TIMEOUT_MESSAGE = (
    "The language model took too long to answer. It may still be loading; "
    "wait a minute and ask again."
)
MODEL_FAILED_MESSAGE = (
    "The language model could not answer. Check that Ollama is running, or that your "
    "GROQ_API_KEY is valid, and ask again."
)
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
    result = search.search(user_id, question, document_ids=document_ids, mode="meaning")
    timings = dict(result.timings_ms)
    if not result.hits:  # nothing to read, so nothing to ask the model
        timings["total"] = _since(started)
        return Answer(NOT_COVERED, AnswerLabel.NOT_FOUND, [], timings)

    asked = time.perf_counter()
    try:
        reply = llm.invoke(build_prompt(question, result.hits))
    except Exception as error:
        raise _model_error(error) from error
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


def _model_error(error: Exception) -> UserFacingError:
    """A plain message for a failed model call. Timeouts are told apart from other failures."""
    cause: BaseException | None = error
    seen: set[int] = set()
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if isinstance(cause, TimeoutError) or "Timeout" in type(cause).__name__:
            logger.warning("The language model did not answer in time (%s)", type(cause).__name__)
            return UserFacingError(TIMEOUT_MESSAGE, status=504)
        cause = cause.__cause__ or cause.__context__
    logger.error("The language model call failed", exc_info=error)
    return UserFacingError(MODEL_FAILED_MESSAGE, status=502)
