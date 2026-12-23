"""Asking the model: waits for a short rate limit, and turns every failure into plain words.

A question, an answer or a key can stand in the text of a library's error, so that text is never
shown and never logged: only the kind of error is.
"""

import logging
import math
import threading
from collections.abc import Callable, Iterator

import httpx
import ollama
from langchain_core.exceptions import ContextOverflowError, OutputParserException

from research_assistant.agent.llm import no_model_message
from research_assistant.config import get_settings
from research_assistant.errors import UserFacingError, safe_reason

logger = logging.getLogger(__name__)

LONGEST_WAIT_SECONDS = 30
LONGEST_WAIT_PER_QUESTION_SECONDS = 60

BAD_KEY_MESSAGE = (
    "Groq did not accept the GROQ_API_KEY. Put a valid key in the .env file and restart the app."
)
TOO_LARGE_MESSAGE = (
    "This question, with what was found for it, is too long for the language model. "
    "Ask a shorter question, or start a new chat."
)
TIMEOUT_MESSAGE = (
    "The language model took too long to answer. It may still be loading; "
    "wait a minute and ask again."
)
NO_CONNECTION_MESSAGE = (
    "The language model can't be reached. With Groq, check the internet connection; with "
    "Ollama, check that it is running. Then ask again."
)
MODEL_FAILED_MESSAGE = "The language model could not answer. Wait a moment and ask again."


class BrokenToolCall(Exception):
    """The model asked for a tool in a way that could not be read."""


class Stopped(Exception):
    """Nobody waits for the answer any more."""


class Patience:
    """The waiting that one piece of work, such as a question, may do over all its calls of the
    model."""

    def __init__(
        self,
        stopped: threading.Event,
        tell: Callable[[int], None],
        *,
        longest: float = LONGEST_WAIT_SECONDS,
        in_all: float = LONGEST_WAIT_PER_QUESTION_SECONDS,
        look: Callable[[], None] | None = None,
    ) -> None:
        """``tell`` is called with the seconds before each wait. ``longest`` is the longest single
        wait. ``look`` is called about once a second while it waits, and ends it by raising."""
        self._stopped = stopped
        self._tell = tell
        self._longest, self._left = longest, in_all
        self._look = look

    def ask[T](self, call: Callable[[], T]) -> T:
        """The result of ``call``, which is repeated after a short rate limit. Nothing is asked
        any more once ``stopped`` is set.

        Groq refuses a call before it sends a word of the answer, so nothing comes twice.
        """
        while True:
            if self._stopped.is_set():
                raise Stopped
            try:
                return call()
            except (UserFacingError, Stopped):
                raise
            except Exception as error:
                if _is_broken_tool_call(error):
                    logger.warning("The model's tool call could not be read")
                    raise BrokenToolCall("the tool call could not be read") from error
                if _status(error) != 429:
                    raise model_error(error) from error
                seconds = _seconds_to_wait(error)
                if seconds is None or seconds > min(self._longest, self._left):
                    raise _limit_reached(seconds or 60) from error
            self._left -= seconds
            logger.info("The language model's limit is reached: waiting %d seconds", seconds)
            self._tell(seconds)
            for step in [seconds] if self._look is None else [1] * seconds:
                pause(step, self._stopped)
                if self._look is not None:
                    self._look()


def pause(seconds: float, stopped: threading.Event) -> None:
    """Every wait goes through here. Ends at once when ``stopped`` is set."""
    if stopped.wait(seconds):
        raise Stopped


def model_error(error: Exception) -> UserFacingError:
    """What to tell the person about a failed call of the model."""
    causes = list(_causes(error))
    unreachable = any(isinstance(c, httpx.ConnectTimeout | httpx.ConnectError) for c in causes)
    if not unreachable:
        for cause in causes:
            if isinstance(cause, TimeoutError) or "Timeout" in type(cause).__name__:
                name = type(cause).__name__
                logger.warning("The language model did not answer in time (%s)", name)
                return UserFacingError(TIMEOUT_MESSAGE, status=504)
    logger.error("The language model call failed (%s)", safe_reason(error))
    if unreachable or any(isinstance(cause, ConnectionError) for cause in causes):
        return UserFacingError(NO_CONNECTION_MESSAGE, status=503)
    status = _status(error)
    if status in (401, 403):
        return UserFacingError(BAD_KEY_MESSAGE, status=503)
    too_large = isinstance(error, ContextOverflowError) or _code(error) == "context_length_exceeded"
    if status == 413 or too_large:
        return UserFacingError(TOO_LARGE_MESSAGE, status=413)
    if status == 404 and isinstance(error, ollama.ResponseError):
        return UserFacingError(no_model_message(get_settings()), status=503)
    return UserFacingError(MODEL_FAILED_MESSAGE, status=502)


def _limit_reached(seconds: int) -> UserFacingError:
    if seconds < 90:
        when = f"{seconds} seconds"
    elif seconds < 3600:
        when = f"about {round(seconds / 60)} minutes"
    else:
        hours = round(seconds / 3600)
        when = f"about {hours} hour{'s' * (hours > 1)}"
    return UserFacingError(
        f"The language model's usage limit is reached. Try again in {when}.",
        status=429,
        retry_after=seconds,
    )


def _seconds_to_wait(error: Exception) -> int | None:
    """What Groq's ``retry-after`` says, at least one second; None when it says nothing usable."""
    response = getattr(error, "response", None)
    try:
        seconds = float(response.headers["retry-after"]) if response is not None else math.nan
    except (KeyError, ValueError):
        return None
    return max(1, math.ceil(seconds)) if 0 <= seconds < math.inf else None


def _is_broken_tool_call(error: Exception) -> bool:
    if isinstance(error, ollama.ResponseError):
        return "parsing tool call" in error.error
    return isinstance(error, OutputParserException) or _code(error) == "tool_use_failed"


def _status(error: Exception) -> int | None:
    status = getattr(error, "status_code", None)
    return status if isinstance(status, int) else None


def _code(error: Exception) -> object:
    """Groq's name for the error. It stands one level deeper in a reply than in a stream."""
    body = getattr(error, "body", None)
    inner = body.get("error", body) if isinstance(body, dict) else None
    return inner.get("code") if isinstance(inner, dict) else None


def _causes(error: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__
