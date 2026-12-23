"""The work on one question, from the moment it is saved until its reply is.

    a thread         runs the agent, saves how the reply ends, and hands on what happens
    the event loop   writes that to the connection, and a comment while nothing happens

So an open stream holds no thread of the pool that serves all other requests. This writing is the
one part of the program that is asynchronous, and it does nothing but wait and write: the
database and the agent are used by the thread alone.
"""

import asyncio
import json
import logging
import threading
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict
from functools import partial
from typing import Annotated, Any
from uuid import UUID, uuid4

from fastapi import Depends, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.exc import OperationalError
from starlette.types import Receive, Scope, Send

from research_assistant.agent.answer import clean
from research_assistant.agent.events import (
    ProgressEvent,
    ResultEvent,
    TokenEvent,
    ToolEvent,
    WaitingEvent,
)
from research_assistant.agent.graph import Agent, AgentRequest
from research_assistant.agent.model_call import Stopped
from research_assistant.api import messages
from research_assistant.api.database import is_connection_failure
from research_assistant.api.errors import plain_error
from research_assistant.api.schemas import AnswerOut, MessageOut, ResultOut
from research_assistant.db.models import MessageStatus
from research_assistant.errors import UserFacingError

logger = logging.getLogger(__name__)

# How many questions are worked on at once: in this process, and for one person.
MAX_AT_ONCE = 8
MAX_FOR_ONE_PERSON = 3
RETRY_AFTER_SECONDS = 10
TOO_MANY = "Too many questions are being answered right now. Wait a moment, then ask again."
TOO_MANY_OF_YOURS = (
    f"{MAX_FOR_ONE_PERSON} of your questions are still being worked on. Wait until one of them is "
    "finished, then ask again."
)
# How long nothing may be sent. The screen can only be left when something arrives (``ui/app.py``).
COMMENT_SECONDS = 5.0
_COMMENT = ": still working\n\n"
# The pauses before the end of a reply is saved once more when the database is away.
SAVE_AGAIN_AFTER = (1.0, 2.0, 5.0)

_OF_THE_ANSWER = set(AnswerOut.model_fields)
_NAMES = {
    ToolEvent: "tool",
    TokenEvent: "token",
    ProgressEvent: "progress",
    WaitingEvent: "waiting",
}


# ---- how many at once ----------------------------------------------------------------------------


class Places:
    """The replies that this process works on: there are only so many places. ``reply_id in
    places`` says whether anybody will still end this reply (``messages.end_abandoned``)."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._taken: dict[UUID, UUID] = {}  # the ID of the reply -> the user who has asked

    @property
    def taken(self) -> int:
        with self._guard:
            return len(self._taken)

    def __contains__(self, reply_id: object) -> bool:
        with self._guard:
            return reply_id in self._taken

    def take(self, user_id: UUID) -> UUID:
        """Take a place, or raise a 429. Returns the ID that the reply will have: so it is known
        here before anybody can see it. Whoever takes a place gives it back, once the end of the
        reply is saved or given up."""
        with self._guard:
            if list(self._taken.values()).count(user_id) >= MAX_FOR_ONE_PERSON:
                raise _too_many(TOO_MANY_OF_YOURS)
            if len(self._taken) >= MAX_AT_ONCE:
                raise _too_many(TOO_MANY)
            reply_id = uuid4()
            self._taken[reply_id] = user_id
            return reply_id

    def give_back(self, reply_id: UUID) -> None:
        with self._guard:
            del self._taken[reply_id]


def _too_many(message: str) -> UserFacingError:
    return UserFacingError(message, status=429, retry_after=RETRY_AFTER_SECONDS)


def _places(request: Request) -> Places:
    places: Places = request.app.state.places
    return places


async def _running_loop() -> asyncio.AbstractEventLoop:
    """The loop that writes the answer. A route that runs in a thread can't ask for it itself."""
    return asyncio.get_running_loop()


PlacesDep = Annotated[Places, Depends(_places)]
LoopDep = Annotated[asyncio.AbstractEventLoop, Depends(_running_loop)]


# ---- the work ------------------------------------------------------------------------------------


class Answering:
    def __init__(
        self,
        agent: Agent,
        request: AgentRequest,
        reply_id: UUID,
        loop: asyncio.AbstractEventLoop,
        give_back: Callable[[], None],
    ) -> None:
        """``reply_id``: the pending reply. ``loop``: where ``lines`` is read. ``give_back`` is
        called once, however the work ends."""
        self._agent, self._request, self._reply_id = agent, request, reply_id
        self._loop, self._give_back = loop, give_back
        self._told: asyncio.Queue[str | None] = asyncio.Queue()  # None: that was all
        self.stopped = threading.Event()  # nobody reads the answer any more

    def start(self) -> None:
        name = f"answer-{self._reply_id}"
        try:
            # A daemon: a model that is still silent must not keep the API from ending.
            threading.Thread(
                target=self._work, args=(self._answer,), name=name, daemon=True
            ).start()
        except RuntimeError as error:  # the computer gives no more threads
            self._work(partial(self._fail, error))

    async def lines(self) -> AsyncIterator[str]:
        """The events as they are written to the connection."""
        while True:
            try:
                line = await asyncio.wait_for(self._told.get(), COMMENT_SECONDS)
            except TimeoutError:
                line = _COMMENT
            if line is None:
                return
            yield line

    # ---- in the thread ----

    def _work(self, answer: Callable[[], str | None]) -> None:
        last = None
        try:
            last = answer()
        except Exception as error:  # how the reply ends could not be saved
            last = _error_line(plain_error(error))
        finally:
            self._give_back()  # before the last event: the next question may come right after it
            if last is not None:
                self._tell(last)
            self._tell(None)

    def _answer(self) -> str | None:
        """Run the agent and save how the reply ends. Returns the last event, if there is one."""
        words: list[str] = []
        result = None
        try:
            for event in self._agent.run(self._request, self.stopped):
                if isinstance(event, ResultEvent):
                    result = event.result
                    continue
                if isinstance(event, TokenEvent):
                    words.append(event.text)
                self._tell(_line(_NAMES[type(event)], asdict(event)))
            assert result is not None  # the agent gives one or raises
            # It is saved also when the person has just left.
            saved = _save(partial(messages.save_answer, self._reply_id, result))
        except Stopped:
            # Only a whole answer has sources, so no number in these words has one.
            text = clean("".join(words), set(), set()).text
            _save(partial(messages.save_ending, self._reply_id, MessageStatus.INTERRUPTED, text))
            return None
        except Exception as error:
            return self._fail(error)
        return _last_line(saved)

    def _fail(self, error: Exception) -> str:
        plain = plain_error(error)
        saved = _save(
            partial(messages.save_ending, self._reply_id, MessageStatus.FAILED, plain.message)
        )
        if saved.status == MessageStatus.PENDING or saved.text == plain.message:
            return _error_line(plain)
        return _last_line(saved)  # the worker had ended the reply in another way

    def _tell(self, line: str | None) -> None:
        try:
            self._loop.call_soon_threadsafe(self._told.put_nowait, line)
        except RuntimeError:  # the loop is closed: the API has ended
            pass


def _save[T](save: Callable[[], T]) -> T:
    """Do ``save``, and do it again for a few seconds while the database is away. After that the
    answer is lost, and ``messages.end_abandoned`` ends the reply."""
    for pause in SAVE_AGAIN_AFTER:
        try:
            return save()
        except OperationalError as error:
            if not is_connection_failure(error):
                raise
            logger.warning("The database is away: a reply is saved again in %g s", pause)
        time.sleep(pause)
    return save()


# ---- the stream ----------------------------------------------------------------------------------


def _line(name: str, data: dict[str, Any]) -> str:
    # ASCII only, because some readers, httpx among them, also end a line at U+2028 and U+0085.
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=True)}\n\n"


def _last_line(saved: MessageOut) -> str:
    """How the reply has ended, from what is saved."""
    if saved.status != MessageStatus.DONE:
        return _error_line(UserFacingError(saved.text))
    whole = ResultOut(message_id=saved.id, **saved.model_dump(include=_OF_THE_ANSWER))
    return _line("result", whole.model_dump(mode="json"))


def _error_line(plain: UserFacingError) -> str:
    return _line("error", {"message": plain.message, "retry_after": plain.retry_after})


class EventStream(StreamingResponse):
    """The events of one question as server-sent events."""

    media_type = "text/event-stream"

    def __init__(self, answering: Answering) -> None:
        # The second header tells a proxy (nginx) to pass every event on at once.
        headers = {"Cache-Control": "no-store", "X-Accel-Buffering": "no"}
        super().__init__(answering.lines(), headers=headers)
        self._answering = answering

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:  # complete, or the person has left: also before the first line was read
            self._answering.stopped.set()
