"""What the tests of summaries share: made-up documents, a scripted model that is told what to
say, and a worker that runs beside the test."""

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid4

from langchain_core.messages import AIMessage, BaseMessage
from sqlalchemy import select
from sqlalchemy.orm import Session

from research_assistant.agent.events import AgentResult, Event, ResultEvent
from research_assistant.agent.graph import Agent, AgentRequest
from research_assistant.agent.llm import ScriptedLLM
from research_assistant.db.models import Job, Summary

LONG = "word " * 1600  # two chunks of this length do not fit in one part


@dataclass(frozen=True)
class Piece:
    """One chunk of a document."""

    text: str
    page: int | None = 1
    section: str | None = None
    label: str | None = None


THREE_SECTIONS = (
    Piece(f"Sparrows were counted in three parks. {LONG}", 1, "Counting"),
    Piece(f"The dropout rate was 0.1. {LONG}", 4, "Training"),
    Piece(f"The accuracy was 91 percent. {LONG}", 9, "Results", "Table 2"),
)


def reload(db: Session, summary_id: UUID) -> Summary:
    db.rollback()
    return db.get_one(Summary, summary_id, populate_existing=True)


def job_of(db: Session, document_id: UUID) -> Job:
    db.rollback()
    query = select(Job).where(Job.document_id == document_id, Job.kind == "summarize")
    return db.scalars(query.execution_options(populate_existing=True)).one()


def prompt(messages: list[BaseMessage]) -> str:
    return "\n".join(str(message.content) for message in messages)


def noted(model: ScriptedLLM, note: Callable[[], object], *answers: str) -> None:
    """The model gives these answers, and ``note`` is called each time it is asked."""

    class Asked(list[str]):
        def __iter__(self) -> Iterator[str]:
            note()
            return super().__iter__()

    model.responses[:] = [Asked([answer]) for answer in answers]


class Strong:
    """The reranking model: everything fits."""

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [5.0] * len(texts)


LOOKED = threading.Event()  # the agent has looked at a summary that it waits for


def says(llm: ScriptedLLM, *replies: Any) -> None:
    """What the model says from here on, to the chat and to the worker, in this order."""
    llm.responses[:], llm._position = list(replies), 0


@contextmanager
def at_work(work: Callable[[threading.Event], object]) -> Iterator[None]:
    """The worker beside the test: ``work(stop)`` again and again. It begins after the first look
    of the agent, so that this one always finds a summary that nobody has begun."""
    stop = threading.Event()

    def loop() -> None:
        while not stop.is_set():
            if LOOKED.is_set():
                work(stop)
            stop.wait(0.02)

    thread = threading.Thread(target=loop)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(60)
    assert not thread.is_alive()


def summarize_call(*names: str) -> AIMessage:
    call = {"name": "summarize_documents", "args": {"names": list(names)}, "id": uuid4().hex}
    return AIMessage("", tool_calls=[call])


ONLY_DOCUMENTS: dict[str, Any] = {"history": [], "document_ids": None, "web_enabled": False}


def ask(
    agent: Agent, user_id: UUID, question: str = "What is there about birds?", **extra: Any
) -> tuple[AgentResult, list[Event]]:
    """The answer, and everything told before it."""
    *events, last = agent.run(AgentRequest(user_id, question, **ONLY_DOCUMENTS | extra))
    assert isinstance(last, ResultEvent)
    return last.result, events
