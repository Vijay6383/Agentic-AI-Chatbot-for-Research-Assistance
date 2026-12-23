"""The screen's only way to the rest of the program: the web API, over HTTP.

Every failure becomes an ``ApiError`` with a message that can be shown to the person as it is.
"""

import json
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Any

import httpx

DOWN = "The API at {address} is not reachable. Start it, then try again."
TOO_SLOW = "The API did not answer in time. Wait a little and try again."
LOST = "The connection to the API at {address} was lost. Try again."
NOT_UNDERSTOOD = "The API sent an answer this screen did not understand."


class ApiError(Exception):
    """Something went wrong; ``str(error)`` is a plain message. ``status`` is the HTTP status
    when the API answered, and None when it did not."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class AnswerFailed(ApiError):
    """The API has saved the question, and then its answer failed or broke off. The chat has the
    question and says what became of the answer."""


@dataclass(frozen=True)
class Account:
    """What signing in or registering gives back: the token, and the email as the API keeps it."""

    token: str
    email: str


@dataclass(frozen=True)
class Document:
    id: str
    filename: str
    status: str
    page_count: int | None
    error: str | None
    size_bytes: int
    progress: int = 0
    note: str | None = None  # about a document that is ready


@dataclass(frozen=True)
class Citation:
    marker: int
    filename: str | None
    page_start: int | None
    page_end: int | None
    section: str | None
    excerpt: str | None
    label: str | None = None  # "Table 3", for a passage of a table
    url: str | None = None  # of a web page


@dataclass(frozen=True)
class Message:
    """A question or a reply of a chat. ``status`` is "done", "pending" (still being answered),
    "interrupted" or "failed", with the reason as ``text``."""

    id: str
    role: str
    status: str
    text: str
    label: str | None
    citations: list[Citation]


@dataclass(frozen=True)
class Chat:
    id: str
    title: str
    messages: list[Message]


# ---- what happens while a question is answered -------------------------------------------------


@dataclass(frozen=True)
class ToolUse:
    name: str  # "search_documents" or "web_search"
    state: str  # "started" or "finished"


@dataclass(frozen=True)
class Words:
    """The next words of the answer. ``Answer`` replaces all of them."""

    text: str


@dataclass(frozen=True)
class Progress:
    percent: int
    note: str


@dataclass(frozen=True)
class Waiting:
    """The model's limit is reached; the answer goes on after this time."""

    seconds: int


@dataclass(frozen=True)
class StillWorking:
    """Nothing has happened for some seconds. It is told so that the screen can do something in
    this time too: see ``follow`` in ``app.py``."""


@dataclass(frozen=True)
class Answer:
    """The whole answer; the last thing that happens."""

    message_id: str
    text: str
    label: str | None
    citations: list[Citation]


Event = ToolUse | Words | Progress | Waiting | StillWorking | Answer


def _account(data: dict[str, Any]) -> Account:
    return Account(token=str(data["token"]), email=str(data["email"]))


def _document(data: dict[str, Any]) -> Document:
    return Document(
        id=str(data["id"]),
        filename=str(data["filename"]),
        status=str(data["status"]),
        page_count=data.get("page_count"),
        error=data.get("error"),
        size_bytes=int(data["size_bytes"]),
        progress=int(data.get("progress") or 0),
        note=data.get("note"),
    )


def _citation(data: dict[str, Any]) -> Citation:
    return Citation(
        marker=int(data["marker"]),
        filename=data.get("filename"),
        page_start=data.get("page_start"),
        page_end=data.get("page_end"),
        section=data.get("section"),
        excerpt=data.get("excerpt"),
        label=data.get("label"),
        url=data.get("url"),
    )


def _message(data: dict[str, Any]) -> Message:
    return Message(
        id=str(data["id"]),
        role=str(data["role"]),
        status=str(data["status"]),
        text=str(data["text"]),
        label=data.get("label"),
        citations=[_citation(item) for item in data["sources"]],
    )


def _chat(data: dict[str, Any]) -> Chat:
    return Chat(
        id=str(data["id"]),
        title=str(data["title"]),
        messages=[_message(item) for item in data["messages"]],
    )


def _event(name: str, written: str) -> Event | None:
    """None for an event that this screen does not know."""
    data = json.loads(written)
    if name == "tool":
        return ToolUse(name=str(data["name"]), state=str(data["state"]))
    if name == "token":
        return Words(str(data["text"]))
    if name == "progress":
        return Progress(percent=int(data["percent"]), note=str(data["note"]))
    if name == "waiting":
        return Waiting(int(data["seconds"]))
    if name == "result":
        return Answer(
            message_id=str(data["message_id"]),
            text=str(data["text"]),
            label=data.get("label"),
            citations=[_citation(item) for item in data["sources"]],
        )
    if name == "error":
        raise ApiError(str(data["message"]))
    return None


class ApiClient:
    def __init__(
        self,
        base_url: str,
        token: str | None = None,
        *,
        timeout: float = 15.0,
        upload_timeout: float = 120.0,
        silence_timeout: float = 60.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._headers = {} if token is None else {"Authorization": f"Bearer {token}"}
        self._timeout = timeout
        self._upload_timeout = upload_timeout
        # While a question is answered the API says something every 5 seconds.
        self._silence_timeout = silence_timeout

    def register(self, email: str, password: str) -> Account:
        """Make an account and sign in to it."""
        body = self._send(
            "POST", "/auth/register", self._timeout, json={"email": email, "password": password}
        )
        return self._read(body, _account)

    def login(self, email: str, password: str) -> Account:
        body = self._send(
            "POST", "/auth/login", self._timeout, json={"email": email, "password": password}
        )
        return self._read(body, _account)

    def upload(self, filename: str, data: bytes) -> Document:
        """Add a file. It is queued; poll ``documents`` until it is ready or failed. The same file
        again gives back the document it made the first time."""
        body = self._send(
            "POST", "/documents", self._upload_timeout, files={"file": (filename, data)}
        )
        return self._read(body, _document)

    def retry_document(self, document_id: str) -> Document:
        """Process a failed document again."""
        body = self._send("POST", f"/documents/{document_id}/retry", self._timeout)
        return self._read(body, _document)

    def delete_document(self, document_id: str) -> None:
        """Hide a document now; the API removes its data in the background."""
        body = self._send("DELETE", f"/documents/{document_id}", self._timeout)
        self._read(body, lambda answer: answer["id"])

    def documents(self) -> list[Document]:
        body = self._send("GET", "/documents", self._timeout)
        return self._read(body, lambda items: [_document(item) for item in items])

    def new_chat(self) -> str:
        """Make a chat. Returns its ID."""
        body = self._send("POST", "/chats", self._timeout)
        return self._read(body, lambda chat: str(chat["id"]))

    def chat(self, chat_id: str) -> Chat:
        """The chat with all its messages, oldest first."""
        return self._read(self._send("GET", f"/chats/{chat_id}", self._timeout), _chat)

    def ask(
        self, chat_id: str, question: str, document_ids: list[str] | None = None
    ) -> Generator[Event, None, None]:
        """Ask, and give what happens as it happens; the last event is the ``Answer``. An answer
        that fails raises an ``AnswerFailed``, also in the middle. Any other ``ApiError`` means
        that the question was not taken, or that the connection ended before the API said so.

        Close it to stop the answer: the API then notices that nobody reads it.
        """
        payload: dict[str, Any] = {"question": question}
        if document_ids is not None:
            payload["document_ids"] = document_ids
        with (
            self._plain_errors(),
            httpx.stream(
                "POST",
                f"{self._base_url}/chats/{chat_id}/messages",
                headers=self._headers,
                timeout=httpx.Timeout(self._silence_timeout, connect=5.0),
                json=payload,
            ) as response,
        ):
            if response.status_code >= 400:
                response.read()
                self._body(response)
            try:
                with self._plain_errors():
                    yield from self._events(response)
            except ApiError as error:
                raise AnswerFailed(str(error)) from None

    def _events(self, response: httpx.Response) -> Generator[Event, None, None]:
        name = ""
        for line in response.iter_lines():
            if line.startswith(":"):  # a comment, which the API sends while nothing happens
                yield StillWorking()
            elif line.startswith("event: "):
                name = line.removeprefix("event: ")
            elif line.startswith("data: "):
                event = self._read(line.removeprefix("data: "), partial(_event, name))
                if event is not None:
                    yield event
                if isinstance(event, Answer):
                    return
        raise ApiError(LOST.format(address=self._base_url))  # it ended without an end

    def _send(self, method: str, path: str, timeout: float, **options: Any) -> Any:
        with self._plain_errors():
            response = httpx.request(
                method,
                self._base_url + path,
                headers=self._headers,
                timeout=httpx.Timeout(timeout, connect=min(timeout, 5.0)),
                **options,
            )
        return self._body(response)

    @contextmanager
    def _plain_errors(self) -> Iterator[None]:
        """What can go wrong on the way to the API and back, in plain words."""
        try:
            yield
        except (httpx.InvalidURL, httpx.UnsupportedProtocol):
            raise ApiError(
                f"The API address {self._base_url!r} is not a valid web address. "
                "Check API_URL (for example http://127.0.0.1:8000)."
            ) from None
        except httpx.ConnectError:
            raise ApiError(DOWN.format(address=self._base_url)) from None
        except httpx.TimeoutException:
            raise ApiError(TOO_SLOW) from None
        except httpx.TransportError:
            raise ApiError(LOST.format(address=self._base_url)) from None

    @staticmethod
    def _body(response: httpx.Response) -> Any:
        """What the API answered. An error that it answered with is raised."""
        try:
            body = response.json()
        except ValueError:
            body = None
        if response.status_code >= 400:
            message = body.get("message") if isinstance(body, dict) else None
            if not isinstance(message, str) or not message:
                message = f"The API answered with an error (HTTP {response.status_code})."
            raise ApiError(message, response.status_code)
        if body is None:
            raise ApiError(NOT_UNDERSTOOD, response.status_code)
        return body

    @staticmethod
    def _read[T](body: Any, convert: Callable[[Any], T]) -> T:
        try:
            return convert(body)
        except (KeyError, TypeError, ValueError, AttributeError):
            raise ApiError(NOT_UNDERSTOOD) from None
