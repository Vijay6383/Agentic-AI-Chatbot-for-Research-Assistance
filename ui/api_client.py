"""The screen's only way to the rest of the program: the web API, over HTTP.

Every failure becomes an ``ApiError`` with a message that can be shown to the person as it is.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

DOWN = "The API at {address} is not reachable. Start it, then try again."
TOO_SLOW = (
    "The API did not answer in time. A local language model can need over a minute "
    "to load; wait a little and try again."
)
NOT_UNDERSTOOD = "The API sent an answer this screen did not understand."


class ApiError(Exception):
    """Something went wrong; ``str(error)`` is a plain message. ``status`` is the HTTP status
    when the API answered, and None when it did not."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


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
class Answer:
    chat_id: str
    text: str
    label: str | None
    citations: list[Citation]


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


class ApiClient:
    def __init__(
        self,
        base_url: str,
        token: str | None = None,
        *,
        timeout: float = 15.0,
        upload_timeout: float = 120.0,
        ask_timeout: float = 300.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._headers = {} if token is None else {"Authorization": f"Bearer {token}"}
        self._timeout = timeout
        self._upload_timeout = upload_timeout
        self._ask_timeout = ask_timeout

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

    def ask(
        self,
        question: str,
        chat_id: str | None = None,
        document_ids: list[str] | None = None,
    ) -> Answer:
        """Ask in the given chat, or in a new one. The answer says which chat it belongs to."""
        if chat_id is None:
            created = self._send("POST", "/chats", self._timeout)
            chat_id = self._read(created, lambda chat: str(chat["id"]))
        payload: dict[str, Any] = {"question": question}
        if document_ids is not None:
            payload["document_ids"] = document_ids
        body = self._send("POST", f"/chats/{chat_id}/messages", self._ask_timeout, json=payload)
        asked_in = chat_id
        return self._read(
            body,
            lambda message: Answer(
                chat_id=asked_in,
                text=str(message["content"]),
                label=message.get("label"),
                citations=[_citation(item) for item in message["citations"]],
            ),
        )

    def _send(self, method: str, path: str, timeout: float, **options: Any) -> Any:
        try:
            response = httpx.request(
                method,
                self._base_url + path,
                headers=self._headers,
                timeout=httpx.Timeout(timeout, connect=min(timeout, 5.0)),
                **options,
            )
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
            raise ApiError(
                f"The connection to the API at {self._base_url} was lost. Try again."
            ) from None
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
