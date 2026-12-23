"""A small stand-in for the web API, on a local port, for tests of the screen and its client.

It answers like the real API for the happy path and can be told to answer differently.
Nothing here touches a database, an index or a model.
"""

import json
import re
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from uuid import uuid4

Reply = tuple[int, bytes, dict[str, str]]
Handler = Callable[["Request"], Reply]


class Request:
    def __init__(self, method: str, path: str, headers: dict[str, str], body: bytes) -> None:
        self.method = method
        self.path = path
        self.headers = headers
        self.body = body


def json_reply(status: int, payload: Any) -> Reply:
    return status, json.dumps(payload).encode(), {"Content-Type": "application/json"}


class StubApi:
    def __init__(self) -> None:
        self.documents: list[dict[str, Any]] = []
        self.upload_status = "ready"  # what a new upload looks like ("queued" with no worker)
        self.requests: list[Request] = []
        self.answer_text = "The dropout rate was 0.1 [1]."
        self.pages: tuple[int | None, int | None] = (2, 2)
        self.passage = "We used a dropout rate of 0.1 during training."
        self.label: str | None = None  # set for a passage of a table
        self.web_address: str | None = None  # of the source, when it is a web page
        self.section: str | None = None
        self.delay = 0.0  # seconds before every answer
        self.accounts: dict[str, str] = {}  # email -> password
        self.documents_of: dict[str, list[dict[str, Any]]] = {}  # email -> documents; else all
        self.signed_out = False  # every request that needs sign-in answers 401
        self.reject_early: Reply | None = None  # answer an upload before its body has been read
        self._routes: list[tuple[str, re.Pattern[str], Handler]] = []
        owner = self

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, request: Any, client_address: Any) -> None:
                pass  # a client that gave up (a timeout test) is not an error here

        class Connection(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _handle(self) -> None:
                headers = {k.lower(): v for k, v in self.headers.items()}
                if self.command == "POST" and owner.reject_early is not None:
                    status, body, extra = owner.reject_early
                    owner.requests.append(Request(self.command, self.path, headers, b""))
                    self._send(status, body, extra, close=True)
                    left = int(headers.get("content-length", "0"))
                    while left > 0:  # the client is still sending: read it and throw it away
                        chunk = self.rfile.read(min(left, 1 << 20))
                        if not chunk:
                            break
                        left -= len(chunk)
                    return
                length = int(headers.get("content-length", "0"))
                body = self.rfile.read(length) if length else b""
                request = Request(self.command, self.path, headers, body)
                owner.requests.append(request)
                if owner.delay:
                    time.sleep(owner.delay)
                for method, pattern, handler in owner._routes:
                    if method == self.command and pattern.fullmatch(self.path):
                        status, payload, extra = handler(request)
                        self._send(status, payload, extra)
                        return
                self._send(*json_reply(404, {"message": "Not Found."}))

            def _send(
                self, status: int, payload: bytes, extra: dict[str, str], close: bool = False
            ) -> None:
                try:
                    self.send_response(status)
                    for name, value in extra.items():
                        self.send_header(name, value)
                    self.send_header("Content-Length", str(len(payload)))
                    if close:
                        self.send_header("Connection", "close")
                        self.close_connection = True
                    self.end_headers()
                    self.wfile.write(payload)
                except OSError:
                    pass  # the client is gone

            do_GET = do_POST = do_DELETE = _handle

            def log_message(self, *args: object) -> None:
                pass

        self.server = Server(("127.0.0.1", 0), Connection)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        ).start()
        self.route("GET", "/documents", self._documents)
        self.route("POST", "/auth/register", self._register)
        self.route("POST", "/auth/login", self._login)
        self.route("POST", "/documents", self._upload)
        self.route("POST", r"/documents/[^/]+/retry", self._retry)
        self.route("DELETE", r"/documents/[^/]+", self._delete)
        self.route("POST", "/chats", self._new_chat)
        self.route("POST", r"/chats/[^/]+/messages", self._answer)

    def route(self, method: str, pattern: str, handler: Handler) -> None:
        """Answer a request with this method and path (a regular expression); the newest wins."""
        self._routes.insert(0, (method, re.compile(pattern), handler))

    def stop(self) -> None:
        """Stop listening, as if the API had been closed. Safe to call twice."""
        self.server.shutdown()
        self.server.server_close()

    def _new_chat(self, request: Request) -> Reply:
        if self.signed_out:
            return self.ended()
        return json_reply(201, {"id": str(uuid4()), "title": "x"})

    def _documents(self, request: Request) -> Reply:
        if self.signed_out:
            return self.ended()
        return json_reply(200, self.documents_of.get(self.email_of(request), self.documents))

    @staticmethod
    def email_of(request: Request) -> str:
        """The token of this stand-in is ``token:<email>``."""
        return request.headers.get("authorization", "").removeprefix("Bearer token:")

    @staticmethod
    def ended() -> Reply:
        status, body, headers = json_reply(
            401, {"message": "Your sign-in has ended. Sign in again."}
        )
        return status, body, headers | {"WWW-Authenticate": "Bearer"}

    def _register(self, request: Request) -> Reply:
        sent = json.loads(request.body)
        email = sent["email"].strip().lower()
        if email in self.accounts:
            return json_reply(409, {"message": "There is already an account with this email."})
        self.accounts[email] = sent["password"]
        return json_reply(201, {"token": f"token:{email}", "email": email})

    def _login(self, request: Request) -> Reply:
        sent = json.loads(request.body)
        email = sent["email"].strip().lower()
        if self.accounts.get(email) != sent["password"]:
            return json_reply(401, {"message": "The email or the password is not right."})
        return json_reply(200, {"token": f"token:{email}", "email": email})

    def _upload(self, request: Request) -> Reply:
        if self.signed_out:
            return self.ended()
        match = re.search(rb'filename="([^"]*)"', request.body)
        document = {
            "id": str(uuid4()),
            "filename": match.group(1).decode() if match else "?",
            "media_type": "application/pdf",
            "size_bytes": len(request.body),
            "status": self.upload_status,
            "progress": 100 if self.upload_status == "ready" else 0,
            "error": None,
            "page_count": 2 if self.upload_status == "ready" else None,
            "created_at": "2026-12-20T10:00:00Z",
        }
        self.documents.append(document)
        return json_reply(200, document)

    def _retry(self, request: Request) -> Reply:
        if self.signed_out:
            return self.ended()
        for document in self.documents:
            if document["id"] == request.path.split("/")[2]:
                document.update(status="queued", progress=0, error=None)
                return json_reply(202, document)
        return json_reply(404, {"message": "Document not found."})

    def _delete(self, request: Request) -> Reply:
        if self.signed_out:
            return self.ended()
        wanted = request.path.split("/")[2]
        self.documents[:] = [d for d in self.documents if d["id"] != wanted]
        return json_reply(202, {"id": wanted, "status": "deleting"})

    def _answer(self, request: Request) -> Reply:
        if self.signed_out:
            return self.ended()
        citations = []
        if self.documents:
            citations = [
                {
                    "marker": 1,
                    "kind": "document",
                    "document_id": self.documents[0]["id"],
                    "filename": self.documents[0]["filename"],
                    "page_start": self.pages[0],
                    "page_end": self.pages[1],
                    "section": self.section,
                    "label": self.label,
                    "url": self.web_address,
                    "excerpt": self.passage,
                    "ranks": None,
                }
            ]
        return json_reply(
            200,
            {
                "id": str(uuid4()),
                "role": "assistant",
                "status": "done",
                "text": self.answer_text,
                "label": "documents",
                "sources": citations,
                "images": [],
                "timings_ms": {"total": 5},
                "created_at": "2026-12-20T10:00:01Z",
            },
        )
