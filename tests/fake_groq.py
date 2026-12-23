"""A stand-in for Groq's chat endpoint, on a local port."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

from langchain_groq import ChatGroq

KEY = "k-very-secret"


class FakeGroq:
    """Gives ``replies`` in order; the last one repeats. A reply is (status, headers, body): a
    dict is sent as JSON, a list as a stream of events."""

    def __init__(self) -> None:
        self.replies: list[tuple[int, dict[str, str], Any]] = []
        self.requests: list[dict[str, Any]] = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                size = int(self.headers["Content-Length"])
                owner.requests.append(json.loads(self.rfile.read(size)))
                turn = min(len(owner.requests), len(owner.replies)) - 1
                status, headers, body = owner.replies[turn]
                if isinstance(body, list):
                    data = "".join(f"data: {json.dumps(event)}\n\n" for event in body).encode()
                    headers = {"Content-Type": "text/event-stream", **headers}
                else:
                    data = json.dumps(body).encode()
                    headers = {"Content-Type": "application/json", **headers}
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args: object) -> None:
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def model(self) -> ChatGroq:
        return ChatGroq(
            model="openai/gpt-oss-120b",
            api_key=KEY,  # type: ignore[arg-type]
            base_url=self.url,
            max_retries=0,
            timeout=5,
        )

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def error(message: str, code: str = "some_code") -> dict[str, Any]:
    return {"error": {"message": message, "type": "some_type", "code": code}}


def text_events(*pieces: str) -> list[dict[str, Any]]:
    """An answer as Groq streams it."""

    def event(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
        choice = {"index": 0, "delta": delta, "finish_reason": finish}
        return {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m",
                "choices": [choice]}  # fmt: skip

    return [*(event({"role": "assistant", "content": p}) for p in pieces), event({}, "stop")]
