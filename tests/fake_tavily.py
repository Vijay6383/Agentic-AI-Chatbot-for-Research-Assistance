"""A stand-in for Tavily's web search, on a local port."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

from pydantic import SecretStr

from research_assistant.agent.web import WebSearch

KEY = "tvly-very-secret"


def result(title: str, url: str, content: str) -> dict[str, Any]:
    return {"title": title, "url": url, "content": content, "score": 0.9}


class FakeTavily:
    def __init__(self) -> None:
        self.results: list[Any] = []
        self.status = 200
        self.raw_body: bytes | None = None  # sent instead of the results, when set
        self.headers: dict[str, str] = {}
        self.pause = 0.0  # seconds between two bytes of the reply
        self.requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.requests.append((self.path, dict(self.headers), body))
                data = owner.raw_body
                if data is None:
                    data = json.dumps({"query": body["query"], "results": owner.results}).encode()
                self.send_response(owner.status)
                for name, value in owner.headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                try:
                    if owner.pause:
                        for byte in data:
                            self.wfile.write(bytes([byte]))
                            time.sleep(owner.pause)
                    else:
                        self.wfile.write(data)
                except OSError:
                    pass  # the other side has hung up

            def log_message(self, *args: object) -> None:
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def queries(self) -> list[str]:
        return [body["query"] for _, _, body in self.requests]

    def client(self) -> WebSearch:
        return WebSearch(SecretStr(KEY), base_url=self.url)

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
