"""A stand-in for Ollama's model list, on a local port."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from research_assistant.config import Settings


class FakeOllama:
    """A stand-in for Ollama's model list, on a local port."""

    def __init__(self) -> None:
        self.models: list[str] = ["qwen3:8b"]
        self.raw_body: bytes | None = None  # sent instead of the model list, when set
        self.raw_http: bytes | None = None  # written to the socket as it is (no status line added)
        self.requests = 0
        self._stopped = False
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                owner.requests += 1
                if owner.raw_http is not None:
                    self.wfile.write(owner.raw_http)
                    self.close_connection = True
                    return
                body = owner.raw_body
                if body is None:
                    body = json.dumps({"models": [{"name": n} for n in owner.models]}).encode()
                self.send_response(200 if self.path == "/api/tags" else 404)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: object) -> None:
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def settings(self, **extra: object) -> Settings:
        return Settings(llm_provider="ollama", ollama_base_url=self.url, **extra)  # type: ignore[arg-type]

    def stop(self) -> None:
        """Stop answering, as if Ollama had been closed. Safe to call twice."""
        if not self._stopped:
            self._stopped = True
            self.server.shutdown()
            self.server.server_close()
