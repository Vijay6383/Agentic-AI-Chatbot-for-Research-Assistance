"""The smoke test waits for a service with a deadline; tried here without Docker."""

import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "smoke"))
from smoke_support import wait_for_http, wait_until  # noqa: E402


def free_port() -> int:
    server = HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    port = server.server_port
    server.server_close()
    return port


class Handler(BaseHTTPRequestHandler):
    status = 200

    def do_GET(self) -> None:
        self.send_response(self.status)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *args: object) -> None:
        pass


def test_it_keeps_asking_while_the_service_refuses_and_returns_when_it_answers():
    port = free_port()  # nothing listens yet: connections are refused
    started = threading.Event()

    def start_later() -> None:
        time.sleep(1.2)
        server = HTTPServer(("127.0.0.1", port), Handler)
        started.set()
        server.timeout = 0.2
        for _ in range(50):
            server.handle_request()
        server.server_close()

    threading.Thread(target=start_later, daemon=True).start()
    wait_for_http(f"http://127.0.0.1:{port}/_stcore/health", "the screen", timeout=20, interval=0.2)
    assert started.is_set()


def test_it_keeps_asking_while_the_answer_is_an_error_status():
    class Starting(Handler):
        status = 503

    server = HTTPServer(("127.0.0.1", 0), Starting)
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    ).start()
    try:
        with pytest.raises(TimeoutError, match="503"):
            wait_for_http(
                f"http://127.0.0.1:{server.server_port}/", "the API", timeout=1, interval=0.1
            )
    finally:
        server.shutdown()
        server.server_close()


def test_a_service_that_never_answers_ends_with_a_clear_message_after_the_deadline():
    port = free_port()
    started = time.monotonic()
    with pytest.raises(TimeoutError) as caught:
        wait_for_http(
            f"http://127.0.0.1:{port}/_stcore/health", "the screen", timeout=1, interval=0.1
        )
    assert 1 <= time.monotonic() - started < 10
    message = str(caught.value)
    assert "the screen" in message and f"127.0.0.1:{port}/_stcore/health" in message
    assert "1 s" in message


def test_wait_until_returns_what_it_saw_when_it_is_done():
    states = iter(["queued", "processing", "ready", "never looked at"])
    assert (
        wait_until(lambda: next(states), lambda s: s == "ready", "ready", timeout=5, interval=0)
        == "ready"
    )


def test_wait_until_fails_with_the_last_thing_it_saw():
    with pytest.raises(TimeoutError, match="'processing'"):
        wait_until(
            lambda: "processing", lambda s: s == "ready", "ready", timeout=0.1, interval=0.01
        )
