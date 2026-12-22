"""A crowd of sign-ins must not keep the rest of the API from answering."""

import threading
import time
from typing import Any

import pytest
from argon2 import PasswordHasher
from fastapi.testclient import TestClient

from research_assistant.auth import passwords


class SlowHasher:
    """Hashes and checks like Argon2, but each takes a fixed time (the real ones are slow)."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.calls: list[str] = []
        self._real = PasswordHasher(time_cost=1, memory_cost=8, parallelism=1)

    def hash(self, password: str) -> str:
        self.calls.append("hash")
        time.sleep(self.seconds)
        return self._real.hash(password)

    def verify(self, hashed: str, password: str) -> bool:
        self.calls.append("verify")
        time.sleep(self.seconds)
        return self._real.verify(hashed, password)


def timed(client: TestClient, path: str) -> tuple[int, float]:
    started = time.perf_counter()
    status = client.get(path).status_code
    return status, time.perf_counter() - started


def test_many_sign_ins_at_once_do_not_block_other_routes(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    slow = SlowHasher(0.2)
    monkeypatch.setattr(passwords, "HASHER", slow)
    passwords.dummy_hash()  # made before the crowd arrives, as it is at start
    codes: list[int] = []

    def sign_in() -> None:
        reply = client.post(
            "/auth/login", json={"email": "nobody@example.com", "password": "not the password"}
        )
        codes.append(reply.status_code)

    crowd = [threading.Thread(target=sign_in) for _ in range(80)]  # about 4 s at 4 at a time
    for thread in crowd:
        thread.start()
    time.sleep(0.5)  # all of them are in the API now, most of them waiting for their turn

    live = timed(client, "/health/live")
    documents = timed(client, "/documents")  # signed in as the client's own user
    for thread in crowd:
        thread.join(timeout=60)

    # Free routes answer in milliseconds; a blocked API would make them wait for the crowd, about
    # 4 s. The limit is far from both, so a slow machine does not fail it.
    assert live[0] == 200 and live[1] < 1.5, live
    assert documents[0] == 200 and documents[1] < 1.5, documents
    assert codes == [401] * 80


def test_the_crowd_is_still_held_to_a_few_hashes_at_a_time(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    running = 0
    most = 0
    guard = threading.Lock()
    real = PasswordHasher(time_cost=1, memory_cost=8, parallelism=1)

    class Counting:
        def hash(self, password: str) -> str:
            return real.hash(password)

        def verify(self, hashed: str, password: str) -> Any:
            nonlocal running, most
            with guard:
                running += 1
                most = max(most, running)
            try:
                time.sleep(0.05)
                return real.verify(hashed, password)
            finally:
                with guard:
                    running -= 1

    monkeypatch.setattr(passwords, "HASHER", Counting())
    passwords.dummy_hash()
    crowd = [
        threading.Thread(
            target=client.post,
            args=("/auth/login",),
            kwargs={"json": {"email": "nobody@example.com", "password": "xxxxxxxxxx"}},
        )
        for _ in range(24)
    ]
    for thread in crowd:
        thread.start()
    for thread in crowd:
        thread.join(timeout=60)
    from research_assistant.api.routes.auth import MAX_AT_ONCE

    assert 1 < most <= MAX_AT_ONCE


def test_the_fixed_hash_is_made_at_start_so_the_first_unknown_email_costs_one_check(
    make_app: Any, scripted_llm: Any, monkeypatch: pytest.MonkeyPatch
):
    slow = SlowHasher(0.0)
    monkeypatch.setattr(passwords, "HASHER", slow)
    passwords._dummy_for.cache_clear()
    with TestClient(make_app(scripted_llm), raise_server_exceptions=False) as client:
        slow.calls.clear()
        reply = client.post(
            "/auth/login", json={"email": "x@example.com", "password": "yyyyyyyyyy"}
        )
    assert reply.status_code == 401 and slow.calls == ["verify"]
