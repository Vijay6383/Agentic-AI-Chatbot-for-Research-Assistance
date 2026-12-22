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


class HeldHasher:
    """Every check waits until the test lets it go, so the crowd stays inside for as long as the
    test wants. Nothing here depends on how fast the machine is."""

    def __init__(self) -> None:
        self._real = PasswordHasher(time_cost=1, memory_cost=8, parallelism=1)
        self.release = threading.Event()
        self.entered = 0
        self._guard = threading.Lock()

    def hash(self, password: str) -> str:
        return self._real.hash(password)

    def verify(self, hashed: str, password: str) -> bool:
        with self._guard:
            self.entered += 1
        self.release.wait(120)  # the test sets it in every case; this only stops a hang
        return self._real.verify(hashed, password)


ANSWER_DEADLINE = 30  # correct code answers at once and never waits for it


def answer_while_held(client: TestClient, path: str) -> int | None:
    """The status of a request made while the crowd is held; None when no answer came in time."""
    result: list[int] = []
    thread = threading.Thread(target=lambda: result.append(client.get(path).status_code))
    thread.start()
    thread.join(ANSWER_DEADLINE)
    return result[0] if result else None


def test_many_sign_ins_at_once_do_not_block_other_routes(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    held = HeldHasher()
    monkeypatch.setattr(passwords, "HASHER", held)
    passwords.dummy_hash()  # made before the crowd arrives, as it is at start
    codes: list[int] = []

    def sign_in() -> None:
        reply = client.post(
            "/auth/login", json={"email": "nobody@example.com", "password": "not the password"}
        )
        codes.append(reply.status_code)

    # More than the 40 threads the framework shares: sign-ins that wait for their turn in a worker
    # thread would use them all up.
    crowd = [threading.Thread(target=sign_in) for _ in range(80)]
    try:
        for thread in crowd:
            thread.start()
        deadline = time.monotonic() + ANSWER_DEADLINE
        while held.entered < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert held.entered >= 1, "no sign-in got as far as the check"
        time.sleep(1.0)  # the others arrive and wait for their turn (a head start, not a limit)
        # The crowd is still held now. The free routes must answer anyway.
        live = answer_while_held(client, "/health/live")
        documents = answer_while_held(client, "/documents")  # signed in as the client's own user
    finally:
        held.release.set()
        for thread in crowd:
            thread.join(timeout=60)

    assert live == 200, "a crowd of sign-ins kept /health/live from answering"
    assert documents == 200, "a crowd of sign-ins kept /documents from answering"
    assert codes == [401] * 80
    assert held.entered == 80  # all of them were checked in the end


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
