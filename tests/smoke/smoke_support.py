"""Helpers of the smoke test that do not depend on Docker, so they can be tested without it."""

import contextlib
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest


def run(
    command: Sequence[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run a program and keep its output as text. Docker writes UTF-8, whatever the computer's
    own encoding is, and a byte that is not text must not stop a report of a failure."""
    return subprocess.run(
        list(command),
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


class ServiceLogs:
    """Prints the state and the logs of the services where the job's log shows them, once.

    pytest hides what a passing test prints, and the teardown of a session fixture counts as part
    of the last test, which may well pass. So pytest's capture is switched off while printing
    (when the capture plugin is not there, for example with ``-p no:capture``, there is nothing to
    switch off).
    """

    def __init__(self, request: pytest.FixtureRequest, compose: Callable[..., Any]) -> None:
        self._request = request
        self._compose = compose
        self._printed = False

    def print_once(self) -> None:
        if self._printed:
            return
        self._printed = True
        states = self._compose("ps", "--all", check=False)
        logs = self._compose("logs", "--no-color", "--tail", "200", check=False)
        capture = self._request.config.pluginmanager.getplugin("capturemanager")
        with capture.global_and_fixture_disabled() if capture else contextlib.nullcontext():
            print("\n--- docker compose ps --all (a container that exited shows here) ---")
            print(states.stdout, states.stderr)
            print("--- logs of the services ---")
            print(logs.stdout, logs.stderr)


def wait_for_http(url: str, what: str, *, timeout: float, interval: float = 2.0) -> None:
    """Ask until the address answers 200, or fail with a clear message after ``timeout`` seconds.

    A refused or reset connection and an error status both mean "not yet": a container counts as
    started before the program inside it listens.
    """
    deadline = time.monotonic() + timeout
    last = "no answer yet"
    while True:
        try:
            response = httpx.get(url, timeout=5)
            if response.status_code == 200:
                return
            last = f"HTTP {response.status_code}: {response.text[:200]}"
        except httpx.HTTPError as error:
            last = type(error).__name__
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{what} did not answer at {url} within {timeout:g} s: {last}")
        time.sleep(interval)


def wait_until[T](
    look: Callable[[], T],
    done: Callable[[T], bool],
    what: str,
    *,
    timeout: float,
    interval: float = 1.0,
) -> T:
    """Look again and again until ``done(look())``, or fail after ``timeout`` seconds saying what
    was last seen. Used to wait for the worker, which processes a document after the upload."""
    deadline = time.monotonic() + timeout
    while True:
        seen = look()
        if done(seen):
            return seen
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{what} did not happen within {timeout:g} s. Last seen: {seen!r}")
        time.sleep(interval)
