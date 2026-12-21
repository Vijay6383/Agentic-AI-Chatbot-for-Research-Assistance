"""Helpers of the smoke test that do not depend on Docker, so they can be tested without it."""

import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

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


def print_service_logs(request: pytest.FixtureRequest, compose: Callable[..., Any]) -> None:
    """Print the state and the logs of the services where the job's log shows them.

    pytest hides what a passing test prints, and the teardown of a session fixture counts as part
    of the last test, which may well pass. So pytest's capture is switched off while printing.
    """
    capture = request.config.pluginmanager.getplugin("capturemanager")
    states = compose("ps", "--all", check=False)
    logs = compose("logs", "--no-color", "--tail", "200", check=False)
    with capture.global_and_fixture_disabled():
        print("\n--- docker compose ps --all (a container that exited shows here) ---")
        print(states.stdout, states.stderr)
        print("--- logs of the services ---")
        print(logs.stdout, logs.stderr)
