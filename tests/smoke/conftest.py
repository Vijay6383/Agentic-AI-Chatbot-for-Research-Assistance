"""Starts the whole app with Docker Compose, once, for the smoke tests.

Without ``--compose`` every test here is skipped. For a check without Docker, start the API
yourself with ``APP_ENV=test`` and ``LLM_PROVIDER=scripted`` and name its address in
``SMOKE_API_URL``: the tests then run against that address and Docker is not used.
"""

import os
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from api_client import ApiClient

ROOT = Path(__file__).parents[2]
PROJECT = "research-assistant-smoke"  # nothing outside this Compose project is touched
API_PORT = 18000  # not the usual ports, so a stack that is already running does not matter
UI_PORT = 18501
START_TIMEOUT_SECONDS = 900  # the first build downloads the packages and the models


@pytest.fixture(scope="session")
def _compose_requested(request: pytest.FixtureRequest) -> None:
    if not request.config.getoption("--compose"):
        pytest.skip(
            "Docker smoke tests are off. Run them with: uv run pytest tests/smoke --compose"
        )


def _compose(*arguments: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    environment = {
        **os.environ,
        "APP_ENV": "test",  # the scripted model: it always answers "... [1]."
        "LLM_PROVIDER": "scripted",
        "API_PORT": str(API_PORT),
        "UI_PORT": str(UI_PORT),
    }
    return subprocess.run(
        ["docker", "compose", "--project-name", PROJECT, *arguments],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=check,
    )


def _wait_until_ready(address: str) -> None:
    deadline = time.monotonic() + START_TIMEOUT_SECONDS
    last = "no answer yet"
    while time.monotonic() < deadline:
        try:
            response = httpx.get(f"{address}/health/ready", timeout=5)
            if response.status_code == 200:
                return
            last = response.text
        except httpx.HTTPError as error:
            last = type(error).__name__
        time.sleep(2)
    raise TimeoutError(f"{address}/health/ready was not ready after the timeout: {last}")


@pytest.fixture(scope="session")
def api_address(_compose_requested: None, request: pytest.FixtureRequest) -> Iterator[str]:
    given = os.environ.get("SMOKE_API_URL")
    if given:
        _wait_until_ready(given)
        yield given.rstrip("/")
        return
    if shutil.which("docker") is None:
        pytest.fail("--compose needs Docker, and `docker` was not found.", pytrace=False)
    address = f"http://127.0.0.1:{API_PORT}"
    try:
        started = _compose("up", "--build", "--detach", check=False)
        if started.returncode != 0:
            raise RuntimeError(f"docker compose up failed:\n{started.stdout}\n{started.stderr}")
        _wait_until_ready(address)
        yield address
    except BaseException:
        _print_logs()  # the start itself failed
        raise
    finally:
        if request.session.testsfailed:
            _print_logs()
        # Only this project: its containers, its network and its volumes.
        _compose("down", "--volumes", "--remove-orphans", check=False)


def _print_logs() -> None:
    logs = _compose("logs", "--no-color", "--tail", "200", check=False)
    print(f"--- logs of the services ---\n{logs.stdout}\n{logs.stderr}", file=sys.stderr)


@pytest.fixture(scope="session")
def screen_address(api_address: str) -> str | None:
    """The screen's address, or None when only the API was started (SMOKE_API_URL)."""
    return None if os.environ.get("SMOKE_API_URL") else f"http://127.0.0.1:{UI_PORT}"


@pytest.fixture
def api(api_address: str) -> ApiClient:
    return ApiClient(api_address)
