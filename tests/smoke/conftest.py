"""Starts the whole app with Docker Compose, once, for the smoke tests.

Without ``--compose`` every test here is skipped. For a check without Docker, start the API
yourself with ``APP_ENV=test`` and ``LLM_PROVIDER=scripted`` (and the worker, ``python -m
research_assistant.jobs.worker``, which processes the documents) and name its address in
``SMOKE_API_URL``: the tests then run against that address and Docker is not used.
"""

import os
import shutil
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from subprocess import CompletedProcess

import pytest
from api_client import ApiClient
from smoke_support import ServiceLogs, run, wait_for_http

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


def compose(*arguments: str, check: bool = True) -> CompletedProcess[str]:
    environment = {
        **os.environ,
        "APP_ENV": "test",  # the scripted model: it always answers "... [1]."
        "LLM_PROVIDER": "scripted",
        "API_PORT": str(API_PORT),
        "UI_PORT": str(UI_PORT),
    }
    return run(
        ["docker", "compose", "--project-name", PROJECT, *arguments],
        cwd=ROOT,
        env=environment,
        check=check,
    )


@pytest.fixture(scope="session")
def api_address(_compose_requested: None, request: pytest.FixtureRequest) -> Iterator[str]:
    given = os.environ.get("SMOKE_API_URL")
    if given:
        wait_for_http(f"{given.rstrip('/')}/health/ready", "the API", timeout=START_TIMEOUT_SECONDS)
        yield given.rstrip("/")
        return
    if shutil.which("docker") is None:
        pytest.fail("--compose needs Docker, and `docker` was not found.", pytrace=False)
    address = f"http://127.0.0.1:{API_PORT}"
    reporter = ServiceLogs(request, compose)
    try:
        started = compose("up", "--build", "--detach", check=False)
        if started.returncode != 0:
            raise RuntimeError(f"docker compose up failed:\n{started.stdout}\n{started.stderr}")
        wait_for_http(f"{address}/health/ready", "the API", timeout=START_TIMEOUT_SECONDS)
        # Started is not the same as listening: Streamlit needs a few seconds after its container.
        wait_for_http(f"http://127.0.0.1:{UI_PORT}/_stcore/health", "the screen", timeout=60)
        yield address
    except BaseException:
        reporter.print_once()  # the start itself failed
        raise
    finally:
        if request.session.testsfailed:
            reporter.print_once()
        # Only this project: its containers, its network and its volumes.
        compose("down", "--volumes", "--remove-orphans", check=False)


@pytest.fixture(scope="session")
def screen_address(api_address: str) -> str | None:
    """The screen's address, or None when only the API was started (SMOKE_API_URL)."""
    return None if os.environ.get("SMOKE_API_URL") else f"http://127.0.0.1:{UI_PORT}"


@pytest.fixture
def api(api_address: str) -> ApiClient:
    """A client signed in as a new account, made through the API like a person would."""
    account = ApiClient(api_address).register(
        f"smoke-{uuid.uuid4().hex[:12]}@example.com", "smoke test password"
    )
    return ApiClient(api_address, account.token)


@pytest.fixture
def compose_in_project() -> Callable[..., CompletedProcess[str]]:
    """Run ``docker compose`` in the smoke project (for a test that looks inside a container)."""
    return compose
