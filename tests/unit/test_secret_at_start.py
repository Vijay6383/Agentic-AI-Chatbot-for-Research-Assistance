"""A JWT_SECRET that is too short ends the start with the plain message, however it is started."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]


def dockerfile_command() -> list[str]:
    text = (ROOT / "docker" / "api.Dockerfile").read_text(encoding="utf-8")
    [cmd] = re.findall(r"^CMD (\[.*\])$", text, flags=re.MULTILINE)
    command: list[str] = json.loads(cmd)
    assert command[0] == "uvicorn"
    host, port = command.index("--host"), command.index("--port")
    command[host + 1], command[port + 1] = "127.0.0.1", "0"  # not 0.0.0.0, and any free port
    return [sys.executable, "-m", *command]


@pytest.mark.parametrize(
    "command",
    [dockerfile_command(), [sys.executable, "-m", "research_assistant.api.app"]],
    ids=["the command of the Dockerfile", "python -m research_assistant.api.app"],
)
def test_a_short_secret_ends_the_start_with_only_the_message(command: list[str], tmp_path: Path):
    environment = {**os.environ, "APP_ENV": "test", "JWT_SECRET": "too short"}
    done = subprocess.run(
        command, cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=120
    )
    assert done.returncode != 0
    assert "JWT_SECRET is too short" in done.stderr
    assert "Traceback" not in done.stderr and "Traceback" not in done.stdout
    assert "too short" not in done.stderr.replace("JWT_SECRET is too short", "")  # not the value
