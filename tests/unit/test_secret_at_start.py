"""A JWT_SECRET that is too short ends the start with the plain message, however it is started."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from service_support import own_output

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


# ---- an address that could leak a password ends every kind of start with only the message ----

BAD = {
    "OLLAMA_BASE_URL": "http://me:Zq7a/Zq7b@127.0.0.1:9",
    "QDRANT_URL": "http://me:Zq7a?Zq7b@127.0.0.1:6333",
    "DATABASE_URL": "postgresql+psycopg://me:Zq7a@Zq7b@127.0.0.1:5433/x",
}
REAL_LOOKING = {
    "GROQ_API_KEY": "gsk_Zq7realkey",
    "TAVILY_API_KEY": "tvly_Zq7realkey",
    "JWT_SECRET": "Zq7" * 20,
}


@pytest.mark.parametrize("name", BAD)
@pytest.mark.parametrize(
    "command",
    [dockerfile_command(), [sys.executable, "-m", "research_assistant.api.app"]],
    ids=["the Dockerfile command", "python -m research_assistant.api.app"],
)
def test_a_bad_address_ends_the_api_start_with_only_a_message_naming_the_setting(
    name: str, command: list[str], tmp_path: Path
):
    done = start(command, {name: BAD[name], **REAL_LOOKING}, tmp_path)
    assert own_output(done.stderr).strip() == (
        f"{name} is not a valid address. Special characters in the user name or password must "
        "be percent-encoded, for example %2F for / and %40 for @."
    )


def start(
    command: list[str], settings: dict[str, str], tmp_path: Path
) -> "subprocess.CompletedProcess[str]":
    environment = {**os.environ, "APP_ENV": "test", **settings}
    done = subprocess.run(
        command, cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=120
    )
    assert done.returncode != 0
    assert "Traceback" not in done.stderr + done.stdout
    assert "Zq7" not in done.stderr + done.stdout  # no piece of a password, no key
    return done


def test_a_bad_address_ends_the_migration_with_only_the_message(tmp_path: Path):
    done = start(
        [sys.executable, "-m", "research_assistant.db.migrate"],
        {"DATABASE_URL": BAD["DATABASE_URL"], **REAL_LOOKING},
        tmp_path,
    )
    assert own_output(done.stderr).startswith("DATABASE_URL is not a valid address.")


def test_other_wrong_settings_name_the_setting_and_never_show_a_value(tmp_path: Path):
    done = start(
        [sys.executable, "-m", "research_assistant.api.app"],
        {"LLM_PROVIDER": "Zq7-nope", "MAX_FILE_MB": "Zq7-nope", **REAL_LOOKING},
        tmp_path,
    )
    assert "LLM_PROVIDER" in done.stderr and "MAX_FILE_MB" in done.stderr
