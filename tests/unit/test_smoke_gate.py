"""The Docker smoke tests are skipped, with a message that says how to run them."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]


def test_without_the_compose_option_the_smoke_tests_are_skipped_with_a_message():
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/smoke", "-rs", "-p", "no:cacheprovider"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "skipped" in done.stdout and "passed" not in done.stdout
    assert "uv run pytest tests/smoke --compose" in done.stdout


def test_the_option_is_listed_in_the_help():
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert "--compose" in done.stdout
