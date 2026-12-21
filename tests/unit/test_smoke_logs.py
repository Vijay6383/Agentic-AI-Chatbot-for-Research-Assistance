"""When the smoke test fails, the logs of the services reach the output of the job.

The logs used to be printed when the session fixture was torn down, which pytest attaches to the
last test. That test passes, and pytest shows no output of a passing test.
"""

import subprocess
import sys
import textwrap
from pathlib import Path

SMOKE_DIR = Path(__file__).parents[1] / "smoke"

CONFTEST = """
import sys
import types

import pytest

sys.path.insert(0, {smoke_dir!r})
from smoke_support import ServiceLogs


def fake_compose(*arguments, check=False):
    return types.SimpleNamespace(stdout="FAKE-OUTPUT-OF compose " + " ".join(arguments), stderr="")


@pytest.fixture(scope="session")
def services(request):
    yield
    if request.session.testsfailed:
        ServiceLogs(request, fake_compose).print_once()
"""

TESTS = """
def test_one_passes(services):
    pass


def test_two_fails(services):
    assert False, "the question was not answered"


def test_three_passes_and_is_the_last(services):
    pass
"""


def run_inner(tmp_path: Path, tests: str) -> subprocess.CompletedProcess[str]:
    (tmp_path / "conftest.py").write_text(CONFTEST.format(smoke_dir=str(SMOKE_DIR)))
    (tmp_path / "test_inner.py").write_text(textwrap.dedent(tests))
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-q",
            "--rootdir",
            str(tmp_path),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_the_logs_and_the_container_list_are_in_the_output_although_the_last_test_passes(
    tmp_path: Path,
):
    done = run_inner(tmp_path, TESTS)
    assert "1 failed, 2 passed" in done.stdout
    assert "FAKE-OUTPUT-OF compose ps --all" in done.stdout
    assert "FAKE-OUTPUT-OF compose logs --no-color --tail 200" in done.stdout


def test_nothing_is_printed_when_every_test_passes(tmp_path: Path):
    done = run_inner(tmp_path, "def test_ok(services):\n    pass\n")
    assert "3 passed" not in done.stdout and "1 passed" in done.stdout
    assert "FAKE-OUTPUT" not in done.stdout


def test_the_output_of_docker_is_read_as_utf8_and_odd_bytes_do_not_stop_the_report():
    sys.path.insert(0, str(SMOKE_DIR))
    from smoke_support import run

    code = "import sys; sys.stdout.buffer.write(b'caf\\xc3\\xa9 \\xff')"
    done = run([sys.executable, "-c", code])
    assert done.stdout.startswith("caf\u00e9 ") and "\ufffd" in done.stdout


def test_the_report_also_works_when_pytests_capture_is_off(tmp_path: Path):
    (tmp_path / "conftest.py").write_text(CONFTEST.format(smoke_dir=str(SMOKE_DIR)))
    (tmp_path / "test_inner.py").write_text(textwrap.dedent(TESTS))
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-p", "no:capture", "-q"]
        + ["--rootdir", str(tmp_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert "1 failed, 2 passed" in done.stdout and "FAKE-OUTPUT-OF compose ps --all" in done.stdout


def test_asking_twice_prints_the_logs_once(tmp_path: Path):
    tests = """
    from smoke_support import ServiceLogs

    def test_twice(services, request):
        from conftest import fake_compose
        reporter = ServiceLogs(request, fake_compose)
        reporter.print_once()
        reporter.print_once()
    """
    done = run_inner(tmp_path, tests)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.count("FAKE-OUTPUT-OF compose logs") == 1
