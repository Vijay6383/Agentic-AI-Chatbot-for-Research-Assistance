"""The helpers for GitHub's machines: ONNX Runtime's own lines, and the name of a failed test."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from service_support import failure_annotation, own_output

TESTS = Path(__file__).parents[1]

# A real line, as ONNX Runtime wrote it on GitHub's Ubuntu machines (colour code and all).
REAL_LINE = (
    "\x1b[0;93m2026-12-21 20:01:25.914096000 [W:onnxruntime:Default, device_discovery.cc:211 "
    "DiscoverDevicesForPlatform] GPU device discovery failed: device_discovery.cc:91 "
    'ReadFileContents Failed to open file: "/sys/class/drm/card0/device/vendor"\x1b[m'
)
MESSAGE = "QDRANT_URL is not a valid address. Special characters must be percent-encoded."


def test_the_line_of_onnxruntime_is_removed_and_the_message_stays_whole():
    assert own_output(f"{REAL_LINE}\n{MESSAGE}\n") == f"{MESSAGE}\n"
    assert own_output(f"{MESSAGE}\n{REAL_LINE}\n") == f"{MESSAGE}\n"
    assert own_output(f"{REAL_LINE}\r\n{MESSAGE}\r\n") == f"{MESSAGE}\r\n"
    assert own_output(f"{REAL_LINE}\n{REAL_LINE}\n{MESSAGE}") == MESSAGE


def test_without_a_line_of_onnxruntime_nothing_changes():
    assert own_output(MESSAGE + "\n") == MESSAGE + "\n"
    assert own_output("") == ""


@pytest.mark.parametrize(
    "other",
    [
        "Traceback (most recent call last):",
        "an extra line of ours",
        "2026-12-21 20:01:25.914096000 [W:somethingelse:Default, a.cc:1 F] text",  # not onnxruntime
        "[W:onnxruntime:Default, a.cc:1 F] no time stamp",
        "text before " + REAL_LINE,  # the line is not alone: not removed
    ],
)
def test_any_other_line_is_kept_so_the_check_stays_strict(other: str):
    assert own_output(f"{other}\n{MESSAGE}\n") == f"{other}\n{MESSAGE}\n"


class Report:
    def __init__(self, nodeid: str, failed: bool) -> None:
        self.nodeid, self.failed = nodeid, failed


def test_a_failed_test_is_named_in_an_annotation_on_github_only():
    report = Report("tests/unit/test_a.py::test_b[x]", failed=True)
    on_github = {"GITHUB_ACTIONS": "true"}
    assert failure_annotation(report, on_github) == (
        "::error title=Test failed::tests/unit/test_a.py::test_b[x]"
    )
    assert failure_annotation(report, {}) is None
    assert failure_annotation(report, {"GITHUB_ACTIONS": "false"}) is None
    assert failure_annotation(Report("t.py::t", failed=False), on_github) is None


def test_each_node_id_is_named_once_when_a_set_is_given():
    seen: set[str] = set()
    github = {"GITHUB_ACTIONS": "true"}
    first = failure_annotation(Report("t.py::t", failed=True), github, seen)
    again = failure_annotation(Report("t.py::t", failed=True), github, seen)
    other = failure_annotation(Report("t.py::u", failed=True), github, seen, "Another title")
    assert first == "::error title=Test failed::t.py::t" and again is None
    assert other == "::error title=Another title::t.py::u"


def test_a_node_id_cannot_break_out_of_the_annotation():
    report = Report("t.py::t[100%\nsecond::line\r]", failed=True)
    line = failure_annotation(report, {"GITHUB_ACTIONS": "true"})
    assert line == "::error title=Test failed::t.py::t[100%25%0Asecond::line%0D]"
    assert "\n" not in (line or "") and "\r" not in (line or "")


def failed_with(message: str) -> SimpleNamespace:
    """A failed report as pytest makes it, with the message of the line that failed."""
    longrepr = SimpleNamespace(reprcrash=SimpleNamespace(message=message))
    return SimpleNamespace(nodeid="t.py::t", failed=True, longrepr=longrepr)


@pytest.mark.parametrize(
    ("message", "shown"),
    [
        ("AssertionError: not ready\nassert 'failed' == 'ready'", "AssertionError: not ready"),
        ("KeyError: '100%'\r\nmore", "KeyError: '100%25'"),
        ("ValueError: a\rb", "ValueError: a"),
        ("E" * 299 + "%tail", "E" * 299 + "%25"),  # 300 characters, then escaped
    ],
)
def test_the_annotation_says_why_with_the_first_line_of_the_message(message: str, shown: str):
    line = failure_annotation(failed_with(message), {"GITHUB_ACTIONS": "true"})
    assert line == f"::error title=Test failed::t.py::t: {shown}"


def test_an_empty_message_adds_nothing_to_the_annotation():
    line = failure_annotation(failed_with(""), {"GITHUB_ACTIONS": "true"})
    assert line == "::error title=Test failed::t.py::t"


INNER_TESTS = """
import pytest

def test_fails():
    assert "secret-content" == "other"

@pytest.fixture
def broken_setup():
    raise RuntimeError("secret-setup")

def test_setup_fails(broken_setup):
    pass

@pytest.fixture
def broken_teardown():
    yield
    raise RuntimeError("secret-teardown")

def test_teardown_fails(broken_teardown):
    pass

def test_fails_twice(broken_teardown):
    assert False, "secret-body"

def test_passes():
    pass

@pytest.mark.parametrize("n", [1, 2])
def test_one_of_two_fails(n):
    assert n == 1
"""


def run_inner(tmp_path: Path, github: str | None) -> list[str]:
    """Run pytest with the real tests/conftest.py on a few tests of its own; return its lines."""
    (tmp_path / "test_inner.py").write_text(INNER_TESTS, encoding="utf-8")
    (tmp_path / "test_broken.py").write_text(
        "import a_package_that_is_not_installed_secret\n", encoding="utf-8"
    )
    environment = {k: v for k, v in os.environ.items() if k != "GITHUB_ACTIONS"}
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(TESTS), *filter(None, [environment.get("PYTHONPATH")])]
    )
    if github is not None:
        environment["GITHUB_ACTIONS"] = github
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "conftest",
            "-p",
            "no:cacheprovider",
            "-q",
            "--continue-on-collection-errors",
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 1, done.stdout + done.stderr
    return done.stdout.splitlines()


def test_pytest_prints_one_annotation_for_each_failed_test_and_says_why(
    tmp_path: Path,
):
    lines = run_inner(tmp_path, "true")
    annotations = [line for line in lines if line.startswith("::error")]
    assert sorted(annotations) == [
        "::error title=Test failed::test_inner.py::test_fails: "
        "AssertionError: assert 'secret-content' == 'other'",
        # body and teardown: once
        "::error title=Test failed::test_inner.py::test_fails_twice: AssertionError: secret-body",
        "::error title=Test failed::test_inner.py::test_one_of_two_fails[2]: assert 2 == 1",
        "::error title=Test failed::test_inner.py::test_setup_fails: RuntimeError: secret-setup",
        "::error title=Test failed::test_inner.py::test_teardown_fails: "
        "RuntimeError: secret-teardown",
        "::error title=Test file could not be loaded::test_broken.py",  # not importable
    ]


def test_pytest_prints_no_annotation_outside_github(tmp_path: Path):
    assert not [line for line in run_inner(tmp_path, None) if line.startswith("::error")]


def test_the_tests_run_where_the_argon2_package_is_not_installed(tmp_path: Path):
    """The smoke job installs only the ``ui`` extra; no password is hashed in its tests."""
    blocker = tmp_path / "blocker"
    blocker.mkdir()
    (blocker / "sitecustomize.py").write_text(
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] == 'argon2':\n"
        "            raise ModuleNotFoundError(\"No module named 'argon2'\", name='argon2')\n"
        "sys.meta_path.insert(0, Block())\n",
        encoding="utf-8",
    )
    inner = tmp_path / "inner"
    inner.mkdir()
    (inner / "test_inner.py").write_text("def test_ok():\n    pass\n", encoding="utf-8")
    environment = {**os.environ}
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(blocker), str(TESTS), *filter(None, [environment.get("PYTHONPATH")])]
    )
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "conftest", "-p", "no:cacheprovider", "-q"],
        cwd=inner,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stdout + done.stderr
