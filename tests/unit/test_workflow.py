"""The checks on GitHub (.github/workflows/ci.yml), read as data."""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

TEXT = (Path(__file__).parents[2] / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
WORKFLOW: dict[str, Any] = yaml.safe_load(TEXT)


CURRENT = {
    "actions/checkout": "3d3c42e5aac5ba805825da76410c181273ba90b1  # v7.0.1",
    "astral-sh/setup-uv": "36300bab3f61b84e19f32b6bd26b7897f3c7e951  # v10.4.2",
    "actions/cache": "55cc8345863c7cc4c66a329aec7e433d2d1c52a9  # v6.1.0",
}


def test_the_actions_are_the_current_majors():
    for action, pin in CURRENT.items():
        sha, version = pin.split("  # ")
        assert f"{action}@{sha} # {version}" in TEXT
    assert len(re.findall(r"uses:", TEXT)) == len(re.findall(r"@[0-9a-f]{40} # v(7|10|6)\.", TEXT))


def test_checkout_keeps_no_credentials_because_no_job_pushes():
    steps = [s for job in WORKFLOW["jobs"].values() for s in job["steps"]]
    checkouts = [s for s in steps if s.get("uses", "").startswith("actions/checkout@")]
    assert len(checkouts) == 3
    assert all(s["with"] == {"persist-credentials": False} for s in checkouts)


def test_the_postgres_service_is_checked_on_the_network_address():
    options = WORKFLOW["jobs"]["integration"]["services"]["postgres"]["options"]
    assert "pg_isready -h 127.0.0.1 -U assistant" in options


def test_the_qdrant_wait_retries_every_kind_of_error():
    assert "--retry-all-errors" in TEXT and "--retry-connrefused" not in TEXT


def test_every_action_is_pinned_to_a_commit_with_its_version_in_a_comment():
    uses = re.findall(r"^\s*(?:-\s+)?uses:\s*(\S+)\s*(#.*)?$", TEXT, re.M)
    assert uses
    for action, comment in uses:
        assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", action), action
        assert re.fullmatch(r"#\s*v\d+\.\d+\.\d+", comment.strip()), (action, comment)


@pytest.mark.parametrize("job", ["checks", "integration", "smoke"])
def test_a_commit_is_checked_once_pushes_always_and_pull_requests_from_forks_only(job: str):
    condition = WORKFLOW["jobs"][job]["if"]
    assert condition == "github.event_name == 'push' || github.event.pull_request.head.repo.fork"


def test_the_smoke_job_runs_the_smoke_test_with_docker_and_the_others_wait_for_the_checks():
    jobs = WORKFLOW["jobs"]
    runs = [step.get("run", "") for step in jobs["smoke"]["steps"]]
    assert any(run.startswith("uv run pytest tests/smoke --compose") for run in runs)
    assert jobs["smoke"]["needs"] == "checks" and jobs["integration"]["needs"] == "checks"


def test_the_integration_job_waits_for_qdrant_and_keeps_the_models_in_the_cache():
    runs = [step.get("run", "") for step in WORKFLOW["jobs"]["integration"]["steps"]]
    wait = next(i for i, run in enumerate(runs) if "6333/readyz" in run)
    tests = next(i for i, run in enumerate(runs) if "pytest tests/integration" in run)
    assert wait < tests
    assert any(
        "actions/cache@" in step.get("uses", "")
        for step in WORKFLOW["jobs"]["integration"]["steps"]
    )


def test_the_models_in_the_cache_are_looked_up_again_when_what_decides_the_download_changes():
    steps = WORKFLOW["jobs"]["integration"]["steps"]
    cache = next(step for step in steps if "actions/cache@" in step.get("uses", ""))
    key = cache["with"]["key"]
    for what in (
        "docker/download_models.py",
        "src/research_assistant/config.py",
        "src/research_assistant/parsing/docling_reader.py",
        "uv.lock",
    ):
        assert f"'{what}'" in key, what


def test_a_small_search_benchmark_is_compared_with_its_baseline_on_cached_data():
    steps = WORKFLOW["jobs"]["integration"]["steps"]
    runs = [step.get("run", "") for step in steps]
    assert (
        "uv run python -m benchmarks.run_search --dataset small "
        "--baseline benchmarks/baseline_small.json" in runs
    )
    assert (Path(__file__).parents[2] / "benchmarks" / "baseline_small.json").is_file()
    cached = [s["with"] for s in steps if s.get("uses", "").startswith("actions/cache@")]
    [data] = [c for c in cached if c["path"].endswith("/datasets")]
    assert "'benchmarks/beir.py'" in data["key"]  # the pinned revisions are written there


def test_docling_and_pytorch_are_installed_only_where_a_test_reads_files_with_them():
    """The checks job (lint and unit tests) does not need them: tests that read with Docling are
    in tests/integration. They need the models too, downloaded with --docling."""
    assert "--all-extras" not in TEXT
    with_worker = [name for name, job in WORKFLOW["jobs"].items() if "--extra worker" in str(job)]
    assert with_worker == ["integration"]
    runs = [step.get("run", "") for step in WORKFLOW["jobs"]["integration"]["steps"]]
    assert any("download_models.py --docling" in run for run in runs)


def test_the_type_check_covers_the_screen_and_the_benchmark_too():
    assert "uv run mypy src ui benchmarks" in TEXT


def test_the_types_are_checked_for_linux_and_for_windows():
    """mypy checks for the platform it runs on: the job runs on Linux, so Windows is named."""
    runs = [step.get("run", "") for step in WORKFLOW["jobs"]["checks"]["steps"]]
    assert WORKFLOW["jobs"]["checks"]["runs-on"] == "ubuntu-latest"
    assert "uv run mypy src ui benchmarks" in runs
    assert "uv run mypy --platform win32 src ui benchmarks" in runs


def test_every_folder_of_tests_is_run_by_some_job():
    """A folder that no job runs is checked by nobody on GitHub."""
    tests_dir = Path(__file__).parents[1]
    folders = {p.parent.relative_to(tests_dir).parts[0] for p in tests_dir.glob("*/**/test_*.py")}
    runs = " ".join(
        step.get("run", "") for job in WORKFLOW["jobs"].values() for step in job["steps"]
    )
    assert {"unit", "integration", "security", "smoke"} <= folders
    assert [f for f in sorted(folders) if f"tests/{f}" not in runs] == []


def test_a_configured_qdrant_counts_in_every_folder_that_runs_with_services():
    """Read by its path: ``import conftest`` gets whichever of the several conftest.py files
    was imported first."""
    source = (Path(__file__).parents[1] / "conftest.py").read_text(encoding="utf-8")
    [folders] = re.findall(r"_INTEGRATION_DIRS = \((.*?)\)\n", source, flags=re.DOTALL)
    assert re.findall(r'"(\w+)"', folders) == ["integration", "security"]
