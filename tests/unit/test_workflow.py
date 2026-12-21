"""The checks on GitHub (.github/workflows/ci.yml), read as data."""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

TEXT = (Path(__file__).parents[2] / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
WORKFLOW: dict[str, Any] = yaml.safe_load(TEXT)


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


def test_docling_and_pytorch_are_not_installed_where_no_test_needs_them_yet():
    assert "--all-extras" not in TEXT and "--extra worker" not in TEXT


def test_the_type_check_covers_the_screen_too():
    assert "uv run mypy src ui" in TEXT
