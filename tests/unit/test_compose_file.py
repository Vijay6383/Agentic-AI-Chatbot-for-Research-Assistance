"""compose.yaml, the Dockerfiles and .dockerignore, read as data. Nothing is built or started
here; the real start is checked by the smoke test (tests/smoke)."""

import re
import shlex
import tomllib
from pathlib import Path, PurePosixPath
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).parents[2]
COMPOSE_TEXT = (
    (ROOT / "compose.yaml").read_text(encoding="utf-8") if (ROOT / "compose.yaml").exists() else ""
)


@pytest.fixture(scope="module")
def compose() -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
    return loaded


@pytest.fixture(scope="module")
def services(compose: dict[str, Any]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = compose["services"]
    return found


def environment(service: dict[str, Any]) -> dict[str, str]:
    return {name: str(value) for name, value in service.get("environment", {}).items()}


def test_the_services_are_the_expected_ones(services: dict[str, dict[str, Any]]):
    assert set(services) == {
        "postgres",
        "qdrant",
        "migrate",
        "api",
        "worker",
        "ui",
        "ollama",
        "ollama-pull",
    }


def test_only_the_screen_and_the_api_publish_a_port_and_only_on_this_computer(
    services: dict[str, dict[str, Any]],
):
    published = {name: s["ports"] for name, s in services.items() if "ports" in s}
    assert set(published) == {"api", "ui"}
    assert published["api"] == ["127.0.0.1:${API_PORT:-8000}:8000"]
    assert published["ui"] == ["127.0.0.1:${UI_PORT:-8501}:8501"]
    for name, service in services.items():
        assert "expose" not in service or name in {"api", "ui"}


def test_every_variable_has_a_default_so_no_env_file_is_needed():
    assert COMPOSE_TEXT, "compose.yaml is missing"
    variables = re.findall(r"\$\{[^}]*\}", COMPOSE_TEXT)
    assert variables
    assert [v for v in variables if ":-" not in v] == []
    assert not re.search(r"\$[A-Za-z_]", COMPOSE_TEXT), "use ${NAME:-default}, never $NAME"


def test_an_env_file_is_read_when_it_exists_and_never_required(
    services: dict[str, dict[str, Any]],
):
    for name in ("api", "migrate"):
        assert services[name]["env_file"] == [{"path": ".env", "required": False}]


def test_the_databases_have_health_checks_and_nothing_starts_before_they_are_healthy(
    services: dict[str, dict[str, Any]],
):
    for name in ("postgres", "qdrant", "api", "ui"):
        check = services[name]["healthcheck"]
        assert check["test"] and check["interval"] and check["retries"]
    # Without -h the check asks the temporary server that the image runs on an empty volume,
    # which listens on its socket only; migrate would then find the port closed.
    assert "pg_isready -h 127.0.0.1 -U assistant -d assistant" in str(
        services["postgres"]["healthcheck"]["test"]
    )
    assert "/readyz" in str(services["qdrant"]["healthcheck"]["test"])
    for tool in ("curl", "wget"):  # the Qdrant image has neither
        assert tool not in str(services["qdrant"]["healthcheck"]["test"])
    assert "/health/ready" in str(services["api"]["healthcheck"]["test"])
    assert "_stcore/health" in str(services["ui"]["healthcheck"]["test"])
    assert services["migrate"]["depends_on"] == {"postgres": {"condition": "service_healthy"}}
    assert services["api"]["depends_on"] == {
        "postgres": {"condition": "service_healthy"},
        "qdrant": {"condition": "service_healthy"},
        "migrate": {"condition": "service_completed_successfully"},
    }
    assert services["ui"]["depends_on"] == {"api": {"condition": "service_healthy"}}


def test_the_migration_runs_first_from_the_same_image_as_the_api(
    services: dict[str, dict[str, Any]],
):
    assert services["migrate"]["command"] == ["python", "-m", "research_assistant.db.migrate"]
    assert services["migrate"]["image"] == services["api"]["image"]
    # One place builds the image, so Compose never builds and exports one tag twice at once.
    assert "build" in services["api"] and "build" not in services["migrate"]
    assert services["migrate"].get("restart", "no") == "no"


def test_the_images_are_pinned_to_the_versions_the_checks_on_github_use(
    services: dict[str, dict[str, Any]],
):
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert services["postgres"]["image"] == "postgres:17"
    assert services["qdrant"]["image"] == "qdrant/qdrant:v1.20.4"
    for image in (services["postgres"]["image"], services["qdrant"]["image"]):
        assert f"image: {image}" in ci
    for name in ("ollama", "ollama-pull"):
        assert re.fullmatch(r"ollama/ollama:\d+\.\d+\.\d+", services[name]["image"])


def test_inside_docker_the_services_find_each_other_by_name(services: dict[str, dict[str, Any]]):
    env = environment(services["api"])
    assert env["DATABASE_URL"].startswith("postgresql+psycopg://assistant:")
    assert env["DATABASE_URL"].endswith("@postgres:5432/assistant")
    assert env["QDRANT_URL"] == "http://qdrant:6333"
    assert environment(services["migrate"])["DATABASE_URL"] == env["DATABASE_URL"]
    assert environment(services["ui"])["API_URL"] == "http://api:8000"
    assert env["OLLAMA_BASE_URL"] == "${DOCKER_OLLAMA_URL:-http://host.docker.internal:11434}"
    for name in ("api", "worker"):  # the worker asks the model for summaries
        assert environment(services[name])["OLLAMA_BASE_URL"] == env["OLLAMA_BASE_URL"]
        assert "LLM_PROVIDER" in environment(services[name])
        assert services[name]["extra_hosts"] == ["host.docker.internal:host-gateway"]


def test_app_env_and_the_model_can_be_set_from_the_shell_and_default_to_the_normal_ones(
    services: dict[str, dict[str, Any]],
):
    env = environment(services["api"])
    assert env["APP_ENV"] == "${APP_ENV:-local}"
    assert env["LLM_PROVIDER"] == "${LLM_PROVIDER:-auto}"
    assert env["MAX_SUMMARY_TOKENS"] == "${MAX_SUMMARY_TOKENS:-}"  # empty: the default of the app
    assert env["HF_HUB_OFFLINE"] == "1"


def test_the_uploaded_files_go_to_an_absolute_folder_on_a_named_volume(
    compose: dict[str, Any], services: dict[str, dict[str, Any]]
):
    folder = environment(services["api"])["FILES_DIR"]
    assert PurePosixPath(folder).is_absolute()
    assert f"files:{folder}" in services["api"]["volumes"]
    assert set(compose["volumes"]) == {"postgres-data", "qdrant-data", "files", "ollama-data"}
    assert "postgres-data:/var/lib/postgresql/data" in services["postgres"]["volumes"]
    assert "qdrant-data:/qdrant/storage" in services["qdrant"]["volumes"]
    assert not any(
        isinstance(v, str) and v.startswith(("./", "/", ".."))
        for s in services.values()
        for v in s.get("volumes", [])
    )  # no folder of this computer


def test_the_local_model_is_only_started_when_asked_for(services: dict[str, dict[str, Any]]):
    assert {n for n, s in services.items() if "profiles" in s} == {"ollama", "ollama-pull"}
    for name in ("ollama", "ollama-pull"):
        assert services[name]["profiles"] == ["local-llm"]
        assert "ports" not in services[name]
    assert services["ollama-pull"]["entrypoint"] == ["ollama", "pull", "${OLLAMA_MODEL:-qwen3:8b}"]
    assert environment(services["ollama-pull"])["OLLAMA_HOST"] == "http://ollama:11434"
    assert services["ollama-pull"]["depends_on"] == {"ollama": {"condition": "service_healthy"}}
    for name in ("api", "migrate", "ui", "postgres", "qdrant"):
        assert "ollama" not in services[name].get("depends_on", {})


def test_qdrant_sends_no_usage_report(services: dict[str, dict[str, Any]]):
    assert environment(services["qdrant"])["QDRANT__TELEMETRY_DISABLED"] == "true"


def test_no_real_secret_is_in_the_file():
    assert COMPOSE_TEXT
    assert not re.search(r"gsk_|tvly-|sk-[A-Za-z0-9]{10}|BEGIN [A-Z ]*PRIVATE KEY", COMPOSE_TEXT)
    secrets = re.findall(r"^\s*(\w*(?:KEY|SECRET|PASSWORD|TOKEN)\w*):\s*(.*)$", COMPOSE_TEXT, re.M)
    allowed = {
        "POSTGRES_PASSWORD": "${POSTGRES_PASSWORD:-assistant}",
        "GROQ_API_KEY": "${GROQ_API_KEY:-}",
        "MAX_SUMMARY_TOKENS": "${MAX_SUMMARY_TOKENS:-}",  # a length
    }
    assert {name: value.strip() for name, value in secrets if name in allowed} == allowed
    assert [name for name, _ in secrets if name not in allowed] == []


# ---- the Dockerfiles -----------------------------------------------------------------------


def dockerfile(name: str) -> str:
    return (ROOT / "docker" / f"{name}.Dockerfile").read_text(encoding="utf-8")


def instructions(text: str) -> list[str]:
    """The lines of a Dockerfile, with continuations joined and comments dropped."""
    joined = re.sub(r"\\\r?\n", " ", text)
    return [
        line.strip() for line in joined.splitlines() if line.strip() and not line.startswith("#")
    ]


@pytest.mark.parametrize("name", ["api", "ui", "worker"])
def test_each_image_has_several_stages_a_pinned_base_and_a_user_that_is_not_root(name: str):
    lines = instructions(dockerfile(name))
    assert sum(line.startswith("FROM ") for line in lines) >= 3
    assert "FROM ghcr.io/astral-sh/uv:0.14.0 AS uv" in lines
    bases = [line for line in lines if line.startswith("FROM python:")]
    assert bases and all(line.startswith("FROM python:3.12-slim AS ") for line in bases)
    users = [line for line in lines if line.startswith("USER ")]
    assert users and users[-1] != "USER root" and users[-1] != "USER 0"
    assert lines[-1].startswith("CMD [")


EXTRAS = ("api", "ui", "worker")


@pytest.mark.parametrize("name", EXTRAS)
def test_each_image_installs_the_locked_packages_of_its_own_extra_only(name: str):
    syncs = [line for line in instructions(dockerfile(name)) if "uv sync" in line]
    assert syncs
    for line in syncs:
        assert "--locked" in line and "--no-dev" in line and "--all-extras" not in line
        assert f"--extra {name}" in line
        assert not [e for e in EXTRAS if e != name and f"--extra {e}" in line]


@pytest.mark.parametrize("name", ["api", "ui", "worker"])
def test_packages_are_installed_in_a_layer_before_the_source_code_is_copied(name: str):
    lines = instructions(dockerfile(name))
    first_sync = next(i for i, line in enumerate(lines) if "uv sync" in line)
    first_source = next(
        i for i, line in enumerate(lines) if re.match(r"COPY (--\S+ )*(src|ui)\b", line)
    )
    assert first_sync < first_source
    assert "--no-install-project" in lines[first_sync]


def env_of(lines: list[str]) -> dict[str, str]:
    """The variables the ENV instructions of the last stage set."""
    last_stage = [i for i, line in enumerate(lines) if line.startswith("FROM ")][-1]
    values: dict[str, str] = {}
    for line in lines[last_stage:]:
        if line.startswith("ENV "):
            values |= dict(part.split("=", 1) for part in shlex.split(line[4:]))
    return values


def test_the_api_image_has_the_models_inside_and_reads_them_offline():
    lines = instructions(dockerfile("api"))
    text = "\n".join(lines)
    assert "python docker/download_models.py" in text
    env = env_of(lines)
    assert env["MODELS_DIR"] == "/models" and env["HF_HUB_OFFLINE"] == "1"
    assert "COPY --from=models /models /models" in lines


def test_the_api_image_keeps_its_files_in_an_absolute_folder_the_user_may_write_to():
    lines = instructions(dockerfile("api"))
    assert env_of(lines)["FILES_DIR"] == "/data/files"
    assert any(re.match(r"RUN .*chown .*app.* /data/files", line) for line in lines)
    assert any(line.startswith("RUN") and "useradd" in line for line in lines)


def test_the_api_listens_on_every_address_of_the_container_only_here():
    assert "--host 0.0.0.0" in " ".join(instructions(dockerfile("api"))[-1:]).replace(
        '", "', " "
    ).replace('"', "")
    assert "0.0.0.0" not in (ROOT / "src" / "research_assistant" / "api" / "app.py").read_text(
        encoding="utf-8"
    )


def test_the_screen_image_listens_on_every_address_of_the_container_and_has_its_own_settings():
    last = instructions(dockerfile("ui"))[-1].replace('", "', " ").replace('"', "")
    assert "--server.address=0.0.0.0" in last and "ui/app.py" in last
    text = "\n".join(instructions(dockerfile("ui")))
    assert re.search(r"COPY .*\.streamlit", text)


def test_the_ignore_file_keeps_secrets_and_local_state_out_and_the_build_inputs_in():
    ignored = [
        line.strip().rstrip("/")
        for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    for name in (".git", ".env", ".local", "venv", ".venv", "data", ".superpowers"):
        assert name in ignored
    assert "**/__pycache__" in ignored
    # The package build reads these, so they must reach the image.
    for name in (
        "README.md",
        "LICENSE",
        "pyproject.toml",
        "uv.lock",
        "src",
        "ui",
        ".streamlit",
        "docker",
    ):
        assert name not in ignored and not any(pattern == f"{name}/**" for pattern in ignored)
        assert (ROOT / name).exists()
    assert "!.env.example" not in ignored  # nothing is let back in by accident


def test_the_files_that_the_package_build_reads_are_copied_into_the_api_image():
    text = "\n".join(instructions(dockerfile("api")))
    assert re.search(r"COPY .*README\.md.*LICENSE", text)
    assert re.search(r"COPY .*\bsrc\b", text)


def test_the_screen_never_shows_a_stack_trace_and_sends_no_usage_report():
    settings = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert settings["client"]["showErrorDetails"] == "none"
    assert settings["browser"]["gatherUsageStats"] is False
    assert settings["server"] == {"address": "127.0.0.1", "maxUploadSize": 50}


@pytest.mark.parametrize("name", [".dockerignore", ".gitignore"])
def test_the_secrets_file_of_the_screen_is_kept_out_of_images_and_of_git(name: str):
    lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
    assert ".streamlit/secrets.toml" in [line.strip() for line in lines]


def test_the_api_runs_from_a_folder_that_only_root_can_write_to():
    lines = instructions(dockerfile("api"))
    last_stage = [i for i, line in enumerate(lines) if line.startswith("FROM ")][-1]
    workdirs = [line for line in lines[last_stage:] if line.startswith("WORKDIR ")]
    # python -m puts the current folder on the import path, so it must not be writable by the app
    assert workdirs == ["WORKDIR /app"]
    assert not any("chown" in line and "/app" in line for line in lines)


@pytest.mark.parametrize("name", ["api", "ui", "worker"])
def test_the_working_folder_is_made_by_root_before_the_user_is_switched(name: str):
    """BuildKit makes a missing WORKDIR with the owner that USER names at that point."""
    lines = instructions(dockerfile(name))
    last_stage = [i for i, line in enumerate(lines) if line.startswith("FROM ")][-1]
    stage = lines[last_stage:]
    workdir = next(i for i, line in enumerate(stage) if line.startswith("WORKDIR /app"))
    user = next(i for i, line in enumerate(stage) if line.startswith("USER "))
    assert workdir < user


def test_the_worker_has_an_image_of_its_own_and_comes_back_after_a_crash(
    services: dict[str, dict[str, Any]],
):
    worker, api = services["worker"], services["api"]
    assert worker["command"] == ["python", "-m", "research_assistant.jobs.worker"]
    # One image name for each service that builds (a tag is never built twice at once).
    assert worker["build"] == {"context": ".", "dockerfile": "docker/worker.Dockerfile"}
    assert worker["image"] == "research-assistant-worker:local" != api["image"]
    assert worker["restart"] == "unless-stopped"
    assert "ports" not in worker and "expose" not in worker
    assert worker["depends_on"] == api["depends_on"]  # waits for the databases and the migration
    env = environment(worker)
    assert env["HF_HUB_OFFLINE"] == "1" and env["FILES_DIR"] == environment(api)["FILES_DIR"]
    assert worker["volumes"] == api["volumes"]  # the same files volume as the API
    assert worker["env_file"] == api["env_file"]
    # SIGTERM gives the job back at once; the time Docker allows is not shorter than that needs.
    assert int(str(worker["stop_grace_period"]).removesuffix("s")) >= 10
    builders = [name for name, service in services.items() if "build" in service]
    assert sorted(builders) == ["api", "ui", "worker"]
    images = [services[name]["image"] for name in builders]
    assert len(set(images)) == 3


def test_the_worker_image_has_docling_and_its_models_inside_and_no_fastapi():
    lines = instructions(dockerfile("worker"))
    text = "\n".join(lines)
    assert "python docker/download_models.py --docling" in text
    env = env_of(lines)
    assert env["MODELS_DIR"] == "/models" and env["HF_HUB_OFFLINE"] == "1"
    assert "COPY --from=models /models /models" in lines
    assert lines[-1] == 'CMD ["python", "-m", "research_assistant.jobs.worker"]'
    assert "--extra api" not in text and "fastapi" not in text.lower()


def test_the_worker_image_has_fonts_for_pdfs_that_do_not_embed_theirs():
    """A PDF is drawn for the layout model with the fonts of the system, and python:slim has
    none: headings and footnotes were lost. Only the last stage reads files."""
    lines = instructions(dockerfile("worker"))
    last_stage = [i for i, line in enumerate(lines) if line.startswith("FROM ")][-1]
    assert any(
        re.match(r"RUN .*apt-get install [^&]*\bfonts-liberation\b", line)
        for line in lines[last_stage:]
    )


def test_the_worker_writes_to_the_files_volume_as_the_same_user_as_the_api():
    def user_and_folder(name: str) -> tuple[str, str]:
        lines = instructions(dockerfile(name))
        add_user = next(line for line in lines if "useradd" in line)
        return re.search(r"--uid (\d+)", add_user).group(1), env_of(lines)["FILES_DIR"]  # type: ignore[union-attr]

    assert user_and_folder("worker") == user_and_folder("api") == ("10001", "/data/files")
    lines = instructions(dockerfile("worker"))
    assert any(re.match(r"RUN .*chown .*app.* /data/files", line) for line in lines)
    last_stage = [i for i, line in enumerate(lines) if line.startswith("FROM ")][-1]
    assert not any("chown" in line and "/app" in line for line in lines[last_stage:])


def test_the_download_script_takes_docling_only_when_asked():
    text = (ROOT / "docker" / "download_models.py").read_text(encoding="utf-8")
    assert '"--docling" in arguments' in text
    api_text = "\n".join(instructions(dockerfile("api")))
    assert "download_models.py" in api_text and "--docling" not in api_text
