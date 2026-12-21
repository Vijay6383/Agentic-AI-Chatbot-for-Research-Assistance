from pathlib import Path

import pytest
from pydantic import ValidationError

from research_assistant import config
from research_assistant.config import Settings, find_env_file, get_settings


def test_auto_provider_uses_groq_when_key_present():
    assert Settings(groq_api_key="k", llm_provider="auto").resolved_provider() == "groq"


def test_auto_provider_falls_back_to_ollama():
    assert Settings(groq_api_key=None, llm_provider="auto").resolved_provider() == "ollama"


def test_scripted_provider_is_refused_outside_tests():
    with pytest.raises(ValidationError):
        Settings(llm_provider="scripted", app_env="local")


def test_secrets_never_appear_in_repr():
    assert "k-123" not in repr(Settings(groq_api_key="k-123"))


def test_empty_key_counts_as_unset(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    settings = Settings()
    assert settings.groq_api_key is None
    assert settings.resolved_provider() == "ollama"


@pytest.fixture
def dotenv_dir(tmp_path: Path, monkeypatch):
    (tmp_path / ".env").write_text("GROQ_API_KEY=from-file\nTAVILY_API_KEY=\n")
    monkeypatch.setattr(config, "find_env_file", lambda: tmp_path / ".env")
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def test_dotenv_is_read_outside_tests(dotenv_dir, monkeypatch):
    monkeypatch.setenv("APP_ENV", "local")
    settings = get_settings()
    assert settings.groq_api_key is not None
    assert settings.groq_api_key.get_secret_value() == "from-file"
    assert settings.tavily_api_key is None


def test_dotenv_is_ignored_in_tests(dotenv_dir, monkeypatch):
    monkeypatch.setenv("APP_ENV", "test")
    assert get_settings().groq_api_key is None


def test_env_file_is_found_from_the_project_root_not_the_current_folder(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("")
    package = tmp_path / "src" / "pkg"
    package.mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert find_env_file(package / "config.py") == (tmp_path / ".env").resolve()


def test_installed_copy_without_a_project_root_still_starts(tmp_path, monkeypatch):
    site_packages = tmp_path / "site-packages" / "pkg"
    site_packages.mkdir(parents=True)
    assert find_env_file(site_packages / "config.py") is None
    monkeypatch.setattr(config, "find_env_file", lambda: None)
    monkeypatch.setenv("APP_ENV", "local")
    get_settings.cache_clear()
    try:
        assert get_settings().groq_api_key is None
    finally:
        get_settings.cache_clear()


def test_qdrant_prefix_is_empty_unless_set(monkeypatch):
    # The test fixture always sets it, so remove it here.
    monkeypatch.delenv("QDRANT_PREFIX")
    assert Settings().qdrant_prefix == ""


def test_chunker_is_fixed_until_the_structural_chunker_exists():
    assert Settings().chunker == "fixed-v1"


def test_a_relative_files_folder_is_inside_the_project_whatever_the_current_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    root = config.project_root()
    assert root is not None and (root / "pyproject.toml").is_file()
    assert Settings().files_dir == root / "data" / "files"


def test_an_absolute_files_folder_is_kept(tmp_path: Path):
    assert Settings(files_dir=tmp_path).files_dir == tmp_path  # type: ignore[arg-type]
