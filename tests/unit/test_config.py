from pathlib import Path

import pytest
from pydantic import ValidationError

from research_assistant.config import Settings, get_settings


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
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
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
