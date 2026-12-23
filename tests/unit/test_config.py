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


def test_documents_are_split_by_structure_by_default():
    assert Settings().chunker == "structural-v1"


def test_the_longest_document_to_summarize_can_be_set(monkeypatch: pytest.MonkeyPatch):
    assert Settings().max_summary_tokens == 60_000
    monkeypatch.setenv("MAX_SUMMARY_TOKENS", "90000")
    assert Settings().max_summary_tokens == 90_000
    for wrong in ("0", "90001"):
        monkeypatch.setenv("MAX_SUMMARY_TOKENS", wrong)
        with pytest.raises(ValidationError, match="max_summary_tokens"):
            Settings()


def test_a_relative_files_folder_is_inside_the_project_whatever_the_current_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    root = config.project_root()
    assert root is not None and (root / "pyproject.toml").is_file()
    assert Settings().files_dir == root / "data" / "files"


def test_an_absolute_files_folder_is_kept(tmp_path: Path):
    assert Settings(files_dir=tmp_path).files_dir == tmp_path  # type: ignore[arg-type]


# ---- addresses that could leak a password ----------------------------------------------------

ADDRESS_SETTINGS = {
    "DATABASE_URL": "postgresql+psycopg://me:{pw}@127.0.0.1:5433/assistant",
    "QDRANT_URL": "http://me:{pw}@127.0.0.1:6333",
    "OLLAMA_BASE_URL": "http://me:{pw}@127.0.0.1:11434",
}
# Pieces that read like a password, and an address with them is one that can never work.
BAD_PASSWORDS = ["Zq7a/Zq7b", "Zq7a?Zq7b", "Zq7a#Zq7b", "Zq7a@Zq7b"]
SPEC_MESSAGE = (
    "{name} is not a valid address. Special characters in the user name or password must be "
    "percent-encoded, for example %2F for / and %40 for @."
)


def given(name: str, address: str) -> dict[str, str]:
    return {name.lower(): address}


@pytest.mark.parametrize("name", ADDRESS_SETTINGS)
@pytest.mark.parametrize("password", BAD_PASSWORDS)
@pytest.mark.parametrize("scheme", [True, False])
def test_an_address_with_an_unencoded_special_character_is_refused_without_its_value(
    name: str, password: str, scheme: bool
):
    address = ADDRESS_SETTINGS[name].format(pw=password)
    if not scheme:
        address = address.split("://", 1)[1]
    with pytest.raises(ValidationError) as caught:
        Settings(**given(name, address))  # type: ignore[arg-type]
    assert "Zq7" not in str(caught.value)  # pydantic's own text does not repeat the value
    assert config.start_message(caught.value) == SPEC_MESSAGE.format(name=name)


@pytest.mark.parametrize("name", ADDRESS_SETTINGS)
def test_an_encoded_password_and_ordinary_addresses_are_accepted(name: str):
    encoded = ADDRESS_SETTINGS[name].format(pw="Zq7a%2FZq7b%40%3F%23")
    assert getattr(Settings(**given(name, encoded)), name.lower())  # type: ignore[arg-type]
    plain = ADDRESS_SETTINGS[name].format(pw="pw").replace("me:pw@", "")
    assert getattr(Settings(**given(name, plain)), name.lower()) == plain  # type: ignore[arg-type]


def test_the_default_addresses_are_valid():
    Settings()


def test_no_value_of_any_setting_appears_in_any_start_error(monkeypatch: pytest.MonkeyPatch):
    for name, value in {
        "LLM_PROVIDER": "Zq7-not-a-provider",
        "MAX_FILE_MB": "Zq7-not-a-number",
        "GROQ_API_KEY": "gsk_Zq7realkey",
        "TAVILY_API_KEY": "tvly_Zq7realkey",
        "JWT_SECRET": "Zq7" * 20,
        "DATABASE_URL": "postgresql+psycopg://me:Zq7@Zq7@127.0.0.1/x",
    }.items():
        monkeypatch.setenv(name, value)
    config.get_settings.cache_clear()
    with pytest.raises(ValidationError) as caught:
        config.get_settings()
    assert "Zq7" not in str(caught.value)
    with pytest.raises(SystemExit) as stopped:
        config.settings_or_exit()
    message = str(stopped.value)
    assert "Zq7" not in message and "LLM_PROVIDER" in message and "MAX_FILE_MB" in message
    assert "DATABASE_URL" in message
