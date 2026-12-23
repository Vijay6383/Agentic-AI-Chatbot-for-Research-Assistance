"""Settings, read from environment variables (and from .env outside tests)."""

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self
from urllib.parse import urlsplit

from pydantic import (
    Field,
    SecretStr,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Every setting has a name without prefix, for example GROQ_API_KEY.

    An empty value (``GROQ_API_KEY=``) counts as not set, so ``.env.example`` can be
    copied as it is. The defaults match ``scripts/dev_services.ps1``.
    """

    # Pydantic's error text repeats the value it was given, which here can be a key or a password.
    model_config = SettingsConfigDict(
        env_ignore_empty=True, extra="ignore", hide_input_in_errors=True
    )

    # The password here is only the local development value used by dev_services.ps1.
    database_url: str = Field(
        default="postgresql+psycopg://assistant:assistant@127.0.0.1:5433/assistant",
        repr=False,
    )
    qdrant_url: str = "http://127.0.0.1:6333"
    # Put in front of every Qdrant collection and alias name, so installations can share one Qdrant.
    qdrant_prefix: str = ""
    files_dir: Path = Path("data/files")
    models_dir: Path = Path("~/.cache/research-assistant/models")

    jwt_secret: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    tavily_api_key: SecretStr | None = None

    llm_provider: Literal["auto", "groq", "ollama", "scripted"] = "auto"
    groq_model: str = "openai/gpt-oss-120b"
    ollama_model: str = "qwen3:8b"
    ollama_base_url: str = "http://localhost:11434"

    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    # How new documents are split. After a change, ``research-assistant reindex`` moves to it.
    chunker: Literal["structural-v1", "fixed-v1"] = "structural-v1"
    sandbox_socket: Path | None = None

    max_file_mb: int = 50
    max_pages: int = 1000
    max_documents: int = 200
    # The longest document that is summarized as a whole; roughly 100 pages. More would use up most
    # of what Groq's free plan gives for a day. Fewer than one part (``PART_TOKENS``) make no sense.
    # Up to 90,000, slides (many short sections, so many parts) make about 81 parts, and the text
    # about each has room for one statement with its source. With 120 parts qwen3:8b named none.
    max_summary_tokens: int = Field(default=60_000, ge=3_000, le=90_000)
    # The lowest score of the reranking model that counts as a find. It drops only the clearest
    # misses: texts about nothing of the kind score -10.9 to -11.3, and the right table for a short
    # question scored -9.9. A higher score proves nothing: passages without the answer scored up
    # to +1.0.
    evidence_threshold: float = -10.5

    demo_accounts: bool = True
    app_env: Literal["local", "test"] = "local"

    @field_validator("database_url", "qdrant_url", "ollama_base_url")
    @classmethod
    def _address_that_can_work(cls, value: str, info: ValidationInfo) -> str:
        """Refuse an address that could never work, and whose password could be shown or logged.

        A special character in the user name or password has to be percent-encoded. Written
        raw (``/``, ``?``, ``#``, ``@``) it ends the part before the host too early or late, and
        pieces of the password would be read as a host and a port, and end up in an error text.
        """
        if not _address_is_clean(value):
            raise ValueError(
                f"{str(info.field_name).upper()} is not a valid address. Special characters in "
                "the user name or password must be percent-encoded, for example %2F for / "
                "and %40 for @."
            )
        return value

    @field_validator("files_dir")
    @classmethod
    def _files_dir_from_project_root(cls, value: Path) -> Path:
        """A relative folder means "inside the project", whatever the current folder is."""
        value = value.expanduser()
        root = project_root()
        return value if value.is_absolute() or root is None else root / value

    @model_validator(mode="after")
    def _scripted_only_in_tests(self) -> Self:
        if self.llm_provider == "scripted" and self.app_env != "test":
            raise ValueError("llm_provider 'scripted' is only allowed when app_env is 'test'")
        return self

    def resolved_provider(self) -> Literal["groq", "ollama", "scripted"]:
        """The chat provider to use: 'auto' means Groq when a key is set, else Ollama."""
        if self.llm_provider == "auto":
            return "groq" if self.groq_api_key is not None else "ollama"
        return self.llm_provider


def _split_address(url: str) -> tuple[str, str, str]:
    """(scheme and ://, the part up to the first /, ? or #, the rest)."""
    scheme, separator, rest = url.partition("://")
    if not separator:
        scheme, rest = "", url
    ends = [i for i in (rest.find(mark) for mark in "/?#") if i != -1]
    end = min(ends, default=len(rest))
    return scheme + separator, rest[:end], rest[end:]


def _address_is_clean(url: str) -> bool:
    """At most one @ in the part before the first /, ? or #, no @ after it, and a host and port
    that can be read. A scheme is not required."""
    _, authority, tail = _split_address(url)
    if authority.count("@") > 1 or "@" in tail:
        return False
    try:
        parts = urlsplit("//" + authority.rsplit("@", 1)[-1])
        parts.port  # noqa: B018 (reading it raises for a port that is not a number)
    except ValueError:
        return False
    return True


def redact_url(url: str) -> str:
    """The address without a user name and password ("http://me:pw@host:1/x" gives
    "http://host:1/x"). Every address goes through this before it is shown or logged.

    Settings refuse an address that is not clean (see ``_address_is_clean``), so this normally
    cuts one user name and password. As a second line of defence it cuts at the last @ of
    everything after the scheme, so even an address that was not checked shows nothing that
    stood before an @."""
    scheme, separator, rest = url.partition("://")
    if not separator:
        scheme, rest = "", url
    return f"{scheme}{separator}{rest.rsplit('@', 1)[-1]}"


def start_message(error: ValidationError) -> str:
    """What is wrong with the settings, one line each, naming each setting and never showing
    its value (the ``input`` of an error is left out)."""
    lines = []
    for problem in error.errors(include_input=False, include_url=False, include_context=False):
        name = str(problem["loc"][0]).upper() if problem["loc"] else "The settings"
        text = problem["msg"].removeprefix("Value error, ")
        lines.append(text if text.startswith(name) else f"{name}: {text}")
    return "\n".join(lines)


def settings_or_exit() -> "Settings":
    """The settings, or the end of the program with a plain message and no stack trace."""
    try:
        return get_settings()
    except ValidationError as error:
        raise SystemExit(start_message(error)) from None


def project_root(start: Path = Path(__file__)) -> Path | None:
    """The nearest folder above ``start`` with a ``pyproject.toml``, or None.

    An installed copy has no such folder around it.
    """
    for folder in start.resolve().parents:
        if (folder / "pyproject.toml").is_file():
            return folder
    return None


def find_env_file(start: Path = Path(__file__)) -> Path | None:
    """The ``.env`` of the project that contains ``start``, or None.

    An installed copy has no project around it, so it reads only real environment variables.
    """
    root = project_root(start)
    return None if root is None else root / ".env"


@lru_cache
def get_settings() -> Settings:
    """Settings for the running program. Reads ``.env`` unless ``APP_ENV=test``."""
    if os.environ.get("APP_ENV") == "test":
        return Settings()
    return Settings(_env_file=find_env_file())
