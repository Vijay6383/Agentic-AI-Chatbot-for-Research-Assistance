"""Settings, read from environment variables (and from .env outside tests)."""

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Every setting has a name without prefix, for example GROQ_API_KEY.

    An empty value (``GROQ_API_KEY=``) counts as not set, so ``.env.example`` can be
    copied as it is. The defaults match ``scripts/dev_services.ps1``.
    """

    model_config = SettingsConfigDict(env_ignore_empty=True, extra="ignore")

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
    chunker: Literal["structural-v1", "fixed-v1"] = "structural-v1"
    sandbox_socket: Path | None = None

    max_file_mb: int = 50
    max_pages: int = 1000
    max_documents: int = 200
    evidence_threshold: float = 0.0

    demo_accounts: bool = True
    app_env: Literal["local", "test"] = "local"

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


def find_env_file(start: Path = Path(__file__)) -> Path | None:
    """The ``.env`` of the project that contains ``start``, or None.

    The project root is the nearest folder above ``start`` with a ``pyproject.toml``.
    An installed copy has no such folder around it, so it reads only real environment
    variables.
    """
    for folder in start.resolve().parents:
        if (folder / "pyproject.toml").is_file():
            return folder / ".env"
    return None


@lru_cache
def get_settings() -> Settings:
    """Settings for the running program. Reads ``.env`` unless ``APP_ENV=test``."""
    if os.environ.get("APP_ENV") == "test":
        return Settings()
    return Settings(_env_file=find_env_file())
