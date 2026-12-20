"""Shared fixtures.

Every test starts with a known environment. Integration tests that use Postgres run
against a separate database (the configured name plus ``_test``), never the real one.
"""

import os
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

import pytest
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from research_assistant.config import Settings, get_settings

if TYPE_CHECKING:
    from research_assistant.db.models import User
    from research_assistant.search.embedder import Embedder
    from research_assistant.search.index import ChunkIndex


# Read before any fixture clears the environment: CI sets these for integration tests.
_SERVICE_VARIABLES = {
    name: os.environ[name] for name in ("DATABASE_URL", "QDRANT_URL") if name in os.environ
}
_INTEGRATION_DIR = Path(__file__).parent / "integration"

# Every Qdrant collection and alias a test makes starts with this, so a test can never touch
# the ones the program uses. It is one letter because Qdrant on Windows fails to create the
# indexes of a collection whose name is longer than 41 characters (the data folder's path
# becomes too long); "chunks__bge-small-en-v1-5__structural-v1" alone is 40.
TEST_QDRANT_PREFIX = "t"
_TEST_NAME = re.compile(r"t[a-z0-9_-]{0,3}chunks(__.*|-active)")


def derive_test_url(configured_url: str) -> URL:
    """The configured URL with ``_test`` added to the database name."""
    url = make_url(configured_url)
    if url.database is None:
        raise ValueError("DATABASE_URL has no database name")
    return url.set(database=f"{url.database}_test")


def _configured_test_url() -> URL:
    """The test database for the DATABASE_URL given by CI or the default; no connection."""
    return derive_test_url(_SERVICE_VARIABLES.get("DATABASE_URL") or Settings().database_url)


def refuse_unless_test_database(engine: Engine) -> None:
    if not (engine.url.database or "").endswith("_test"):
        raise RuntimeError(
            f"Refusing to clean database {engine.url.database!r}: its name must end in '_test'"
        )


def empty_all_tables(engine: Engine) -> None:
    from research_assistant.db.models import Base

    refuse_unless_test_database(engine)
    names = [t.name for t in Base.metadata.sorted_tables]
    with engine.begin() as connection:
        connection.execute(text("TRUNCATE " + ", ".join(f'"{n}"' for n in names) + " CASCADE"))


def _is_integration(request: pytest.FixtureRequest) -> bool:
    return _INTEGRATION_DIR in request.path.parents


@pytest.fixture(scope="session")
def _test_database_url() -> URL:
    """Create the test database if needed. Skip (or fail in CI) when Postgres is down."""
    url = _configured_test_url()
    admin = create_engine(
        url.set(database="postgres"),
        isolation_level="AUTOCOMMIT",
        connect_args={"connect_timeout": 2},
    )
    try:
        with admin.connect() as connection:
            exists = connection.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": url.database}
            ).scalar()
            if not exists:
                connection.execute(text(f'CREATE DATABASE "{url.database}"'))
    except OperationalError as error:
        message = (
            "Postgres is not reachable. Start it with: scripts/dev_services.ps1 start "
            f"({str(error.orig).strip().splitlines()[-1]})"
        )
        if os.environ.get("CI") == "true":
            pytest.fail(message, pytrace=False)
        pytest.skip(message)
    finally:
        admin.dispose()
    return url


@pytest.fixture(scope="session")
def _migrated_test_database(_test_database_url: URL) -> Iterator[None]:
    """Point the program at the test database and migrate it once per session."""
    from research_assistant.db.migrate import upgrade_database
    from research_assistant.db.session import get_engine

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("DATABASE_URL", _test_database_url.render_as_string(hide_password=False))
        get_settings.cache_clear()
        get_engine.cache_clear()
        upgrade_database()
        yield
        get_engine().dispose()
        get_engine.cache_clear()
        get_settings.cache_clear()


@pytest.fixture(autouse=True)
def _clean_environment(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """No variable from the machine reaches a test; the settings cache starts empty.

    In every folder the database address is the test database, so no test can reach the
    real one by mistake. Nothing connects here: Postgres is needed only by tests that use
    ``db`` (or open their own connection).
    """
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("QDRANT_PREFIX", TEST_QDRANT_PREFIX)
    monkeypatch.setenv("DATABASE_URL", _configured_test_url().render_as_string(hide_password=False))
    if _is_integration(request) and "QDRANT_URL" in _SERVICE_VARIABLES:
        monkeypatch.setenv("QDRANT_URL", _SERVICE_VARIABLES["QDRANT_URL"])
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def _prepared_database(_migrated_test_database: None) -> None:
    """The test database, migrated, with every table empty."""
    from research_assistant.db.session import get_engine

    empty_all_tables(get_engine())


@pytest.fixture
def db(_prepared_database: None) -> Iterator[Session]:
    from research_assistant.db.session import get_engine

    with Session(get_engine(), expire_on_commit=False) as session:
        yield session


@pytest.fixture
def make_user(db: Session) -> "Callable[..., User]":
    from research_assistant.db.models import User

    def make(email: str = "a@example.com") -> User:
        user = User(email=email, password_hash="not-a-real-hash")
        db.add(user)
        db.commit()
        return user

    return make


@pytest.fixture
def make_pdf(tmp_path: Path) -> Callable[[list[list[str]]], Path]:
    """Build a PDF with one entry per page; each entry lists that page's lines of text.

    An empty list makes an empty page.
    """
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot
    from matplotlib.backends.backend_pdf import PdfPages

    def make(pages: list[list[str]]) -> Path:
        path = tmp_path / f"built-{len(list(tmp_path.glob('built-*.pdf')))}.pdf"
        with PdfPages(path) as pdf:
            for lines in pages:
                figure = pyplot.figure()
                for number, line in enumerate(lines):
                    figure.text(0.1, 0.9 - 0.05 * number, line)
                pdf.savefig(figure)
                pyplot.close(figure)
        return path

    return make


@pytest.fixture
def two_page_pdf(make_pdf: Callable[[list[list[str]]], Path]) -> Path:
    return make_pdf([["First page text"], ["Second page text"]])


def refuse_unless_test_name(name: str) -> None:
    if not _TEST_NAME.fullmatch(name):
        raise RuntimeError(f"Refusing to delete Qdrant name {name!r}: it is not a test name")


def delete_test_qdrant_objects(client: QdrantClient) -> None:
    """Delete the collections and aliases the tests make, and nothing else."""
    for alias in client.get_aliases().aliases:
        if _TEST_NAME.fullmatch(alias.alias_name):
            client.update_collection_aliases(
                [
                    models.DeleteAliasOperation(
                        delete_alias=models.DeleteAlias(alias_name=alias.alias_name)
                    )
                ]
            )
    for collection in client.get_collections().collections:
        if _TEST_NAME.fullmatch(collection.name):
            refuse_unless_test_name(collection.name)
            client.delete_collection(collection.name)


@pytest.fixture(scope="session")
def qdrant() -> Iterator[QdrantClient]:
    """A client for Qdrant. Skip (or fail in CI) when it is not running."""
    url = _SERVICE_VARIABLES.get("QDRANT_URL") or Settings().qdrant_url
    client = QdrantClient(url=url, timeout=10, check_compatibility=False)
    try:
        client.get_collections()
    except (ResponseHandlingException, OSError) as error:
        message = (
            f"Qdrant is not reachable at {url}. Start it with: scripts/dev_services.ps1 start "
            f"({type(error).__name__})"
        )
        client.close()
        if os.environ.get("CI") == "true":
            pytest.fail(message, pytrace=False)
        pytest.skip(message)
    delete_test_qdrant_objects(client)
    yield client
    delete_test_qdrant_objects(client)
    client.close()


@pytest.fixture(scope="session")
def embedder() -> "Embedder":
    """The embedding model, loaded once per test session."""
    from research_assistant.search.embedder import Embedder

    settings = Settings()
    return Embedder(settings.embed_model, settings.models_dir)


@pytest.fixture
def index(qdrant: QdrantClient, embedder: "Embedder") -> Iterator["ChunkIndex"]:
    """An index on empty test collections; they are deleted afterwards."""
    from research_assistant.search.index import ChunkIndex

    delete_test_qdrant_objects(qdrant)
    chunk_index = ChunkIndex(qdrant, embedder, "structural-v1")
    chunk_index.ensure()
    yield chunk_index
    delete_test_qdrant_objects(qdrant)


@pytest.fixture
def alice() -> UUID:
    return uuid4()


@pytest.fixture
def bob() -> UUID:
    return uuid4()
