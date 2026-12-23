"""Shared fixtures.

Every test starts with a known environment. Integration tests that use Postgres run
against a separate database (the configured name plus ``_test``), never the real one.
"""

import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

import pytest
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException
from service_support import (
    TEST_QDRANT_PREFIX,
    FrozenTime,
    delete_test_qdrant_objects,
    empty_all_tables,
    failure_annotation,
)
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from research_assistant.config import Settings, get_settings

if TYPE_CHECKING:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from langchain_core.language_models import BaseChatModel

    from research_assistant.agent.llm import ScriptedLLM
    from research_assistant.db.models import User
    from research_assistant.jobs.handlers import Services
    from research_assistant.search.embedder import Embedder
    from research_assistant.search.index import ChunkIndex
    from research_assistant.search.reranker import Reranker


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--compose",
        action="store_true",
        default=False,
        help="run the smoke tests (tests/smoke), which start the whole app with Docker Compose",
    )


_NAMED: set[str] = set()  # node ids that already have an annotation


def _annotate(report: pytest.TestReport | pytest.CollectReport, title: str) -> None:
    line = failure_annotation(report, os.environ, _NAMED, title)
    if line:
        # GitHub reads a command only at the start of a line; pytest's progress dots have none.
        print("\n" + line, flush=True)


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """On GitHub, name every failed test (also one that failed in setup or teardown) once in an
    annotation, which everyone can read; the log itself needs a sign-in."""
    _annotate(report, "Test failed")


def pytest_collectreport(report: pytest.CollectReport) -> None:
    """The same for a test file that cannot be imported, which no test report would name."""
    _annotate(report, "Test file could not be loaded")


# Read before any fixture clears the environment: CI sets these for integration tests.
_SERVICE_VARIABLES = {
    name: os.environ[name] for name in ("DATABASE_URL", "QDRANT_URL") if name in os.environ
}
# These folders need Postgres and Qdrant, so a configured QDRANT_URL counts in them.
_INTEGRATION_DIRS = (Path(__file__).parent / "integration", Path(__file__).parent / "security")


def derive_test_url(configured_url: str) -> URL:
    """The configured URL with ``_test`` added to the database name."""
    url = make_url(configured_url)
    if url.database is None:
        raise ValueError("DATABASE_URL has no database name")
    return url.set(database=f"{url.database}_test")


def _configured_test_url() -> URL:
    """The test database for the DATABASE_URL given by CI or the default; no connection."""
    return derive_test_url(_SERVICE_VARIABLES.get("DATABASE_URL") or Settings().database_url)


def _is_integration(request: pytest.FixtureRequest) -> bool:
    return any(folder in request.path.parents for folder in _INTEGRATION_DIRS)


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


@pytest.fixture(autouse=True)
def _no_docling_unless_asked_for(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reading a PDF with Docling takes half a minute, and most tests are about something else (a
    job, a deletion, a search). So in a test without the mark ``real_reading`` the Docling step
    fails at once and the plain reader takes over. Everything else of the reader is real: the
    checks of the PDF and the reading itself still run in child processes."""
    if request.node.get_closest_marker("real_reading") is not None:
        return
    from research_assistant.parsing import reader

    def docling_is_not_used(*args: object, **kwargs: object) -> object:
        raise reader.ChildFailed("failed")

    monkeypatch.setattr(reader, "_docling", docling_is_not_used)


@pytest.fixture(autouse=True)
def _cheap_password_hashing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hash passwords with the cheapest Argon2 settings, in every test.

    The real settings are slow on purpose (tests/unit/test_auth.py checks them), and a test that
    signs up would otherwise wait a fraction of a second for each password.
    """
    try:
        from argon2 import PasswordHasher

        from research_assistant.auth import passwords
    except ModuleNotFoundError as error:
        if error.name != "argon2":
            raise
        return  # the smoke job installs only the ``ui`` extra; no test there hashes a password

    cheap = PasswordHasher(time_cost=1, memory_cost=8, parallelism=1)
    monkeypatch.setattr(passwords, "HASHER", cheap)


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


@pytest.fixture(scope="session")
def qdrant() -> Iterator[QdrantClient]:
    """A client for Qdrant. Skip (or fail in CI) when it is not running."""
    url = _SERVICE_VARIABLES.get("QDRANT_URL") or Settings().qdrant_url
    from research_assistant.search.qdrant import make_qdrant_client

    client = make_qdrant_client(url)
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


@pytest.fixture(scope="session")
def reranker() -> "Reranker":
    """The reranking model, loaded once per test session."""
    from research_assistant.search.reranker import Reranker

    settings = Settings()
    return Reranker(settings.rerank_model, settings.models_dir)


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
def frozen_time(monkeypatch: pytest.MonkeyPatch) -> FrozenTime:
    """The clock of the job queue, stopped. ``frozen_time.advance(30)`` moves it."""
    from research_assistant.jobs import queue

    clock = FrozenTime()
    monkeypatch.setattr(queue, "now", clock)
    return clock


@pytest.fixture
def services(index: "ChunkIndex", embedder: "Embedder", files_dir: Path) -> "Services":
    """What the worker's handlers need, on the test index and the test files folder."""
    from service_support import services_for

    return services_for(index, embedder)


@pytest.fixture
def alice() -> UUID:
    return uuid4()


@pytest.fixture
def bob() -> UUID:
    return uuid4()


# ---- the web API --------------------------------------------------------------------------

# Page 1 is short; page 2 is longer, with the dropout sentence about 130 tokens in. With the
# fixed chunker that makes the second chunk start on page 2, and it holds the sentence.
_PAGE_ONE = [
    "Notes on training a small image classifier",
    "This report describes how a small classifier for photographs of garden birds was trained.",
    "The photographs were collected by volunteers over three summers in several parks.",
    "Each photograph was labelled by two people, and disagreements were settled by a third.",
    "The classifier has four convolutional layers followed by two dense layers.",
    "Training used a single consumer graphics card and finished in under two hours.",
    "The sections below list the settings that were used and the results that were measured.",
    "Readers who only want the numbers can skip to the last table of the report.",
    "The volunteers also recorded the weather, which is not used by the classifier.",
    "Most photographs show a bird in the open, but some show a bird half hidden in leaves.",
    "Photographs that no two people could label with confidence were left out of the set.",
    "In the end the set held a little over eleven thousand photographs of forty species.",
    "The set was split into training, validation and test parts, by park and not by photograph.",
    "Splitting by park keeps nearly identical photographs of one bird out of different parts.",
    "The test part was kept sealed until the very last step of the work described here.",
    "All numbers in this report come from that single use of the test part.",
]
_PAGE_TWO = [
    "Training settings and results",
    "The images were resized to one hundred and twenty eight pixels on the shorter side.",
    "The batch size was thirty two, and the learning rate started at one thousandth.",
    "The learning rate was halved whenever the validation loss did not improve for two epochs.",
    "The photographs were flipped left to right at random, and their brightness varied a little.",
    "No other changes were made to the photographs, because bird poses are already varied.",
    "The weights of every layer started from small random values drawn from a normal distribution.",
    "The optimiser kept a running average of the gradients, with the usual decay of nine tenths.",
    "Each epoch took about two minutes, and the whole run took fifty epochs at most.",
    "We used a dropout rate of 0.1 during training to reduce overfitting in the dense layers.",
    "Early stopping ended the run after the validation loss stayed flat for six epochs.",
    "The final model reached an accuracy of ninety one percent on the held out photographs.",
    "Most mistakes were between two kinds of sparrow that look alike from a distance.",
    "Blurred photographs and photographs taken at dusk were also misjudged more often.",
    "A second run with a different random seed gave an accuracy within one percent of the first.",
    "The model file is small enough to run on a laptop without a graphics card.",
    "Averaging the predictions of three runs raised the accuracy by about one percentage point.",
    "The volunteers suggested adding photographs of young birds, which look different.",
    "Future work includes collecting more photographs from the winter months.",
    "The code and the labels are kept in the same archive as this report.",
    "The authors thank the volunteers who walked the parks and took the photographs.",
    "Several volunteers asked whether the model could name a bird from its song instead.",
    "That is a different problem, and it would need recordings rather than photographs.",
    "A small number of recordings exist, but they were not part of the work reported here.",
]


@pytest.fixture
def two_page_pdf_bytes() -> bytes:
    from pdf_builder import build_pdf

    return build_pdf([_PAGE_ONE, _PAGE_TWO], font_size=10)


@pytest.fixture
def files_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Where the API keeps uploaded files in a test."""
    folder = tmp_path / "files"
    monkeypatch.setenv("FILES_DIR", str(folder))
    get_settings.cache_clear()
    return folder


@pytest.fixture
def scripted_llm() -> "ScriptedLLM":
    """A model that searches with the question first, and then gives its answers in order."""
    from research_assistant.agent.llm import ScriptedLLM

    return ScriptedLLM(["The dropout rate was 0.1 [1]."], search_first=True)


@pytest.fixture
def make_app(
    db: Session,
    files_dir: Path,
    qdrant: QdrantClient,
    embedder: "Embedder",
    reranker: "Reranker",
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator["Callable[[BaseChatModel | None], FastAPI]"]:
    """Build the API on the test database and test Qdrant collections, with the given model."""
    from research_assistant.api.app import create_app
    from research_assistant.api.deps import (
        get_embedder,
        get_index,
        get_llm,
        get_qdrant,
        get_reranker,
    )
    from research_assistant.search.index import ChunkIndex

    monkeypatch.setenv("LLM_PROVIDER", "scripted")  # no warm-up call, no look at Ollama
    get_settings.cache_clear()
    delete_test_qdrant_objects(qdrant)
    index = ChunkIndex(qdrant, embedder, get_settings().chunker)
    index.ensure()

    def make(llm: "BaseChatModel | None") -> "FastAPI":
        app = create_app()
        app.dependency_overrides.update(
            {
                get_qdrant: lambda: qdrant,
                get_embedder: lambda: embedder,
                get_index: lambda: index,
                get_reranker: lambda: reranker,
                get_llm: lambda: llm,
            }
        )
        return app

    yield make
    delete_test_qdrant_objects(qdrant)


TEST_PASSWORD = "correct horse battery"  # 10 characters or more, as the API wants


def sign_up_headers(
    client: "TestClient", email: str = "reader@example.com", password: str = TEST_PASSWORD
) -> dict[str, str]:
    """Register (or, when the account exists, sign in) and return the header that proves it."""
    body = {"email": email, "password": password}
    response = client.post("/auth/register", json=body)
    if response.status_code == 409:
        response = client.post("/auth/login", json=body)
    assert response.status_code in (200, 201), response.text
    return {"Authorization": f"Bearer {response.json()['token']}"}


@pytest.fixture
def sign_up() -> "Callable[..., dict[str, str]]":
    """``sign_up(client, email)`` makes the account if needed and returns its sign-in header."""
    return sign_up_headers


@pytest.fixture
def client(
    make_app: "Callable[[BaseChatModel | None], FastAPI]", scripted_llm: "ScriptedLLM"
) -> Iterator["TestClient"]:
    """A client of the API, signed in as ``reader@example.com`` (override per request)."""
    from fastapi.testclient import TestClient

    with TestClient(make_app(scripted_llm), raise_server_exceptions=False) as test_client:
        test_client.headers.update(sign_up_headers(test_client))
        yield test_client


@pytest.fixture
def client_without_llm(
    make_app: "Callable[[BaseChatModel | None], FastAPI]",
) -> Iterator["TestClient"]:
    from fastapi.testclient import TestClient

    with TestClient(make_app(None), raise_server_exceptions=False) as test_client:
        test_client.headers.update(sign_up_headers(test_client))
        yield test_client
