"""No user can reach another user's data. The routes are found from the app itself, so a route
added later is checked without anyone remembering to add it here."""

import re
from collections.abc import Callable
from typing import Any, get_args
from uuid import UUID, uuid4

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from service_support import drain_jobs, events_of
from sqlalchemy import select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from research_assistant.api.app import create_app
from research_assistant.chunking.model import Chunk as ChunkData
from research_assistant.config import get_settings
from research_assistant.db.models import Chunk, Document, User
from research_assistant.search.index import ChunkIndex, chunk_id
from research_assistant.search.service import SearchMode, SearchService

PUBLIC = {"/auth/register", "/auth/login", "/health/live", "/health/ready"}
HEALTH = {"/health/live", "/health/ready"}
NOTE = b"The dropout rate used for training was 0.1, chosen after a short search.\n"


METHODS = {"get", "post", "put", "patch", "delete"}


def operations(app: FastAPI) -> list[tuple[str, str, dict[str, Any]]]:
    """(METHOD, path, description) of every route of the API, read from the API's own
    description of itself. That lists FastAPI's routes and not the pages that show the
    documentation. A route that is left out of that description would not be seen."""
    schema = app.openapi()
    return [
        (method.upper(), path, operation)
        for path, item in schema["paths"].items()
        for method, operation in item.items()
        if method in METHODS
    ]


def public_routes(app: FastAPI) -> set[str]:
    """Routes that do not ask for a sign-in token (the sign-in dependency declares one)."""
    return {path for _, path, operation in operations(app) if not operation.get("security")}


def all_routes_with_an_id(app: FastAPI) -> list[tuple[str, str]]:
    """(method, path) of every route that has an ID in its address."""
    return [(method, path) for method, path, _ in operations(app) if "{" in path]


def all_routes(app: FastAPI) -> list[tuple[str, str]]:
    return [(method, path) for method, path, _ in operations(app)]


ID_ROUTES = all_routes_with_an_id(create_app())
EVERY_ROUTE = all_routes(create_app())

# What a route might be sent as a body. Extra fields are ignored, so one body fits every route.
ANY_BODY = {
    "question": "What dropout rate was used?",
    "title": "Anything",
    "web_enabled": False,
    "document_ids": None,
    "email": "anyone@example.com",
    "password": "any password at all",
}


def call(
    client: TestClient, method: str, path: str, headers: dict[str, str], ids: dict[str, str]
) -> Any:
    filled = re.sub(r"\{(\w+)\}", lambda m: ids[m.group(1)], path)
    body = {} if method in {"GET", "DELETE"} else {"json": ANY_BODY}
    return client.request(method, filled, headers=headers, **body)


@pytest.fixture
def alice_headers(client: TestClient, sign_up: Callable[..., dict[str, str]]) -> dict[str, str]:
    return sign_up(client, "alice@example.com")


@pytest.fixture
def bob_headers(client: TestClient, sign_up: Callable[..., dict[str, str]]) -> dict[str, str]:
    return sign_up(client, "bob@example.com")


@pytest.fixture
def alices(client: TestClient, alice_headers: dict[str, str]) -> dict[str, str]:
    """The IDs of what Alice owns, by the name of the ID in a route's address."""
    document = client.post(
        "/documents", files={"file": ("notes.txt", NOTE)}, headers=alice_headers
    ).json()
    chat = client.post("/chats", headers=alice_headers).json()
    drain_jobs(client.app)  # type: ignore[arg-type]  # the worker, inside the test: now it is ready
    return {"document_id": document["id"], "chat_id": chat["id"]}


def nobodys(path: str) -> dict[str, str]:
    return {name: str(uuid4()) for name in re.findall(r"\{(\w+)\}", path)}


# ---- every route -----------------------------------------------------------------------------


def walked_routes(routes: Any) -> list[Any]:
    """Every API route, found by going through the routers themselves (FastAPI keeps an
    included router in ``original_router``), whether or not it is shown in the documentation."""
    found: list[Any] = []
    for route in routes:
        inner = getattr(route, "original_router", None)
        if inner is not None:
            found += walked_routes(inner.routes)
        elif isinstance(route, APIRoute):
            found.append(route)
    return found


def hidden_routes(app: FastAPI) -> list[str]:
    """Routes that the description of the API (which the other tests read) does not show."""
    described = {(m, p) for m, p in all_routes(app)}
    return sorted(
        f"{method} {route.path}"
        for route in walked_routes(app.router.routes)
        for method in route.methods
        if method not in {"HEAD", "OPTIONS"} and (method, route.path) not in described
    )


def test_no_route_is_hidden_from_the_description_the_tests_read():
    app = create_app()
    assert len(walked_routes(app.router.routes)) >= len(ID_ROUTES) > 0
    assert hidden_routes(app) == []


def test_a_hidden_route_is_caught():
    app = create_app()

    @app.get("/secret/{thing_id}", include_in_schema=False)
    def secret(thing_id: str) -> str:
        return thing_id

    router_route = APIRouter()

    @router_route.delete("/hidden/{thing_id}", include_in_schema=False)
    def hidden(thing_id: str) -> str:
        return thing_id

    app.include_router(router_route)
    assert hidden_routes(app) == ["DELETE /hidden/{thing_id}", "GET /secret/{thing_id}"]


def test_the_route_finder_finds_the_routes():
    assert len(ID_ROUTES) >= 3 and ("GET", "/documents/{document_id}") in ID_ROUTES
    assert ("POST", "/chats/{chat_id}/messages") in ID_ROUTES
    assert len(EVERY_ROUTE) > len(ID_ROUTES)


def test_every_route_needs_sign_in_except_listed():
    assert public_routes(create_app()) == PUBLIC


def test_every_route_but_the_health_routes_goes_through_database_ready(client: TestClient):
    """With the database down, each of them says so (503) before it looks at anything else."""

    class Down:
        ready = False

        def ensure(self) -> None:
            raise OperationalError("connect", {}, Exception("connection refused"))

    app: FastAPI = client.app  # type: ignore[assignment]
    app.state.database = Down()
    seen = set()
    for method, path in EVERY_ROUTE:
        response = call(client, method, path, {"Authorization": ""}, nobodys(path))
        if path in HEALTH:
            assert response.status_code != 503 or path == "/health/ready", (method, path)
        else:
            assert response.status_code == 503, (method, path, response.text)
            seen.add(path)
    assert seen == {path for _, path in EVERY_ROUTE} - HEALTH


@pytest.mark.parametrize(("method", "path"), [r for r in EVERY_ROUTE if r[1] not in PUBLIC])
def test_no_route_answers_without_sign_in(
    client: TestClient, alices: dict[str, str], method: str, path: str
):
    response = call(client, method, path, {"Authorization": ""}, {**nobodys(path), **alices})
    assert response.status_code == 401, (method, path, response.text)
    assert response.headers["WWW-Authenticate"] == "Bearer"


@pytest.mark.parametrize(("method", "path"), ID_ROUTES)
def test_other_users_ids_return_404(
    client: TestClient,
    alices: dict[str, str],
    bob_headers: dict[str, str],
    alice_headers: dict[str, str],
    method: str,
    path: str,
):
    names = set(re.findall(r"\{(\w+)\}", path))
    unknown = names - set(alices)
    assert not unknown, (
        f"{path} has an ID this test cannot make yet ({sorted(unknown)}): "
        "add it to the `alices` fixture, with something Alice owns"
    )

    stranger = call(client, method, path, bob_headers, alices)
    nothing = call(client, method, path, bob_headers, nobodys(path))
    assert stranger.status_code == nothing.status_code == 404, (method, path, stranger.text)
    assert stranger.json() == nothing.json()  # the same words: nothing shows that it exists

    # Alice's things are still there, and still hers.
    assert (
        client.get(f"/documents/{alices['document_id']}", headers=alice_headers).status_code == 200
    )
    assert client.get(f"/chats/{alices['chat_id']}", headers=alice_headers).status_code == 200


def test_lists_show_only_the_signed_in_users_things(
    client: TestClient,
    alices: dict[str, str],
    alice_headers: dict[str, str],
    bob_headers: dict[str, str],
):
    assert [d["id"] for d in client.get("/documents", headers=alice_headers).json()] == [
        alices["document_id"]
    ]
    assert client.get("/documents", headers=bob_headers).json() == []


def test_an_identical_file_is_a_separate_document_for_each_user(
    client: TestClient, alices: dict[str, str], bob_headers: dict[str, str]
):
    bobs = client.post("/documents", files={"file": ("notes.txt", NOTE)}, headers=bob_headers)
    assert bobs.status_code == 202 and bobs.json()["id"] != alices["document_id"]


# ---- what a question may name ----------------------------------------------------------------


def test_a_question_that_names_another_users_documents_never_searches_them(
    client: TestClient,
    alices: dict[str, str],
    alice_headers: dict[str, str],
    bob_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    db: Session,
):
    bob = db.scalars(select(User).where(User.email == "bob@example.com")).one()
    own = client.post(
        "/documents", files={"file": ("mine.txt", b"Bob keeps cats.\n")}, headers=bob_headers
    )
    drain_jobs(client.app)  # type: ignore[arg-type]
    asked_for: list[Any] = []
    real = ChunkIndex.search

    def spy(self: ChunkIndex, user_id: UUID, **asked: Any) -> tuple[list[UUID], list[UUID]]:
        meant, worded = real(self, user_id, **asked)
        asked_for.append((user_id, [*meant, *worded]))
        return meant, worded

    monkeypatch.setattr(ChunkIndex, "search", spy)
    chat = client.post("/chats", headers=bob_headers).json()["id"]

    def ask(document_ids: list[str] | None) -> Any:
        body = {"question": "What dropout rate was used?", "document_ids": document_ids}
        return client.post(f"/chats/{chat}/messages", json=body, headers=bob_headers)

    refused = ask([alices["document_id"], own.json()["id"]])
    assert refused.status_code == 404 and not asked_for  # refused before anything is searched
    assert alices["document_id"] not in refused.text
    for answer in (ask(None), ask([own.json()["id"]])):
        assert answer.status_code == 200 and "event: result" in answer.text
        assert alices["document_id"] not in answer.text  # no citation, no mention
        assert "dropout rate used for training" not in answer.text  # the words of Alice's file
    assert len(asked_for) == 2
    bobs_chunks = {c.id for c in db.scalars(select(Chunk).where(Chunk.user_id == bob.id))}
    for user_id, found in asked_for:
        assert user_id == bob.id and set(found) <= bobs_chunks  # never a chunk of Alice's
    # Alice's own question about her document still works.
    chat = client.post("/chats", headers=alice_headers).json()["id"]
    hers = client.post(
        f"/chats/{chat}/messages",
        json={"question": "What dropout rate was used?", "document_ids": [alices["document_id"]]},
        headers=alice_headers,
    )
    name, result = events_of(hers.text)[-1]
    assert name == "result" and result["sources"]


# ---- the index may be wrong; Postgres decides ------------------------------------------------


class RecordingReranker:
    def __init__(self) -> None:
        self.read: list[str] = []

    def score(self, query: str, texts: list[str]) -> list[float]:
        self.read += texts
        return [0.0 for _ in texts]


@pytest.mark.parametrize("mode", get_args(SearchMode))
def test_search_hit_for_wrong_user_is_dropped(
    db: Session, index: ChunkIndex, make_user: Callable[..., User], mode: SearchMode
):
    """The vector of one user's chunk is made to look like another user's, on purpose."""
    owner, other = make_user("owner@example.com"), make_user("other@example.com")
    chunker = get_settings().chunker
    document = Document(
        user_id=owner.id, filename="a.txt", content_hash="h", media_type="text/plain",
        size_bytes=1, status="ready",
    )  # fmt: skip
    db.add(document)
    db.flush()
    point = chunk_id(document.id, "structural-v1", 0)
    db.add(
        Chunk(
            id=point, document_id=document.id, user_id=owner.id, chunker=chunker, ordinal=0,
            kind="text", display_text="Dropout was 0.1.", search_text="Dropout was 0.1.",
            page_start=1, page_end=1, token_count=5,
        )
    )  # fmt: skip
    db.commit()
    data = ChunkData(
        0, "text", "Dropout was 0.1.", "Dropout was 0.1.", 1, 1, None, None, None, None, 5
    )
    index.add(user_id=owner.id, document_id=document.id, title="a.txt", chunks=[data])
    reranker = RecordingReranker()
    search = SearchService(index, reranker)  # type: ignore[arg-type]
    assert [h.text for h in search.search(owner.id, "dropout", mode=mode).hits] == [
        "Dropout was 0.1."
    ]
    reranker.read.clear()

    index._client.set_payload(  # type: ignore[attr-defined]
        index.collection, payload={"user_id": str(other.id)}, points=[str(point)]
    )
    for listed in (index.meaning, index.keyword):  # Qdrant now believes it
        assert listed(other.id, "dropout", 5, None) == [point]
        assert listed(owner.id, "dropout", 5, None) == []
    assert search.search(other.id, "dropout", mode=mode).hits == []  # Postgres does not
    assert reranker.read == []  # and the model never gets to read the text
