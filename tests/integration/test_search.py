"""Hybrid search with reranking: the real models and a running Qdrant wherever the ranking is the
point, small stand-ins where the bookkeeping is."""

import socket
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import loguru
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fastembed.common.model_management import ModelManagement
from qdrant_client.http.exceptions import ResponseHandlingException
from service_support import drain_jobs
from sqlalchemy import select
from sqlalchemy.orm import Session
from test_api_edges import CountingEvent

from research_assistant.agent.llm import ScriptedLLM
from research_assistant.api import deps
from research_assistant.api.app import create_app
from research_assistant.chunking.model import Chunk as ChunkData
from research_assistant.config import Settings
from research_assistant.db.models import Chunk, Document, Message, User
from research_assistant.errors import ModelUnavailable
from research_assistant.search import embedder as embedder_module
from research_assistant.search import reranker as reranker_module
from research_assistant.search.embedder import Embedder
from research_assistant.search.fusion import fuse, vote
from research_assistant.search.index import ChunkIndex, chunk_id
from research_assistant.search.reranker import Reranker
from research_assistant.search.service import SearchHit, SearchMode, SearchService

MODES: tuple[SearchMode, ...] = ("keyword", "meaning", "hybrid", "hybrid_rerank")

# Of the five codes asked for in the heading test, how many come first with the real models.
CODES_PUT_FIRST = 5

# Says the same as PARAPHRASE and shares no word with it.
DOGS = "Dogs often howl for hours if they are left alone at home, which upsets the neighbours."
PARAPHRASE = "A canine that will not stop barking when its owner leaves"
# One long sentence with the code in it, among short entries with codes that look like it.
CODE = "XK-4417-B"
BOILER = (
    f"After the autumn audit the committee agreed that the seal on the old boiler, catalogue entry "
    f"{CODE}, has to be replaced before winter, and asked the caretaker to arrange it with the "
    "usual contractor."
)
OTHER_CODES = (
    "XK-4417-A", "XK-4417-C", "XK-4417-D", "XK-4471-D", "XK-4147-C",
    "XK-7441-A", "XK-4411-D", "XK-4477-A", "XK-4414-C", "XK-1447-A",
)  # fmt: skip
NOTES = (
    DOGS,
    BOILER,
    *(f"Part {code}." for code in OTHER_CODES),
    "Photosynthesis turns sunlight into sugar inside the leaves of a plant.",
    "The quarterly revenue grew by four percent, driven by the new subscription plan.",
    "Sourdough bread needs a long rise at a cool temperature to develop its flavour.",
    "The bridge was closed for a week while engineers inspected the steel cables.",
)


class FakeReranker:
    """Records what it was asked and scores by ``score_of`` (every text the same by default)."""

    def __init__(self, score_of: Callable[[str], float] = lambda text: 0.0) -> None:
        self.asked: list[list[str]] = []
        self._score_of = score_of

    def score(self, query: str, texts: list[str]) -> list[float]:
        self.asked.append(list(texts))
        return [self._score_of(text) for text in texts]


@pytest.fixture
def search(index: ChunkIndex, reranker: Reranker) -> SearchService:
    return SearchService(index, reranker)


@pytest.fixture
def alice(make_user: Callable[..., User]) -> UUID:
    return make_user("alice@example.com").id


@pytest.fixture
def add(db: Session, index: ChunkIndex) -> Callable[..., UUID]:
    """``add(user_id, *texts)`` stores one ready document, in Postgres and in the index.
    ``searched`` gives a chunk a search text that differs from the text that is shown, and
    ``sections`` gives the chunks their headings. The file name is the title, as in the jobs."""

    def add_document(
        user_id: UUID,
        *texts: str,
        status: str = "ready",
        searched: dict[int, str] | None = None,
        sections: list[str] | None = None,
        filename: str = "notes.txt",
    ) -> UUID:
        document = Document(
            user_id=user_id, filename=filename, content_hash=uuid4().hex,
            media_type="text/plain", size_bytes=1, status=status,
        )  # fmt: skip
        db.add(document)
        db.flush()
        chunks = []
        for ordinal, text in enumerate(texts):
            search_text = (searched or {}).get(ordinal, text)
            section = sections[ordinal] if sections else None
            db.add(
                Chunk(
                    id=chunk_id(document.id, index.chunker, ordinal), document_id=document.id,
                    user_id=user_id, chunker=index.chunker, ordinal=ordinal, kind="text",
                    display_text=text, search_text=search_text, page_start=1, page_end=1,
                    section=section, token_count=5,
                )
            )  # fmt: skip
            chunks.append(
                ChunkData(ordinal, "text", text, search_text, 1, 1, section, None, None, None, 5)
            )
        db.commit()
        index.add(user_id=user_id, document_id=document.id, title=filename, chunks=chunks)
        return document.id

    return add_document


def texts(hits: list[SearchHit]) -> list[str]:
    return [hit.text for hit in hits]


def test_hybrid_finds_what_each_search_alone_misses(
    search: SearchService, add: Callable[..., UUID], alice: UUID
):
    add(alice, *NOTES)

    def found(query: str, mode: SearchMode) -> list[str]:
        return texts(search.search(alice, query, mode=mode).hits)

    assert DOGS not in found(PARAPHRASE, "keyword")  # no word in common
    assert BOILER not in found(CODE, "meaning")  # ranked below the short look-alikes
    for mode in ("hybrid", "hybrid_rerank"):
        assert DOGS in found(PARAPHRASE, mode)
        assert BOILER in found(CODE, mode)
    # Not always first: a look-alike code that both searches rank high can come before it.
    assert BOILER in found(CODE, "hybrid_rerank")[:3]


def test_ranks_are_reported_for_each_stage(
    search: SearchService,
    add: Callable[..., UUID],
    alice: UUID,
    index: ChunkIndex,
    reranker: Reranker,
):
    add(alice, *NOTES)
    query = "Which part is the boiler seal?"
    meant = index.meaning(alice, query, 50, None)
    worded = index.keyword(alice, query, 50, None)
    fused = fuse([meant, worded])
    fused_places = {chunk: place for place, (chunk, _) in enumerate(fused, start=1)}

    def place(ranking: list[UUID], chunk: UUID) -> int | None:
        return ranking.index(chunk) + 1 if chunk in ranking else None

    everything = len(NOTES)
    results = {
        mode: search.search(alice, query, mode=mode, limit=everything).hits for mode in MODES
    }
    for hits in results.values():
        assert hits
        assert [hit.ranks.final for hit in hits] == list(range(1, len(hits) + 1))
    for hit in results["keyword"]:
        assert hit.ranks.keyword == place(worded, hit.chunk_id)
        assert (hit.ranks.meaning, hit.ranks.fused, hit.score) == (None, None, None)
    for hit in results["meaning"]:
        assert hit.ranks.meaning == place(meant, hit.chunk_id)
        assert (hit.ranks.keyword, hit.ranks.fused, hit.score) == (None, None, None)
    for mode in ("hybrid", "hybrid_rerank"):
        for hit in results[mode]:
            assert hit.ranks.meaning == place(meant, hit.chunk_id)
            assert hit.ranks.keyword == place(worded, hit.chunk_id)
            assert hit.ranks.fused == fused_places[hit.chunk_id]
    assert any(hit.ranks.keyword is None for hit in results["hybrid"])  # not in that list
    assert [hit.score for hit in results["hybrid"]] == [score for _, score in fused]
    assert [hit.ranks.fused for hit in results["hybrid"]] == list(range(1, len(fused) + 1))

    voted = results["hybrid_rerank"]
    scores = [hit.score for hit in voted]
    # The model's own numbers, neither squashed nor rounded.
    read = [f"notes.txt\n{text}" for text in texts(voted)]  # no section here
    assert scores == pytest.approx(reranker.score(query, read), abs=1e-4)
    # "reranked" is the place by those numbers; the answer is ordered by the three places together.
    by_score = sorted(voted, key=lambda hit: -hit.score)
    assert [hit.ranks.reranked for hit in by_score] == list(range(1, len(voted) + 1))
    sums = [vote(h.ranks.meaning, h.ranks.keyword, h.ranks.reranked) for h in voted]
    assert sums == sorted(sums, reverse=True)
    for mode in ("keyword", "meaning", "hybrid"):
        assert {hit.ranks.reranked for hit in results[mode]} == {None}


def test_the_reranker_reads_what_the_searches_read(
    index: ChunkIndex, add: Callable[..., UUID], alice: UUID
):
    """Title, section and search text, each on its own line; a missing section adds no line."""
    add(
        alice,
        "shown to the person",
        searched={0: "what is searched"},
        sections=["Methods > Setup"],
        filename="paper.pdf",
    )
    add(alice, "searched without a heading", filename="memo.txt")
    fake = FakeReranker()
    hits = SearchService(index, fake).search(alice, "searched").hits  # type: ignore[arg-type]
    assert sorted(fake.asked[0]) == [
        "memo.txt\nsearched without a heading",
        "paper.pdf\nMethods > Setup\nwhat is searched",
    ]
    assert sorted(texts(hits)) == ["searched without a heading", "shown to the person"]


def test_a_code_that_stands_only_in_the_heading_is_found(
    search: SearchService, add: Callable[..., UUID], alice: UUID
):
    codes = [f"XK-{4500 + 7 * n}-{'ABCDEFGH'[n % 8]}" for n in range(40)]
    weeks = ("one", "two", "three", "four", "five")
    bodies = [
        f"This spare part is kept in the main warehouse and ships within {weeks[n % 5]} weeks. "
        "Fit it with the standard tools and check the seal afterwards."
        for n in range(len(codes))
    ]
    add(alice, *bodies, sections=[f"Part {code}" for code in codes], filename="catalogue.pdf")
    wanted = [codes[n] for n in (3, 11, 18, 26, 37)]
    places = {}
    for code in wanted:
        hits = search.search(alice, f"When does part {code} ship?").hits  # the app's 6
        sections_found = [hit.section for hit in hits]
        assert f"Part {code}" in sections_found, code
        places[code] = sections_found.index(f"Part {code}") + 1
    # Found is what matters; that all of them also come first is measured here, not promised.
    assert list(places.values()).count(1) == CODES_PUT_FIRST, places


def test_the_vote_orders_differently_from_the_reranker_alone_and_from_hybrid(
    index: ChunkIndex,
    add: Callable[..., UUID],
    alice: UUID,
    monkeypatch: pytest.MonkeyPatch,
):
    """Meaning lists A, B, C and keyword C, A, B; the reranking model says B, A, C. With k = 10
    and one vote each: A = 1/11 + 1/12 + 1/12 = 0.258, B = 1/12 + 1/13 + 1/11 = 0.251,
    C = 1/13 + 1/11 + 1/13 = 0.245."""
    document = add(alice, "A", "B", "C")
    a, b, c = (chunk_id(document, index.chunker, ordinal) for ordinal in range(3))
    monkeypatch.setattr(index, "search", lambda *args, **kwargs: ([a, b, c], [c, a, b]))
    liked = {"A": 2.0, "B": 3.0, "C": 1.0}
    service = SearchService(index, FakeReranker(lambda text: liked[text[-1]]))  # type: ignore[arg-type]

    hits = service.search(alice, "q").hits

    assert texts(service.search(alice, "q", mode="hybrid").hits) == ["A", "C", "B"]
    assert [hit.text for hit in sorted(hits, key=lambda hit: -hit.score)] == ["B", "A", "C"]
    assert texts(hits) == ["A", "B", "C"]
    assert [(hit.ranks.reranked, hit.ranks.final) for hit in hits] == [(2, 1), (1, 2), (3, 3)]


def test_equal_votes_keep_the_merged_order(
    index: ChunkIndex,
    add: Callable[..., UUID],
    alice: UUID,
    monkeypatch: pytest.MonkeyPatch,
):
    """Each of A, B, C is first, second and third once: 1/11 + 1/12 + 1/13 for all of them.
    Merged, the two searches say B, A, C."""
    document = add(alice, "A", "B", "C")
    a, b, c = (chunk_id(document, index.chunker, ordinal) for ordinal in range(3))
    monkeypatch.setattr(index, "search", lambda *args, **kwargs: ([a, b, c], [b, c, a]))
    liked = {"A": 2.0, "B": 1.0, "C": 3.0}
    fake = FakeReranker(lambda text: liked[text[-1]])

    hits = SearchService(index, fake).search(alice, "q").hits  # type: ignore[arg-type]

    assert texts(hits) == ["B", "A", "C"]
    assert [hit.score for hit in hits] == [1.0, 2.0, 3.0]  # not in the order of score


def test_equal_scores_of_the_reranker_leave_it_the_merged_order(
    index: ChunkIndex, add: Callable[..., UUID], alice: UUID
):
    add(alice, *NOTES)
    hits = SearchService(index, FakeReranker()).search(alice, CODE).hits  # type: ignore[arg-type]
    assert [hit.ranks.reranked for hit in hits] == [hit.ranks.fused for hit in hits]


@pytest.mark.parametrize(("limit", "reranked"), [(6, 20), (20, 20), (23, 23)])
def test_the_top_twenty_or_as_many_as_asked_for_are_reranked(
    index: ChunkIndex, add: Callable[..., UUID], alice: UUID, limit: int, reranked: int
):
    add(alice, *(f"Entry number {n} of the list." for n in range(25)))
    fake = FakeReranker()
    hits = SearchService(index, fake).search(alice, "entry of the list", limit=limit).hits  # type: ignore[arg-type]
    assert [len(asked) for asked in fake.asked] == [reranked]
    assert len(hits) == limit


def test_chunks_postgres_does_not_confirm_take_no_place_in_the_reranking(
    index: ChunkIndex, add: Callable[..., UUID], alice: UUID
):
    add(alice, *(f"Entry number {n} of the list." for n in range(22)))
    # Ten chunks the index knows and Postgres does not, which match the question better.
    leftovers = [
        ChunkData(n, "text", "x", f"entry of the list {n}", 1, 1, None, None, None, None, 5)
        for n in range(10)
    ]
    index.add(user_id=alice, document_id=uuid4(), title="t", chunks=leftovers)
    fake = FakeReranker()
    result = SearchService(index, fake).search(alice, "entry of the list", limit=20)  # type: ignore[arg-type]
    assert [len(asked) for asked in fake.asked] == [20]
    assert all(text.startswith("notes.txt\nEntry number") for text in fake.asked[0])
    assert [hit.ranks.final for hit in result.hits] == list(range(1, 21))


@pytest.mark.parametrize("mode", MODES)
def test_the_index_is_asked_once_more_when_rows_are_missing(
    index: ChunkIndex,
    add: Callable[..., UUID],
    alice: UUID,
    mode: SearchMode,
    monkeypatch: pytest.MonkeyPatch,
):
    """As at the end of ``reindex``: the first answer of the index names a row that is gone."""
    add(alice, "Entry of the list.")
    real, calls = index.search, []

    def outdated_first(*args: Any, **kwargs: Any) -> tuple[list[UUID], list[UUID]]:
        calls.append(1)
        meant, worded = real(*args, **kwargs)
        if len(calls) == 1:
            gone = uuid4()
            return [gone] if kwargs["vector"] else [], [gone] if kwargs["words"] else []
        return meant, worded

    monkeypatch.setattr(index, "search", outdated_first)
    hits = SearchService(index, FakeReranker()).search(alice, "entry", mode=mode).hits  # type: ignore[arg-type]
    assert texts(hits) == ["Entry of the list."] and len(calls) == 2


@pytest.mark.parametrize("mode", MODES)
def test_selected_documents_limit_results(
    search: SearchService, add: Callable[..., UUID], alice: UUID, mode: SearchMode
):
    add(alice, "The dropout rate was 0.1.")
    chosen = add(alice, "A dropout rate of 0.3 worked less well.")
    hits = search.search(alice, "dropout rate", mode=mode, document_ids=[chosen]).hits
    assert [hit.document_id for hit in hits] == [chosen]
    assert search.search(alice, "dropout rate", mode=mode, document_ids=[]).hits == []


@pytest.mark.parametrize("mode", MODES)
def test_empty_library_returns_no_hits(index: ChunkIndex, alice: UUID, mode: SearchMode):
    fake = FakeReranker()
    result = SearchService(index, fake).search(alice, "dropout", mode=mode)  # type: ignore[arg-type]
    assert result.hits == []
    assert fake.asked == [] and "rerank" not in result.timings_ms  # nothing to rerank


@pytest.mark.parametrize("query", ["the of and", "?!"])
def test_a_question_without_searchable_words_still_gets_the_meaning_results(
    search: SearchService, add: Callable[..., UUID], alice: UUID, query: str
):
    add(alice, *NOTES)
    assert search.search(alice, query, mode="keyword").hits == []
    for mode in ("hybrid", "hybrid_rerank"):
        hits = search.search(alice, query, mode=mode).hits
        assert len(hits) == 6
        assert all(hit.ranks.meaning and hit.ranks.keyword is None for hit in hits)


@pytest.mark.parametrize("mode", ["hybrid", "hybrid_rerank"])
def test_hybrid_asks_qdrant_once_for_fifty_of_each(
    search: SearchService,
    add: Callable[..., UUID],
    alice: UUID,
    index: ChunkIndex,
    monkeypatch: pytest.MonkeyPatch,
    mode: SearchMode,
):
    add(alice, "The dropout rate was 0.1.")
    client, batches = index._client, []
    real = client.query_batch_points

    def counted(collection: str, requests: list[Any]) -> Any:
        batches.append((collection, [request.limit for request in requests]))
        return real(collection, requests=requests)

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a query outside the batch")

    monkeypatch.setattr(client, "query_batch_points", counted)
    monkeypatch.setattr(client, "query_points", refuse)
    assert search.search(alice, "dropout", mode=mode).hits
    assert batches == [(index.alias, [50, 50])]


@pytest.mark.parametrize(
    ("mode", "stages"),
    [
        ("keyword", ["search", "load"]),
        ("meaning", ["embed", "search", "load"]),
        ("hybrid", ["embed", "search", "load"]),
        ("hybrid_rerank", ["embed", "search", "load", "rerank"]),
    ],
)
def test_timings_name_the_stages_that_ran(
    search: SearchService,
    add: Callable[..., UUID],
    alice: UUID,
    mode: SearchMode,
    stages: list[str],
):
    add(alice, "The dropout rate was 0.1.")
    timings = search.search(alice, "dropout", mode=mode).timings_ms
    assert list(timings) == [*stages, "total"]
    assert all(isinstance(value, int) and value >= 0 for value in timings.values())


@pytest.mark.parametrize("selected", [None, []])
def test_an_unknown_mode_is_refused_before_anything_is_asked(selected: list[UUID] | None):
    service = SearchService(None, None)  # type: ignore[arg-type]  # neither may be touched
    with pytest.raises(ValueError, match="'hybird'"):
        service.search(uuid4(), "q", mode="hybird", document_ids=selected)  # type: ignore[arg-type]


# ---- the reranking model ----------------------------------------------------------------------


def test_scores_come_back_in_the_order_of_the_texts(reranker: Reranker):
    # Very different lengths, more than one batch: the model sorts them by length inside.
    passages = [" ".join(["filler"] * (90 - 10 * n)) + " " + NOTES[n] for n in range(9)]
    together = reranker.score(PARAPHRASE, passages)
    alone = [reranker.score(PARAPHRASE, [passage])[0] for passage in passages]
    assert together == pytest.approx(alone, abs=1e-4)
    assert len({round(score, 2) for score in together}) > 3  # so a mix-up would show


def test_no_texts_are_no_call(reranker: Reranker, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(reranker, "_model", None)
    assert reranker.score("dropout", []) == []


def test_a_very_long_question_leaves_room_for_the_passage(reranker: Reranker):
    question = ("How long do dogs howl when they are left alone at home? " * 80)[:4000]
    dogs, bread = reranker.score(question, [DOGS, NOTES[-2]])
    assert dogs > bread  # alike had the passage been cut away


def test_the_reranker_loads_without_network(reranker: Reranker, monkeypatch: pytest.MonkeyPatch):
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise OSError("network blocked")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    offline = Reranker(reranker.model_name, reranker.models_dir)
    assert len(offline.score("hello", ["hello there"])) == 1


# ---- the web API ------------------------------------------------------------------------------


@pytest.fixture
def bob(client: TestClient, sign_up: Callable[..., dict[str, str]]) -> dict[str, str]:
    return sign_up(client, "bob@example.com")


def upload(client: TestClient, name: str, data: bytes, **kwargs: Any) -> str:
    response = client.post("/documents", files={"file": (name, data)}, **kwargs)
    assert response.status_code == 202, response.text
    drain_jobs(client.app)  # type: ignore[arg-type]
    return str(response.json()["id"])


def test_search_route_reports_scores_and_timings(client: TestClient, two_page_pdf_bytes: bytes):
    document = upload(client, "paper.pdf", two_page_pdf_bytes)
    response = client.post("/search", json={"query": "What dropout rate was used?"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"hits", "timings_ms"}
    assert set(body["timings_ms"]) == {"embed", "search", "load", "rerank", "total"}
    best = body["hits"][0]
    assert set(best) == {
        "chunk_id", "document_id", "filename", "text", "kind", "page_start", "page_end",
        "section", "label", "table_index", "ranks", "score",
    }  # fmt: skip
    assert best["document_id"] == document and best["filename"] == "paper.pdf"
    assert "dropout rate of 0.1" in best["text"] and best["page_start"] == 2
    assert set(best["ranks"]) == {"meaning", "keyword", "fused", "reranked", "final"}
    assert best["ranks"]["final"] == 1 and best["ranks"]["fused"] is not None
    assert best["ranks"]["reranked"] is not None
    assert isinstance(best["score"], float)

    plain = client.post("/search", json={"query": "dropout", "mode": "keyword", "limit": 1}).json()
    assert len(plain["hits"]) == 1 and plain["hits"][0]["score"] is None
    assert set(plain["timings_ms"]) == {"search", "load", "total"}


def test_an_answer_uses_hybrid_search_with_reranking(client: TestClient, two_page_pdf_bytes: bytes):
    upload(client, "paper.pdf", two_page_pdf_bytes)
    chat = client.post("/chats").json()["id"]
    answer = client.post(f"/chats/{chat}/messages", json={"question": "Dropout rate?"}).json()
    assert set(answer["timings"]) == {"embed", "search", "load", "rerank", "model", "total"}


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"query": "   "},
        {"query": "x" * 4001},
        {"query": "a\x00b"},
        {"query": "dropout", "mode": "fuzzy"},
        {"query": "dropout", "limit": 0},
        {"query": "dropout", "limit": 21},
        {"query": "dropout", "document_ids": ["paper.pdf"]},
        {"query": "dropout", "document_ids": [str(UUID(int=n)) for n in range(1001)]},
    ],
)
def test_the_search_route_refuses_what_it_cannot_do(client: TestClient, body: dict[str, Any]):
    response = client.post("/search", json=body)
    assert response.status_code == 422 and set(response.json()) == {"message"}


def test_a_selection_has_at_most_a_thousand_documents(client: TestClient):
    chat = client.post("/chats").json()["id"]
    for count, status in ((1000, 404), (1001, 422)):  # 404: they are read, and are nobody's
        selected = [str(UUID(int=n)) for n in range(count)]
        for response in (
            client.post("/search", json={"query": "dropout", "document_ids": selected}),
            client.post(
                f"/chats/{chat}/messages",
                json={"question": "dropout", "document_ids": selected},
            ),
        ):
            assert response.status_code == status, response.text[:200]


def test_searching_needs_a_sign_in(client: TestClient):
    del client.headers["Authorization"]
    assert client.post("/search", json={"query": "dropout"}).status_code == 401


def test_the_search_route_says_when_the_index_is_down(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    index: ChunkIndex = client.app.dependency_overrides[deps.get_index]()  # type: ignore[attr-defined]

    def down(*args: Any, **kwargs: Any) -> None:
        raise ResponseHandlingException(ConnectionError("refused"))

    monkeypatch.setattr(index._client, "query_batch_points", down)
    response = client.post("/search", json={"query": "dropout"})
    assert response.status_code == 503 and "Qdrant" in response.json()["message"]


def test_selecting_another_users_document_returns_404(
    client: TestClient,
    bob: dict[str, str],
    scripted_llm: ScriptedLLM,
    db: Session,
    two_page_pdf_bytes: bytes,
):
    mine = upload(client, "paper.pdf", two_page_pdf_bytes)
    theirs = upload(client, "secret.txt", b"The dropout rate was 0.7.", headers=bob)
    going = upload(client, "old.txt", b"Something old about dropout.")
    assert client.delete(f"/documents/{going}").status_code == 202
    chat = client.post("/chats").json()["id"]
    not_found = client.get(f"/documents/{theirs}").json()

    for selected in ([theirs], [mine, theirs], [str(uuid4())], [going]):
        body = {"query": "dropout", "document_ids": selected}
        asked = {"question": "dropout", "document_ids": selected}
        for response in (
            client.post("/search", json=body),
            client.post(f"/chats/{chat}/messages", json=asked),
        ):
            assert (response.status_code, response.json()) == (404, not_found)
    assert scripted_llm.calls == []
    assert db.scalars(select(Message)).all() == []


def test_a_selected_document_that_is_not_ready_finds_nothing(client: TestClient):
    response = client.post("/documents", files={"file": ("a.txt", b"Dropout was 0.1.")})
    waiting = response.json()["id"]  # no worker has run: it is queued
    found = client.post("/search", json={"query": "dropout", "document_ids": [waiting]})
    assert found.status_code == 200 and found.json()["hits"] == []


# ---- at the start of the API ------------------------------------------------------------------


def test_the_api_loads_the_reranker_at_its_start(
    make_app: Callable[..., FastAPI], reranker: Reranker
):
    app, loads = make_app(None), []

    def load() -> Reranker:
        loads.append(1)
        return reranker

    app.dependency_overrides[deps.get_reranker] = load
    with TestClient(app):
        assert loads == [1]


def test_the_api_starts_when_the_reranker_cannot_be_loaded(
    make_app: Callable[..., FastAPI], caplog: pytest.LogCaptureFixture
):
    app = make_app(None)

    def broken() -> Reranker:
        raise OSError("password=hunter2")

    app.dependency_overrides[deps.get_reranker] = broken
    with TestClient(app) as client:
        assert client.get("/health/live").status_code == 200
    assert "reranking model" in caplog.text and "hunter2" not in caplog.text


# ---- a model that is missing and cannot be downloaded ----------------------------------------


def unreachable(model_name: str, **kwargs: Any) -> None:
    """FastEmbed without the model's files and without a network, but without its retries."""
    if kwargs.get("local_files_only"):
        raise ValueError(f"Could not load model {model_name} from any source.")
    raise OSError("no route to https://hf.example/secret-path")


def assert_says_what_to_do(response: Any, model_name: str) -> None:
    assert response.status_code == 503, response.text
    message = response.json()["message"]
    assert model_name in message and "could not be downloaded" in message
    assert "internet" in message and "try again" in message
    assert "secret-path" not in message and str(Settings().models_dir.name) not in message
    assert "Traceback" not in response.text


@pytest.mark.parametrize(
    ("module", "kind", "model"),
    [
        (embedder_module, "TextEmbedding", Embedder),
        (reranker_module, "TextCrossEncoder", Reranker),
    ],
)
def test_a_model_that_cannot_be_downloaded_is_named(
    module: Any, kind: str, model: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setattr(module, kind, unreachable)
    with pytest.raises(ModelUnavailable) as raised:
        model("some/model", tmp_path)
    assert raised.value.status == 503 and "some/model" in raised.value.message
    assert str(tmp_path) not in raised.value.message
    assert isinstance(raised.value.__cause__, OSError)  # for the log


def test_fastembed_logs_what_stopped_a_download(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """It raises a ValueError that does not say, so its own log line is where a person finds the
    cause (a full disk, say)."""

    def stopped(*args: Any, **kwargs: Any) -> None:
        if kwargs.get("local_files_only"):
            raise ValueError("not there")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(ModelManagement, "download_files_from_huggingface", stopped)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)  # FastEmbed's 3 and 9 seconds
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    logged: list[str] = []
    sink = loguru.logger.add(logged.append, level="ERROR", format="{message}")
    try:
        with pytest.raises(ModelUnavailable):
            Reranker(Settings().rerank_model, tmp_path)
    finally:
        loguru.logger.remove(sink)
    named = "Could not download model from HuggingFace: [Errno 28] No space left on device"
    assert any(named in line for line in logged)


def test_without_the_reranking_model_only_what_needs_it_fails(
    make_app: Callable[..., FastAPI],
    sign_up: Callable[..., dict[str, str]],
    scripted_llm: ScriptedLLM,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    deps.reset()
    app = make_app(scripted_llm)
    del app.dependency_overrides[deps.get_reranker]  # the real loading
    name = Settings().rerank_model
    try:
        with monkeypatch.context() as patch:
            patch.setattr(reranker_module, "TextCrossEncoder", unreachable)
            with TestClient(app, raise_server_exceptions=False) as client:  # the start works
                client.headers.update(sign_up(client))
                upload(client, "a.txt", b"The dropout rate was 0.1.")
                for mode in ("keyword", "meaning", "hybrid"):
                    found = client.post("/search", json={"query": "dropout", "mode": mode})
                    assert found.status_code == 200 and found.json()["hits"], found.text
                chat = client.post("/chats").json()["id"]
                question = {"question": "Dropout rate?"}
                for _ in range(2):
                    searched = client.post("/search", json={"query": "dropout"})
                    assert_says_what_to_do(searched, name)
                    asked = client.post(f"/chats/{chat}/messages", json=question)
                    assert_says_what_to_do(asked, name)
                assert scripted_llm.calls == []
                said = "The reranking model cannot be loaded"
                assert caplog.text.count(said) == 1 and "OSError" in caplog.text

                patch.undo()  # the model can be reached again: no restart
                assert client.post("/search", json={"query": "dropout"}).status_code == 200
                assert "The reranking model is available again" in caplog.text
    finally:
        deps.reset()


def test_without_the_embedding_model_the_answer_says_so_too(
    make_app: Callable[..., FastAPI],
    sign_up: Callable[..., dict[str, str]],
    monkeypatch: pytest.MonkeyPatch,
):
    deps.reset()
    app = make_app(None)
    del app.dependency_overrides[deps.get_index]  # the real loading
    try:
        with monkeypatch.context() as patch:
            patch.setattr(embedder_module, "TextEmbedding", unreachable)
            with TestClient(app, raise_server_exceptions=False) as client:
                client.headers.update(sign_up(client))
                response = client.post("/search", json={"query": "dropout"})
                assert_says_what_to_do(response, Settings().embed_model)
                patch.undo()
                assert client.post("/search", json={"query": "dropout"}).status_code == 200
    finally:
        deps.reset()


def test_requests_share_one_attempt_to_load_the_reranking_model(monkeypatch: pytest.MonkeyPatch):
    deps.reset()
    entered, release, attempts = threading.Event(), threading.Event(), []

    def slow_failing_load(model_name: str, models_dir: Path) -> None:
        attempts.append(1)
        entered.set()
        assert release.wait(30)
        raise ModelUnavailable(model_name)

    monkeypatch.setattr(deps, "Reranker", slow_failing_load)
    CountingEvent.waiting, CountingEvent.expected = 0, 4
    CountingEvent.all_waiting.clear()
    original_init = deps._Attempt.__init__

    def init_with_counting_event(self: Any) -> None:
        original_init(self)
        self.done = CountingEvent()

    monkeypatch.setattr(deps._Attempt, "__init__", init_with_counting_event)
    errors: list[BaseException] = []

    def ask_for_the_model() -> None:
        try:
            deps.get_reranker()
        except BaseException as error:
            errors.append(error)

    try:
        leader = threading.Thread(target=ask_for_the_model)
        leader.start()
        assert entered.wait(30)
        others = [threading.Thread(target=ask_for_the_model) for _ in range(4)]
        for thread in others:
            thread.start()
        assert CountingEvent.all_waiting.wait(30)
        release.set()
        for thread in [leader, *others]:
            thread.join(30)
    finally:
        release.set()
        deps.reset()
    assert len(attempts) == 1
    assert [type(e).__name__ for e in errors].count("ModelUnavailable") == 1
    shared = [e for e in errors if isinstance(e, deps.AttemptFailed)]
    assert len(shared) == 4 and all(isinstance(e.cause, ModelUnavailable) for e in shared)
    # Each is answered like the one that made the attempt.
    app = create_app()

    @app.get("/shared")
    def raise_shared() -> None:
        raise shared[0]

    response = TestClient(app, raise_server_exceptions=False).get("/shared")
    assert_says_what_to_do(response, "Xenova")
