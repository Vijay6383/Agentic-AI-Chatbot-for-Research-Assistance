"""The embedder and the Qdrant index, against the real model and a running Qdrant."""

import logging
import os
import shutil
import socket
import subprocess
import sys
import threading
from typing import Any
from uuid import UUID, uuid4

import pytest
from qdrant_client import QdrantClient, models
from service_support import (
    TEST_QDRANT_PREFIX,
    delete_test_qdrant_objects,
    refuse_unless_test_name,
)

from research_assistant.chunking.model import Chunk
from research_assistant.config import Settings
from research_assistant.search import embedder as embedder_module
from research_assistant.search.embedder import Embedder
from research_assistant.search.index import (
    ChunkIndex,
    IndexMismatchError,
    chunk_id,
    embedding_text,
    indexed_text,
)

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
CAR_TEXT = "The car engine needed new oil, so the mechanic repaired the vehicle."


def make_chunk(ordinal: int, text: str, section: str | None = None) -> Chunk:
    return Chunk(
        ordinal=ordinal,
        kind="text",
        display_text=text,
        search_text=text,
        page_start=None,
        page_end=None,
        section=section,
        label=None,
        table_index=None,
        part_index=None,
        token_count=len(text.split()),
    )


def make_chunks(*texts: str) -> list[Chunk]:
    return [make_chunk(number, text) for number, text in enumerate(texts)]


def add_document(
    index: ChunkIndex, user: UUID, *texts: str, document_id: UUID | None = None
) -> UUID:
    document_id = document_id or uuid4()
    index.add(user_id=user, document_id=document_id, title="t", chunks=make_chunks(*texts))
    return document_id


def ids_of(document_id: UUID, *ordinals: int, chunker: str = "structural-v1") -> list[UUID]:
    return [chunk_id(document_id, chunker, ordinal) for ordinal in ordinals]


def count_points(client: QdrantClient, collection: str, document_id: UUID) -> int:
    condition = models.FieldCondition(
        key="document_id", match=models.MatchValue(value=str(document_id))
    )
    return client.count(collection, count_filter=models.Filter(must=[condition]), exact=True).count


# --- the brief's seven tests ---


def test_meaning_search_finds_paraphrase(index, alice):
    doc = add_document(
        index, alice, "Photosynthesis uses sunlight in leaves.", CAR_TEXT, "Revenue grew."
    )
    assert index.meaning(alice, "automobile", 3, None)[0] == ids_of(doc, 1)[0]


def test_keyword_search_finds_exact_code(index, alice):
    doc = add_document(
        index,
        alice,
        "The part number is QX-4417 and it ships on Monday.",
        "Part numbers look like QX-9000 or ZZ-1234 in general.",
        "Nothing relevant here at all.",
    )
    assert index.keyword(alice, "QX-4417", 3, None)[0] == ids_of(doc, 0)[0]


def test_keyword_search_matches_word_forms(index, alice):
    doc = add_document(index, alice, "The model was trained on old data.", "Sunny weather today.")
    assert index.keyword(alice, "training", 5, None) == ids_of(doc, 0)


def test_searches_never_return_another_users_chunks(index, alice, bob):
    mine = add_document(index, alice, CAR_TEXT)
    add_document(index, bob, CAR_TEXT)
    expected = ids_of(mine, 0)
    assert index.meaning(alice, "car", 10, None) == expected
    assert index.keyword(alice, "car", 10, None) == expected


def test_other_users_files_do_not_change_keyword_order(index, alice, bob):
    # "rare" is in one of alice's chunks and "common" in five. Her scores depend on how
    # common the words are in her own files only: bob's many "rare" chunks must not move them.
    add_document(
        index,
        alice,
        "rare",
        *[f"common filler {n}" for n in range(5)],
        *[f"filler only {n}" for n in range(5)],
    )
    before = index.keyword(alice, "rare common", 10, None)
    assert len(before) == 6
    add_document(index, bob, *[f"rare words number {n}" for n in range(150)])
    assert index.keyword(alice, "rare common", 10, None) == before


def test_adding_twice_does_not_duplicate(index, alice, qdrant):
    doc = uuid4()
    add_document(index, alice, CAR_TEXT, "Second chunk.", document_id=doc)
    add_document(index, alice, CAR_TEXT, "Second chunk.", document_id=doc)
    assert count_points(qdrant, index.collection, doc) == 2
    assert len(index.keyword(alice, "car", 10, None)) == 1


def test_query_prefix_is_applied_only_to_queries(embedder):
    assert embedder.embed_query("x") != embedder.embed_passages(["x"])[0]
    expected = embedder.embed_passages([QUERY_INSTRUCTION + "x"])[0]
    assert embedder.embed_query("x") == pytest.approx(expected, abs=1e-6)


# --- the embedder ---


def test_dimension_matches_the_vectors(embedder):
    assert embedder.dimension == 384
    assert len(embedder.embed_passages(["a"])[0]) == 384


def test_count_tokens_does_not_stop_at_512(embedder):
    text = " ".join(["hello"] * 2000)
    assert embedder.count_tokens(text) == 2002  # 2000 words and the two special tokens
    assert embedder.count_tokens("") == 2
    assert len(embedder.embed_passages([text])[0]) == 384  # embedding still cuts it off


def test_embedder_loads_without_network(embedder, monkeypatch):
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise OSError("network blocked")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    offline = Embedder(embedder.model_name, embedder.models_dir)
    assert len(offline.embed_query("hello")) == 384


def _fake_text_embedding(calls: list[bool], local_error: Exception) -> Any:
    real = embedder_module.TextEmbedding

    def fake(*args: Any, **kwargs: Any) -> Any:
        calls.append(bool(kwargs.get("local_files_only")))
        if kwargs.get("local_files_only"):
            raise local_error
        return real(*args, **{**kwargs, "cache_dir": str(Settings().models_dir.expanduser())})

    return fake


def test_embedder_downloads_only_when_fastembed_says_the_model_is_missing(monkeypatch, tmp_path):
    calls: list[bool] = []
    error = ValueError("Could not load model BAAI/bge-small-en-v1.5 from any source.")
    monkeypatch.setattr(embedder_module, "TextEmbedding", _fake_text_embedding(calls, error))
    Embedder("BAAI/bge-small-en-v1.5", tmp_path)
    assert calls == [True, False]


@pytest.mark.parametrize("error", [PermissionError("denied"), OSError("disk"), Exception("boom")])
def test_embedder_shows_other_load_errors_and_does_not_download(monkeypatch, tmp_path, error):
    calls: list[bool] = []
    monkeypatch.setattr(embedder_module, "TextEmbedding", _fake_text_embedding(calls, error))
    with pytest.raises(type(error)) as caught:
        Embedder("BAAI/bge-small-en-v1.5", tmp_path)
    assert caught.value is error
    assert calls == [True]


def test_corrupt_model_file_is_reported_not_downloaded_again(embedder, tmp_path, monkeypatch):
    shutil.copytree(
        embedder.models_dir / "models--Qdrant--bge-small-en-v1.5-onnx-Q",
        tmp_path / "models--Qdrant--bge-small-en-v1.5-onnx-Q",
    )
    tokenizer = next(tmp_path.glob("models--*/snapshots/*/tokenizer.json"))
    tokenizer.write_bytes(b"x" * tokenizer.stat().st_size)  # same size, so it looks complete

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a download was attempted")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    with pytest.raises(Exception, match="expected value"):
        Embedder(embedder.model_name, tmp_path)


@pytest.mark.parametrize("import_hub_first", [False, True])
def test_hugging_face_telemetry_and_symlink_warning_are_off(import_hub_first):
    code = (
        ("import huggingface_hub\n" if import_hub_first else "")
        + "import research_assistant.search.embedder\n"
        + "import huggingface_hub.constants as c\n"
        + "print(c.HF_HUB_DISABLE_TELEMETRY, c.HF_HUB_DISABLE_SYMLINKS_WARNING)"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "DISABLE_TELEMETRY"))}
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    assert result.stdout.split() == ["True", "True"]


# --- names and the setup of the collection ---


def test_collection_name_has_no_prefix_by_default(qdrant, embedder):
    plain = ChunkIndex(qdrant, embedder, "structural-v1", prefix="")
    assert plain.collection == "chunks__bge-small-en-v1-5__structural-v1"
    assert plain.alias == "chunks-active"
    other = ChunkIndex(qdrant, embedder, "fixed-v1", prefix="x-")
    assert other.collection == "x-chunks__bge-small-en-v1-5__fixed-v1"
    assert other.alias == "x-chunks-active"


def test_prefix_comes_from_the_settings_when_not_given(index):
    assert index.collection.startswith(TEST_QDRANT_PREFIX + "chunks__")


def test_chunk_id_is_stable_and_distinct():
    doc = uuid4()
    assert chunk_id(doc, "structural-v1", 3) == chunk_id(doc, "structural-v1", 3)
    ids = {
        chunk_id(doc, "structural-v1", 3),
        chunk_id(doc, "fixed-v1", 3),
        chunk_id(doc, "structural-v1", 4),
    }
    assert len(ids) == 3
    assert chunk_id(UUID(int=1), "structural-v1", 0) == UUID("0d4e3384-fe50-58ef-8f56-bc39f8e90d35")


def test_indexed_text_puts_title_section_and_text_on_separate_lines():
    assert indexed_text("Title", make_chunk(0, "Body", "Intro")) == "Title\nIntro\nBody"
    assert indexed_text("Title", make_chunk(0, "Body")) == "Title\nBody"


def test_ensure_twice_changes_nothing(index, qdrant):
    index.ensure()
    index.ensure()
    assert index.collection in {c.name for c in qdrant.get_collections().collections}
    assert qdrant.get_collection(index.alias).config.params.vectors is not None
    schema = qdrant.get_collection(index.collection).payload_schema
    assert set(schema) == {"user_id", "document_id", "keyword_text"}


def test_ensure_adds_a_missing_index_to_an_existing_collection(index, qdrant, alice):
    qdrant.delete_payload_index(index.collection, "document_id")
    qdrant.delete_payload_index(index.collection, "keyword_text")
    assert set(qdrant.get_collection(index.collection).payload_schema) == {"user_id"}
    index.ensure()
    assert set(qdrant.get_collection(index.collection).payload_schema) == {
        "user_id",
        "document_id",
        "keyword_text",
    }
    add_document(index, alice, CAR_TEXT)
    assert len(index.keyword(alice, "car", 5, None)) == 1


def test_ensure_leaves_an_alias_that_points_elsewhere(embedder, qdrant, caplog):
    other = f"{TEST_QDRANT_PREFIX}chunks__other-model__s1"
    qdrant.create_collection(
        other, vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE)
    )
    qdrant.update_collection_aliases(
        [
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(
                    collection_name=other, alias_name=f"{TEST_QDRANT_PREFIX}chunks-active"
                )
            )
        ]
    )
    index = ChunkIndex(qdrant, embedder, "structural-v1")
    with caplog.at_level(logging.WARNING, logger="research_assistant.search.index"):
        index.ensure()
    assert [a.collection_name for a in qdrant.get_aliases().aliases] == [other]
    assert "reindex" in caplog.text
    delete_test_qdrant_objects(qdrant)


def test_ensure_points_a_new_alias_at_the_collection(index, qdrant):
    aliases = {a.alias_name: a.collection_name for a in qdrant.get_aliases().aliases}
    assert aliases == {index.alias: index.collection}


# --- filters, ordering, odd queries ---


def test_document_filter(index, alice):
    first = add_document(index, alice, "alpha shared word", "alpha extra")
    second = add_document(index, alice, "alpha shared again")
    both = {*ids_of(first, 0, 1), *ids_of(second, 0)}
    for search in (index.keyword, index.meaning):
        assert set(search(alice, "alpha", 10, None)) == both
        assert set(search(alice, "alpha", 10, [second])) == set(ids_of(second, 0))
        assert set(search(alice, "alpha", 10, [first, second])) == both
        assert search(alice, "alpha", 10, []) == []
        assert search(alice, "alpha", 10, [uuid4()]) == []


def test_limit_is_respected(index, alice):
    add_document(index, alice, *[f"alpha item {n}" for n in range(8)])
    assert len(index.keyword(alice, "alpha", 3, None)) == 3
    assert len(index.meaning(alice, "alpha", 3, None)) == 3


def test_equal_scores_come_out_in_id_order(index, alice):
    add_document(index, alice, *["identical words here"] * 6)
    for search in (index.keyword, index.meaning):
        first = search(alice, "identical words", 10, None)
        assert len(first) == 6
        assert first == sorted(first, key=str)
        assert search(alice, "identical words", 10, None) == first


@pytest.mark.parametrize("query", ["", "   ", "the of and a", "!!! ... ???", "-", "the"])
def test_keyword_search_with_nothing_to_match_returns_nothing(index, alice, query):
    add_document(index, alice, "the cat sat on the mat")
    assert index.keyword(alice, query, 5, None) == []


def test_empty_query_does_not_raise_in_meaning_search(index, alice):
    add_document(index, alice, CAR_TEXT)
    assert isinstance(index.meaning(alice, "", 5, None), list)


@pytest.mark.parametrize(
    "query",
    [
        "\"quoted phrase\" and 'single'",
        "(brackets) [square] {curly} <angle>",
        "emoji 🚗😀 text",
        "colon: AND OR NOT * ? \\ / ~ ^",
        "null\x00byte",
        "line one\nline two\ttab",
        "word " * 5000,
        "x" * 20000,
    ],
)
def test_odd_queries_work_in_both_searches(index, alice, query):
    add_document(index, alice, CAR_TEXT, "quoted phrase and word everywhere")
    assert isinstance(index.keyword(alice, query, 5, None), list)
    assert isinstance(index.meaning(alice, query, 5, None), list)


def test_payload_holds_only_the_three_fields(index, alice, qdrant):
    doc = add_document(index, alice, CAR_TEXT)
    point = qdrant.retrieve(index.collection, [str(chunk_id(doc, "structural-v1", 0))])[0]
    assert point.payload == {
        "user_id": str(alice),
        "document_id": str(doc),
        "keyword_text": "t\n" + CAR_TEXT,
    }


def test_add_writes_in_batches(index, alice, qdrant):
    doc = add_document(index, alice, *[f"item number {n}" for n in range(150)])
    assert count_points(qdrant, index.collection, doc) == 150
    assert len(index.keyword(alice, "item", 200, None)) == 150
    index.add(user_id=alice, document_id=uuid4(), title="t", chunks=[])


# --- removing ---


def test_remove_document_clears_every_chunks_collection(index, qdrant, embedder, alice):
    doc = uuid4()
    keep = add_document(index, alice, CAR_TEXT)
    add_document(index, alice, CAR_TEXT, "more", document_id=doc)
    old = ChunkIndex(qdrant, embedder, "fixed-v1")
    old.ensure()
    old.add(user_id=alice, document_id=doc, title="t", chunks=make_chunks(CAR_TEXT))
    assert old.collection != index.collection
    index.remove_document(doc)
    assert count_points(qdrant, index.collection, doc) == 0
    assert count_points(qdrant, old.collection, doc) == 0
    assert count_points(qdrant, index.collection, keep) == 1


def test_remove_unknown_document_succeeds(index):
    index.remove_document(uuid4())


def test_remove_leaves_collections_of_other_prefixes(index, qdrant, embedder, alice):
    other = ChunkIndex(qdrant, embedder, "s1", prefix=f"{TEST_QDRANT_PREFIX}x-")
    other.ensure()
    doc = uuid4()
    other.add(user_id=alice, document_id=doc, title="t", chunks=make_chunks(CAR_TEXT))
    index.remove_document(doc)
    assert count_points(qdrant, other.collection, doc) == 1


# --- the guard on test cleanup ---


@pytest.mark.parametrize(
    "name",
    ["chunks__bge-small-en-v1-5__structural-v1", "chunks-active", "tasks", "xtest_a", "", "test"],
)
def test_cleanup_refuses_names_the_tests_do_not_make(name):
    with pytest.raises(RuntimeError, match="Refusing"):
        refuse_unless_test_name(name)


def test_cleanup_deletes_only_test_names(qdrant):
    others = ["chunks__cleanup-guard-check__structural-v1", "tasks", "xtest_chunks__a"]
    for name in others:
        qdrant.create_collection(
            name, vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE)
        )
    qdrant.create_collection(
        f"{TEST_QDRANT_PREFIX}chunks__a",
        vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE),
    )
    try:
        delete_test_qdrant_objects(qdrant)
        remaining = {c.name for c in qdrant.get_collections().collections}
        assert set(others) <= remaining
        assert f"{TEST_QDRANT_PREFIX}chunks__a" not in remaining
    finally:
        for name in others:
            qdrant.delete_collection(name)


def test_collection_with_a_very_long_name_works(qdrant, embedder, alice):
    # Windows limits paths to 260 characters; Qdrant must be started with extended paths.
    long_chunker = "long-" + "x" * 70
    index = ChunkIndex(qdrant, embedder, long_chunker)
    assert len(index.collection) > 80
    index.ensure()
    doc = add_document(index, alice, CAR_TEXT)
    assert index.keyword(alice, "car", 5, None) == [chunk_id(doc, long_chunker, 0)]
    assert index.meaning(alice, "car", 5, None) == [chunk_id(doc, long_chunker, 0)]
    delete_test_qdrant_objects(qdrant)


# --- the embedded text includes title and section ---


def _first(index: ChunkIndex, user: UUID, query: str) -> UUID:
    return index.meaning(user, query, 1, None)[0]


def test_title_is_part_of_what_is_embedded(index, alice):
    body = "It entered production in 1998 and was exported to many countries."
    beetle, tulip = uuid4(), uuid4()
    for doc, title in ((beetle, "The Volkswagen Beetle car"), (tulip, "Growing tulip flowers")):
        index.add(user_id=alice, document_id=doc, title=title, chunks=make_chunks(body))
    assert _first(index, alice, "Volkswagen Beetle") == ids_of(beetle, 0)[0]
    assert _first(index, alice, "tulip flowers") == ids_of(tulip, 0)[0]


def test_section_is_part_of_what_is_embedded(index, alice):
    body = "It entered production in 1998 and was exported to many countries."
    doc = uuid4()
    chunks = [make_chunk(0, body, "Volkswagen Beetle car"), make_chunk(1, body, "Growing tulip")]
    index.add(user_id=alice, document_id=doc, title="Notes", chunks=chunks)
    assert _first(index, alice, "Volkswagen Beetle") == ids_of(doc, 0)[0]
    assert _first(index, alice, "growing tulip") == ids_of(doc, 1)[0]


def test_a_long_title_never_pushes_the_end_of_the_passage_out(embedder):
    passage = " ".join(f"word{n}" for n in range(60))
    long_title = "title " * 600
    chunk = make_chunk(0, passage, "section " * 600)
    text = embedding_text(embedder, long_title, chunk)
    assert embedder.count_tokens(text) <= 512
    assert text.endswith(passage)
    assert text.startswith("title")


def test_short_title_and_section_are_kept_whole(embedder):
    chunk = make_chunk(0, "Body text", "Intro")
    assert embedding_text(embedder, "Title", chunk) == indexed_text("Title", chunk)


def test_keyword_text_keeps_a_long_title_in_full(index, alice, qdrant):
    title = "title " * 600
    doc = uuid4()
    index.add(user_id=alice, document_id=doc, title=title, chunks=make_chunks("Body"))
    point = qdrant.retrieve(index.collection, [str(chunk_id(doc, "structural-v1", 0))])[0]
    assert point.payload["keyword_text"] == title + "\nBody"


# --- ensure is safe when several programs start together ---


def _ensure_together(
    index: ChunkIndex, barrier: threading.Barrier, errors: list[BaseException]
) -> None:
    barrier.wait()
    try:
        index.ensure()
    except BaseException as error:
        errors.append(error)


def test_ensure_from_many_threads_at_once(qdrant, embedder):
    for attempt in range(8):
        indexes = [ChunkIndex(qdrant, embedder, f"race{attempt}") for _ in range(8)]
        barrier = threading.Barrier(len(indexes))
        errors: list[BaseException] = []
        threads = [
            threading.Thread(target=_ensure_together, args=(index, barrier, errors))
            for index in indexes
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert errors == []
        names = {a.alias_name: a.collection_name for a in qdrant.get_aliases().aliases}
        assert names[indexes[0].alias] in {i.collection for i in indexes}
        assert set(qdrant.get_collection(indexes[0].collection).payload_schema) == {
            "user_id",
            "document_id",
            "keyword_text",
        }
        delete_test_qdrant_objects(qdrant)


# --- ensure checks what is already there ---


def test_fresh_collection_has_the_settings_ensure_asks_for(index, qdrant, caplog):
    schema = qdrant.get_collection(index.collection).payload_schema
    assert schema["user_id"].params.is_tenant is True
    text = schema["keyword_text"].params
    assert text.tokenizer == models.TokenizerType.WORD
    assert text.lowercase is True
    assert text.stopwords == models.Language.ENGLISH
    assert text.stemmer.language == models.SnowballLanguage.ENGLISH
    assert text.scoring is not None
    with caplog.at_level(logging.WARNING, logger="research_assistant.search.index"):
        index.ensure()
    assert caplog.records == []


@pytest.mark.parametrize(
    "vectors",
    [
        models.VectorParams(size=8, distance=models.Distance.COSINE),
        models.VectorParams(size=384, distance=models.Distance.DOT),
        {"named": models.VectorParams(size=384, distance=models.Distance.COSINE)},
    ],
)
def test_ensure_refuses_a_collection_with_other_vectors(embedder, qdrant, vectors):
    index = ChunkIndex(qdrant, embedder, "structural-v1")
    qdrant.create_collection(index.collection, vectors_config=vectors)
    try:
        with pytest.raises(IndexMismatchError, match="reindex") as caught:
            index.ensure()
        assert index.collection in str(caught.value)
    finally:
        delete_test_qdrant_objects(qdrant)


def test_ensure_warns_about_an_index_with_other_settings_and_keeps_it(index, qdrant, caplog):
    qdrant.create_payload_index(
        index.collection,
        "keyword_text",
        field_schema=models.TextIndexParams(type=models.TextIndexType.TEXT, lowercase=False),
    )
    qdrant.create_payload_index(
        index.collection,
        "user_id",
        field_schema=models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD),
    )
    with caplog.at_level(logging.WARNING, logger="research_assistant.search.index"):
        index.ensure()
    assert "keyword_text" in caplog.text
    assert "user_id" in caplog.text
    assert "reindex" in caplog.text
    schema = qdrant.get_collection(index.collection).payload_schema
    assert schema["keyword_text"].params.lowercase is False
