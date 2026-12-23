"""The benchmark's own database and collection, and one whole run on three documents."""

from collections.abc import Iterator
from uuid import uuid4

import pytest
from qdrant_client import QdrantClient, models
from sqlalchemy import create_engine, inspect, text

from benchmarks import beir, exact_codes, run_search, tune_ranking
from benchmarks.scratch import NotOurs, scratch
from research_assistant.config import get_settings
from research_assistant.db.session import get_engine

pytestmark = pytest.mark.usefixtures("_prepared_database")


def databases() -> set[str]:
    """Those a benchmark beside this test's database could have made (other test runs make
    their own databases meanwhile)."""
    own = f"{get_engine().url.database}_"
    admin = create_engine(get_engine().url.set(database="postgres"))
    try:
        with admin.connect() as connection:
            found = connection.scalars(text("SELECT datname FROM pg_database"))
            return {name for name in found if name.startswith(own)}
    finally:
        admin.dispose()


def collections(client: QdrantClient) -> set[str]:
    names = {c.name for c in client.get_collections().collections}
    return names | {a.alias_name for a in client.get_aliases().aliases}


def make_collection(client: QdrantClient, name: str) -> None:
    vectors = models.VectorParams(size=4, distance=models.Distance.COSINE)
    client.create_collection(name, vectors_config=vectors)


@pytest.fixture
def name() -> str:
    return f"bench_{uuid4().hex[:12]}"


@pytest.fixture
def before(qdrant: QdrantClient) -> Iterator[tuple[set[str], set[str], str]]:
    yield databases(), collections(qdrant), str(get_engine().url)


@pytest.mark.parametrize("ending", [None, RuntimeError, KeyboardInterrupt])
def test_the_run_has_its_own_database_and_removes_what_it_made(
    qdrant: QdrantClient, name: str, before, ending: type[BaseException] | None
):
    app_url = get_engine().url

    def run() -> None:
        with scratch(qdrant, name) as prefix:
            assert get_engine().url.database == f"{app_url.database}_{name}"
            assert inspect(get_engine()).has_table("chunks")  # migrated
            make_collection(qdrant, f"{prefix}chunks__x__y")
            create = models.CreateAlias(
                collection_name=f"{prefix}chunks__x__y", alias_name=f"{prefix}chunks-active"
            )
            qdrant.update_collection_aliases([models.CreateAliasOperation(create_alias=create)])
            if ending is not None:
                raise ending

    if ending is None:
        run()
    else:
        with pytest.raises(ending):
            run()

    assert (databases(), collections(qdrant), str(get_engine().url)) == before
    assert get_settings().database_url.endswith(app_url.database)


def test_a_database_the_run_did_not_make_is_refused_and_left_alone(qdrant: QdrantClient, name: str):
    url = get_engine().url
    theirs = f"{url.database}_{name}"
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as connection:
        connection.execute(text(f'CREATE DATABASE "{theirs}"'))
    try:
        with pytest.raises(NotOurs, match=theirs), scratch(qdrant, name):
            pytest.fail("ran in a database it did not make")
        assert theirs in databases()
    finally:
        with admin.connect() as connection:
            connection.execute(text(f'DROP DATABASE "{theirs}"'))
        admin.dispose()


def test_collections_the_run_did_not_make_are_refused_and_left_alone(
    qdrant: QdrantClient, name: str
):
    theirs = f"{get_settings().qdrant_prefix}{name}_kept"
    make_collection(qdrant, theirs)
    existing = databases()
    try:
        with pytest.raises(NotOurs, match=theirs), scratch(qdrant, name):
            pytest.fail("ran beside collections it did not make")
        assert theirs in collections(qdrant)
        assert databases() == existing
    finally:
        qdrant.delete_collection(theirs)


def test_a_run_searches_all_four_ways_through_the_app_and_leaves_nothing(
    qdrant: QdrantClient, embedder, reranker, before
):
    # The first question shares its words with a title only: found when the title is indexed.
    data = beir.build(
        "scifact",
        corpus=[
            ("1", "Glaciers in the Alps", "They have lost much of their volume."),
            ("2", "Bread", "Flour, water and salt make a dough that yeast fills with gas."),
            ("3", "Tides", "The pull of the Moon raises the sea twice a day."),
        ],
        questions=[("a", "Alps glaciers"), ("b", "What makes the sea rise and fall?")],
        judged=[("a", "1", 1), ("b", "3", 2)],
        revisions={},
    )

    modes = run_search.measure(data, qdrant, embedder, reranker)

    assert list(modes) == ["keyword", "meaning", "hybrid", "hybrid_rerank"]
    for mode, scored in modes.items():
        assert (scored["ndcg@10"], scored["recall@20"], scored["mrr@10"]) == (1.0, 1.0, 1.0), mode
        assert 0 < scored["median_ms"] <= scored["p95_ms"]
    assert (databases(), collections(qdrant), str(get_engine().url)) == before


def test_the_tuning_asks_the_apps_search_and_scores_every_variant(
    qdrant: QdrantClient, embedder, reranker, before
):
    data = beir.build(
        "scifact",
        corpus=[
            ("1", "Glaciers in the Alps", "They have lost much of their volume."),
            ("2", "Bread", "Flour, water and salt make a dough that yeast fills with gas."),
            ("3", "Tides", "The pull of the Moon raises the sea twice a day."),
        ],
        questions=[("a", "Alps glaciers"), ("b", "What makes the sea rise and fall?")],
        judged=[("a", "1", 1), ("b", "3", 2)],
        revisions={},
    )

    scored = tune_ranking.tune(data, qdrant, embedder, reranker)

    assert set(scored) == set(tune_ranking.VARIANTS)
    assert all(values == [1.0, 1.0] for values in scored.values()), scored
    assert (databases(), collections(qdrant), str(get_engine().url)) == before


def test_a_short_run_of_the_exact_codes_counts_every_variant(
    qdrant: QdrantClient, embedder, reranker, before
):
    counts = exact_codes.run(exact_codes.collection(sections=8), qdrant, embedder, reranker)

    assert set(counts) == set(tune_ranking.VARIANTS)
    # Of eight sections, two are asked for, twice each. Every one of them is in the 20, and
    # among so few the right one is among the first 6.
    for variant, found in counts.items():
        assert 0 <= found["first"] <= found["among the first 6"] == 4, variant
    assert (databases(), collections(qdrant), str(get_engine().url)) == before
