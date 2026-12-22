"""What can go wrong silently in the search benchmark, without any service."""

import getpass
import hashlib
import json
import platform
import random
from pathlib import Path

import pytest

from benchmarks import beir, run_search


def made_up(questions: int = 300, documents: int = 3000) -> beir.Dataset:
    """Every question has two relevant documents of its own."""
    return beir.Dataset(
        name="scifact",
        corpus={f"d{n}": (f"title {n}", f"text {n}") for n in range(documents)},
        questions={f"q{n}": f"question {n}" for n in range(questions)},
        relevant={f"q{n}": {f"d{2 * n}": 1, f"d{2 * n + 1}": 2} for n in range(questions)},
        revisions={},
    )


def shuffled(data: beir.Dataset) -> beir.Dataset:
    def mixed(mapping):
        items = list(mapping.items())
        random.Random(7).shuffle(items)
        return dict(items)

    return beir.Dataset(
        data.name,
        mixed(data.corpus),
        mixed(data.questions),
        mixed(data.relevant),
        data.revisions,
    )


def test_small_is_100_questions_and_1000_documents_with_every_relevant_one():
    small = beir.small(made_up())

    assert (small.name, len(small.questions), len(small.corpus)) == ("small", 100, 1000)
    assert set(small.relevant) == set(small.questions)
    assert all(set(judged) <= set(small.corpus) for judged in small.relevant.values())
    assert any(int(doc[1:]) >= 600 for doc in small.corpus)  # filled up with others


def test_small_is_the_same_every_time_whatever_order_the_data_is_read_in():
    first, again = beir.small(made_up()), beir.small(shuffled(made_up()))

    assert list(first.questions) == list(again.questions)
    assert list(first.corpus) == list(again.corpus)


def test_only_questions_with_a_relevant_document_are_in_the_test_set():
    data = beir.build(
        "scifact",
        corpus=[("d1", "T", "one"), ("d2", "U", "two")],
        questions=[("q1", "first"), ("q2", "second"), ("q3", "third")],
        judged=[("q1", "d1", 1), ("q1", "d2", 0), ("q2", "d2", 0)],
        revisions={},
    )

    assert data.questions == {"q1": "first"}
    assert data.relevant == {"q1": {"d1": 1, "d2": 0}}


def test_a_relevant_document_that_is_not_in_the_corpus_is_an_error():
    with pytest.raises(ValueError, match="d9"):
        beir.build(
            "scifact",
            corpus=[("d1", "T", "one")],
            questions=[("q1", "first")],
            judged=[("q1", "d9", 1)],
            revisions={},
        )


def test_a_download_with_the_wrong_checksum_is_refused_and_not_kept(tmp_path: Path):
    target = tmp_path / "data" / "file.parquet"

    def get(url: str, into: Path) -> None:
        into.write_bytes(b"something else")

    with pytest.raises(beir.ChecksumError, match="file.parquet"):
        beir.fetch("https://example.invalid/f", target, hashlib.sha256(b"right").hexdigest(), get)

    assert list(target.parent.iterdir()) == []


def test_a_cached_file_is_checked_every_time_and_not_downloaded_again(tmp_path: Path):
    target = tmp_path / "file.tsv"
    checksum = hashlib.sha256(b"right").hexdigest()

    def get(url: str, into: Path) -> None:
        into.write_bytes(b"right")

    def never(url: str, into: Path) -> None:
        raise AssertionError("downloaded again")

    beir.fetch("https://example.invalid/f", target, checksum, get)
    beir.fetch("https://example.invalid/f", target, checksum, never)
    target.write_bytes(b"changed since")
    with pytest.raises(beir.ChecksumError):
        beir.fetch("https://example.invalid/f", target, checksum, never)


def scores(**ndcg: float) -> dict:
    return {
        "dataset": "small",
        "questions": 100,
        "documents": 1000,
        "data": {"BeIR/scifact": "abc"},
        "modes": {mode: {"ndcg@10": value} for mode, value in ndcg.items()},
    }


def test_the_check_allows_a_drop_of_002_and_no_more():
    baseline = scores(keyword=0.70, meaning=0.80)

    assert run_search.below_baseline(scores(keyword=0.68, meaning=0.95), baseline) == []
    problems = run_search.below_baseline(scores(keyword=0.6799, meaning=0.80), baseline)
    assert len(problems) == 1 and "keyword" in problems[0]


def test_the_check_fails_when_a_mode_is_missing_or_the_data_is_not_the_baselines():
    baseline = scores(keyword=0.70, meaning=0.80)

    assert any("meaning" in p for p in run_search.below_baseline(scores(keyword=0.70), baseline))
    other = scores(keyword=0.70, meaning=0.80) | {"documents": 999}
    assert any("documents" in p for p in run_search.below_baseline(other, baseline))


@pytest.mark.parametrize("dataset", ["scifact", "nfcorpus"])
def test_the_readme_shows_the_tables_of_the_committed_results(dataset: str):
    folder = Path(__file__).parents[2] / "benchmarks"
    result = json.loads((folder / "results" / f"{dataset}.json").read_text("utf-8"))
    assert run_search.markdown_table(result) in (folder / "README.md").read_text("utf-8")


def test_the_hardware_is_described_without_a_computer_or_user_name():
    hardware = run_search.hardware()

    assert set(hardware) == {"processor", "logical_cores", "memory_gb", "system"}
    assert hardware["processor"] and hardware["logical_cores"] > 0 and hardware["memory_gb"] > 0
    described = json.dumps(hardware).lower()
    assert platform.node().lower() not in described
    assert getpass.getuser().lower() not in described


def test_a_baseline_is_only_for_the_small_benchmark():
    with pytest.raises(SystemExit):
        run_search.main(["--dataset", "scifact", "--baseline", "nothing.json"])
