"""What can go wrong silently in the search benchmark, without any service."""

import getpass
import hashlib
import json
import platform
import random
from pathlib import Path

import httpx
import pytest

from benchmarks import beir, exact_codes, run_search, tune_ranking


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


def test_the_readme_shows_the_table_of_the_committed_tuning():
    folder = Path(__file__).parents[2] / "benchmarks"
    result = json.loads((folder / "results" / "tuning.json").read_text("utf-8"))
    assert tune_ranking.markdown_table(result) in (folder / "README.md").read_text("utf-8")
    assert result["chosen"] == tune_ranking.CHOSEN  # measured with what the app does now


def test_the_readme_shows_the_table_of_the_committed_exact_codes():
    folder = Path(__file__).parents[2] / "benchmarks"
    result = json.loads((folder / "results" / "exact_codes.json").read_text("utf-8"))
    assert exact_codes.markdown_table(result) in (folder / "README.md").read_text("utf-8")
    assert result["chosen"] == tune_ranking.CHOSEN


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


def failing(times: int):
    """A download that breaks off this many times before it works."""
    calls = []

    def get(url: str, into: Path) -> None:
        calls.append(url)
        into.write_bytes(b"right" if len(calls) > times else b"ri")
        if len(calls) <= times:
            raise httpx.ReadTimeout("no answer")

    return get, calls


@pytest.mark.parametrize("times", [1, 2])
def test_a_download_that_fails_is_tried_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, times: int
):
    monkeypatch.setattr(beir, "RETRY_PAUSE_SECONDS", 0)
    get, calls = failing(times)
    target = tmp_path / "file.tsv"

    beir.fetch("https://example.invalid/f", target, hashlib.sha256(b"right").hexdigest(), get)

    assert target.read_bytes() == b"right" and len(calls) == times + 1


def test_a_download_is_given_up_after_three_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(beir, "RETRY_PAUSE_SECONDS", 0)
    get, calls = failing(3)

    with pytest.raises(httpx.ReadTimeout):
        beir.fetch("https://example.invalid/f", tmp_path / "file.tsv", "0" * 64, get)

    assert len(calls) == 3 and list(tmp_path.iterdir()) == []


def fake_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, judged: dict[str, list[str]]):
    """``beir`` reads made-up files: 400 questions and documents, and per judgments file the
    questions named in ``judged``. Returns the list of judgments files that were read."""
    read = []

    def fetch(url: str, target: Path, sha256: str) -> Path:
        if target.suffix == ".tsv":
            read.append(target.name)
            path = tmp_path / target.name
            rows = [f"{question}\td{question[1:]}\t1" for question in judged[target.name]]
            path.write_text("query-id\tcorpus-id\tscore\n" + "\n".join(rows), "utf-8")
            return path
        return target

    def rows(path: Path, *columns: str) -> list[tuple[str, ...]]:
        if "title" in columns:
            return [(f"d{n}", "title", "text") for n in range(400)]
        return [(f"q{n}", f"question {n}") for n in range(400)]

    monkeypatch.setattr(beir, "fetch", fetch)
    monkeypatch.setattr(beir, "_parquet_rows", rows)
    return read


@pytest.mark.parametrize(("dataset", "file"), [("scifact", "train.tsv"), ("nfcorpus", "dev.tsv")])
def test_the_practice_questions_are_all_of_the_practice_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset: str, file: str
):
    practice = [f"q{n}" for n in range(350)]
    read = fake_files(monkeypatch, tmp_path, {file: practice, "test.tsv": ["q399"]})

    data = beir.load_practice(dataset, tmp_path)

    assert list(data.questions) == practice and list(data.relevant) == practice
    assert len(data.corpus) == 400
    assert read == [file, "test.tsv"]  # the test questions only to be sure none is among them


def test_a_practice_question_that_is_also_a_test_question_stops_the_tuning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    fake_files(
        monkeypatch,
        tmp_path,
        {"train.tsv": [f"q{n}" for n in range(10)], "test.tsv": ["q7"]},
    )
    with pytest.raises(ValueError, match="q7"):
        beir.load_practice("scifact", tmp_path)


def test_the_benchmark_itself_reads_the_test_questions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    read = fake_files(monkeypatch, tmp_path, {"test.tsv": ["q1"]})
    assert list(beir.load("scifact", tmp_path).questions) == ["q1"]
    assert read == ["test.tsv"]


def test_the_variants_are_worked_out_from_the_places_of_each_stage():
    def hit(name: str, meaning, keyword, fused, reranked) -> tune_ranking.Found:
        return tune_ranking.Found(name, meaning, keyword, fused, reranked)

    # As in the search test: both searches say a, b, c; the reranking model says b, c, a.
    found = [hit("b", 2, 2, 2, 1), hit("a", 1, 1, 1, 3), hit("c", 3, 3, 3, 2)]
    orders = {name: tune_ranking.order(found, variant) for name, variant in
              tune_ranking.VARIANTS.items()}  # fmt: skip

    assert orders["hybrid"] == ["a", "b", "c"]
    assert orders["reranker alone"] == ["b", "c", "a"]
    assert orders["vote, k = 10, reranker counts once"] == ["a", "b", "c"]
    assert orders["vote, k = 10, reranker counts 2 times"] == ["b", "a", "c"]
    assert len(orders) == 6 and tune_ranking.CHOSEN in orders


def test_equal_votes_keep_the_merged_order_in_the_variants():
    found = [  # each is first, second and third once
        tune_ranking.Found("c", 3, 2, 3, 1),
        tune_ranking.Found("a", 1, 3, 2, 2),
        tune_ranking.Found("b", 2, 1, 1, 3),
    ]
    chosen = tune_ranking.VARIANTS[tune_ranking.CHOSEN]
    assert tune_ranking.order(found, chosen) == ["b", "a", "c"]


def test_the_paired_randomization_test():
    # Every question better by the same amount: a mean this far from 0 needs all 12 signs
    # alike, 2 of 4096 ways.
    assert tune_ranking.randomization_test([0.5] * 12, [0.25] * 12) < 0.002
    assert tune_ranking.randomization_test([0.5, 0.25] * 6, [0.25, 0.5] * 6) == 1.0
    assert tune_ranking.randomization_test([0.3, 0.9], [0.3, 0.9]) == 1.0
    first, second = [0.9, 0.1, 0.8, 0.4, 0.7], [0.5, 0.2, 0.6, 0.4, 0.3]
    assert tune_ranking.randomization_test(first, second) == tune_ranking.randomization_test(
        first, second
    )


def test_the_chosen_variant_is_compared_with_hybrid_the_reranker_and_the_other_weight():
    scores = {name: [0.5, 0.25] for name in tune_ranking.VARIANTS}

    compared = tune_ranking.summary(scores)["p_of_chosen_against"]

    once, twice = (
        "vote, k = 10, reranker counts once",
        "vote, k = 10, reranker counts 2 times",
    )
    assert tune_ranking.CHOSEN in (once, twice)
    assert set(compared) == {"hybrid", "reranker alone", once, twice} - {tune_ranking.CHOSEN}


def measured(ndcg: dict[str, float]) -> dict:
    return {
        "dataset": "small",
        "questions": 100,
        "documents": 1000,
        "data": {"BeIR/scifact": "abc"},
        "modes": {
            mode: {"ndcg@10": value, "recall@20": 1.0, "mrr@10": 1.0, "median_ms": 1, "p95_ms": 1}
            for mode, value in ndcg.items()
        },
    }


@pytest.mark.parametrize(("expected", "code"), [(0.7, 0), (0.75, 1)])
def test_the_exit_code_of_the_check_says_whether_it_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, expected: float, code: int
):
    """What GitHub goes by. The data, the models, Qdrant and the measuring are stand-ins."""

    class Client:
        def info(self):
            return type("Info", (), {"version": "1.0"})()

        def close(self) -> None:
            pass

    result = measured({"keyword": 0.7})
    data = beir.Dataset(
        "small",
        corpus={str(n): ("", "") for n in range(1000)},
        questions={str(n): "" for n in range(100)},
        relevant={},
        revisions=result["data"],
    )
    monkeypatch.setattr(run_search.beir, "load", lambda name, folder: data)
    monkeypatch.setattr(run_search, "Embedder", lambda name, folder: None)
    monkeypatch.setattr(run_search, "Reranker", lambda name, folder: None)
    monkeypatch.setattr(run_search, "make_qdrant_client", lambda url, timeout: Client())
    monkeypatch.setattr(run_search, "measure", lambda *args: result["modes"])
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(measured({"keyword": expected})), "utf-8")

    arguments = ["--dataset", "small", "--baseline", str(baseline), "--output", str(tmp_path)]
    assert run_search.main(arguments) == code


def test_the_exact_code_collection_names_each_code_in_its_title_only():
    data = exact_codes.collection()

    titles = [title for title, _ in data.corpus.values()]
    assert len(set(titles)) == len(data.corpus) == 400
    assert titles[0] == "Part XK-4400-A" and titles[27] == "Part XK-4427-B"
    assert not any("XK-" in text for _, text in data.corpus.values())
    # Every fourth section is asked for, once in a sentence and once by the code alone.
    asked = [data.questions[q] for q in data.questions][:4]
    assert asked == [
        "When is XK-4400-A replaced?", "XK-4400-A", "When is XK-4404-E replaced?", "XK-4404-E",
    ]  # fmt: skip
    assert len(data.questions) == 200
    for key, question in data.questions.items():
        [section] = data.relevant[key]
        assert data.corpus[section][0].removeprefix("Part ") in question
    assert data == exact_codes.collection()


def test_how_often_the_right_section_is_first_or_among_the_first_six():
    # Places of the right section; None: it is not among the 20.
    assert exact_codes.counted([1, 6, 7, None, 1, 2]) == {"first": 2, "among the first 6": 4}
    assert exact_codes.place(["x", "y"], "y") == 2
    assert exact_codes.place(["x", "y"], "z") is None
