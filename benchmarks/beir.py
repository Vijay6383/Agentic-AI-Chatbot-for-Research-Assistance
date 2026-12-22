"""The two public test collections, SciFact and NFCorpus, from BEIR on Hugging Face.

Each file is fetched once from a pinned revision into the user's cache folder, and its
checksum is checked every time before it is read. Both datasets are CC BY-SA 4.0 (their
dataset cards); neither is part of this repository.
"""

import csv
import hashlib
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import httpx

SMALL_QUESTIONS = 100
SMALL_DOCUMENTS = 1000
_SEED = 20261222  # never change it: another sample has other scores than the baseline's


@dataclass(frozen=True)
class File:
    repository: str
    revision: str
    path: str
    sha256: str

    @property
    def url(self) -> str:
        return (
            f"https://huggingface.co/datasets/{self.repository}/resolve/{self.revision}/{self.path}"
        )


def _files(name: str, revision: str, qrels: str, *checksums: str) -> tuple[File, File, File]:
    corpus, questions, judged = checksums
    return (
        File(f"BeIR/{name}", revision, "corpus/corpus-00000-of-00001.parquet", corpus),
        File(f"BeIR/{name}", revision, "queries/queries-00000-of-00001.parquet", questions),
        File(f"BeIR/{name}-qrels", qrels, "test.tsv", judged),
    )


# Corpus, questions and the relevance judgments of the test questions.
DATASETS = {
    "scifact": _files(
        "scifact",
        "b3b5335604bf5ee3c4447671af975ea25143d4f5",
        "2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029",
        "243324b35f03d82bd6d98a5f575966876e86cad7ce16e5333a35b1b793dc4f45",
        "1c37956c5dc8b810b60302323c24d1a9e79e26411ba8f5ad9d0888642e2a9034",
        "0864bb985e0ca2367ba217977e72004d549054b2b06666ed9d4825ac7c21284c",
    ),
    "nfcorpus": _files(
        "nfcorpus",
        "b5026a0e96e8a7ac4f95f482a596389289d46269",
        "a451b3b26d3ae1358f259c1a3a4dd61fcea35a65",
        "f2a1c0b570a5efdf23cfa36f5e573d062cc113c6e7251e22c69b323a33ea895e",
        "edd2b878b8130fb3b5e3c4b9428ddc1e67fbd6eedf8ae099fca3b87838ba6b29",
        "f8fba6ef3d4dd9c3a242a8ba4ae38276fc3622fce7dcbae764766d564542fd2a",
    ),
}

# nDCG@10 that others measured on the same test questions, to compare ours with.
PUBLISHED = {
    "sources": {
        "BM25": "Kamalloo et al., Resources for Brewing BEIR, arXiv 2306.07471, Table 3 "
        "('flat': title and text in one field, as here; 'multifield': two fields, also Table 2)",
        "bge-small-en-v1.5": "MTEB results in the model card of BAAI/bge-small-en-v1.5 "
        "on Hugging Face",
    },
    "scifact": {"BM25 flat": 0.679, "BM25 multifield": 0.665, "bge-small-en-v1.5": 0.713},
    "nfcorpus": {"BM25 flat": 0.322, "BM25 multifield": 0.325, "bge-small-en-v1.5": 0.343},
}


class ChecksumError(Exception):
    """A file is not the one this code was written against."""


@dataclass(frozen=True)
class Dataset:
    name: str
    corpus: dict[str, tuple[str, str]]  # document ID: title, text
    questions: dict[str, str]  # the test questions, by ID
    relevant: dict[str, dict[str, int]]  # question ID: document ID: grade
    revisions: dict[str, str]  # repository: the revision the data is from


def _download(url: str, into: Path) -> None:
    headers = {"User-Agent": "search-benchmark"}
    with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=60) as response:
        response.raise_for_status()
        with into.open("wb") as file:
            for block in response.iter_bytes():
                file.write(block)


def fetch(
    url: str, target: Path, sha256: str, get: Callable[[str, Path], None] = _download
) -> Path:
    """``target``, downloaded first when it is not there. Raises ``ChecksumError`` when its
    content is not the expected one; a wrong or broken download is not kept."""
    if target.exists():
        _check(target, target, sha256)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f"{target.name}.part")
    try:
        get(url, part)
        _check(part, target, sha256)
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    return target


def _check(file: Path, target: Path, sha256: str) -> None:
    with file.open("rb") as content:
        found = hashlib.file_digest(content, "sha256").hexdigest()
    if found != sha256:
        raise ChecksumError(
            f"{target.name} has the checksum {found}, not {sha256}. If it is in the cache, "
            f"delete {target} to download it again."
        )


def load(name: str, folder: Path) -> Dataset:
    """``scifact``, ``nfcorpus`` or ``small`` (cut from SciFact), kept under ``folder``."""
    if name == "small":
        return small(load("scifact", folder))
    corpus, questions, judged = (
        fetch(f.url, folder / f.repository / f.revision / f.path, f.sha256) for f in DATASETS[name]
    )
    with judged.open(encoding="utf-8", newline="") as file:
        rows = csv.DictReader(file, delimiter="\t")
        grades = [(row["query-id"], row["corpus-id"], int(row["score"])) for row in rows]
    return build(
        name,
        corpus=_parquet_rows(corpus, "_id", "title", "text"),
        questions=_parquet_rows(questions, "_id", "text"),
        judged=grades,
        revisions={f.repository: f.revision for f in DATASETS[name]},
    )


def _parquet_rows(path: Path, *columns: str) -> list[tuple[str, ...]]:
    # Imported here: only reading needs it, and the tests of this module do without.
    from pyarrow import parquet

    table = parquet.read_table(path, columns=list(columns))
    return list(zip(*(table.column(c).to_pylist() for c in columns), strict=True))


def build(
    name: str,
    *,
    corpus: Iterable[tuple[str, ...]],
    questions: Iterable[tuple[str, ...]],
    judged: Iterable[tuple[str, str, int]],
    revisions: dict[str, str],
) -> Dataset:
    """A dataset from rows: (ID, title, text), (ID, question) and (question, document, grade).
    Its questions are those with at least one relevant document."""
    documents = {document: (title, text) for document, title, text in corpus}
    grades: dict[str, dict[str, int]] = {}
    for question, document, grade in judged:
        if document not in documents:
            raise ValueError(f"the judged document {document} is not in the corpus")
        grades.setdefault(question, {})[document] = grade
    relevant = {q: judged_of for q, judged_of in grades.items() if max(judged_of.values()) > 0}
    texts = {question: text for question, text in questions}
    return Dataset(
        name=name,
        corpus=documents,
        questions={q: texts[q] for q in relevant},
        relevant=relevant,
        revisions=revisions,
    )


def small(data: Dataset) -> Dataset:
    """100 of the questions with 1,000 documents: every relevant one of those questions, filled
    up with others. The same on every system: sorted first, then drawn with a fixed seed."""
    draw = random.Random(_SEED)
    questions = sorted(draw.sample(sorted(data.questions), SMALL_QUESTIONS))
    needed = {
        document
        for question in questions
        for document, grade in data.relevant[question].items()
        if grade > 0
    }
    others = sorted(set(data.corpus) - needed)
    documents = sorted(needed | set(draw.sample(others, SMALL_DOCUMENTS - len(needed))))
    kept = set(documents)
    return Dataset(
        name="small",
        corpus={d: data.corpus[d] for d in documents},
        questions={q: data.questions[q] for q in questions},
        relevant={q: {d: g for d, g in data.relevant[q].items() if d in kept} for q in questions},
        revisions=data.revisions,
    )
