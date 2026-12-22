"""Measures the app's search on a public test collection, in all four modes.

    uv run python -m benchmarks.run_search --dataset scifact|nfcorpus|small

It needs Postgres and Qdrant (DATABASE_URL, QDRANT_URL). The run makes its own database and
its own Qdrant collection and removes both at the end; it never reads or changes the app's.
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any, get_args
from uuid import UUID, uuid5

from qdrant_client import QdrantClient, models

from benchmarks import beir
from benchmarks.metrics import mrr_at, ndcg_at, percentile, recall_at
from benchmarks.scratch import scratch
from research_assistant.chunking.model import Chunk
from research_assistant.config import settings_or_exit
from research_assistant.db.models import Chunk as ChunkRow
from research_assistant.db.models import Document, DocumentStatus, User
from research_assistant.db.session import session_scope
from research_assistant.search.embedder import Embedder
from research_assistant.search.index import ChunkIndex, chunk_id, indexed_text
from research_assistant.search.qdrant import make_qdrant_client
from research_assistant.search.reranker import Reranker
from research_assistant.search.service import SearchMode, SearchService

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "benchmarks" / "results"
MODES: tuple[SearchMode, ...] = get_args(SearchMode)
MODE_NAMES = {
    "keyword": "keyword only",
    "meaning": "meaning only",
    "hybrid": "hybrid",
    "hybrid_rerank": "hybrid + reranking",
}
LIMIT = 20  # asked of each search: the app asks for 6
ALLOWED_DROP = 0.02  # in nDCG@10, below the baseline
# Part of the collection's name. One abstract is one chunk: no splitter of the app is used.
CHUNKER = "abstract"
# IDs come from the dataset's own, so equal scores (ordered by ID) fall the same way every time.
_NAMESPACE = UUID("2d1b7c52-93d4-4b0f-8a6e-51c0f3a9e417")


def _quiet(message: str) -> None:
    pass


def index_corpus(
    index: ChunkIndex, data: beir.Dataset, say: Callable[[str], None] = _quiet
) -> tuple[UUID, dict[UUID, str]]:
    """Every abstract as a ready document of one user with one chunk, its title as the file
    name. Returns the user and which of the dataset's documents each document ID stands for."""
    user_id = uuid5(_NAMESPACE, "user")
    names = {uuid5(_NAMESPACE, f"{data.name}/{key}"): key for key in data.corpus}
    chunks = {}
    with session_scope() as session:
        session.add(User(id=user_id, email="benchmark@example.invalid", password_hash="none"))
        session.flush()
        for document_id, key in names.items():
            title, abstract = data.corpus[key]
            chunk = Chunk(0, "text", abstract, abstract, None, None, None, None, None, None, 0)
            chunks[document_id] = chunk
            session.add(
                Document(
                    id=document_id,
                    user_id=user_id,
                    filename=title,
                    content_hash=key,
                    media_type="text/plain",
                    size_bytes=len(abstract.encode()),
                    status=DocumentStatus.READY,
                )
            )
            session.flush()  # the chunk refers to it
            session.add(
                ChunkRow(
                    id=chunk_id(document_id, index.chunker, 0),
                    document_id=document_id,
                    user_id=user_id,
                    chunker=index.chunker,
                    ordinal=0,
                    display_text=abstract,
                    search_text=abstract,
                    token_count=index.count_tokens(indexed_text(title, chunk)),
                )
            )
    for done, (document_id, chunk) in enumerate(chunks.items(), start=1):
        title = data.corpus[names[document_id]][0]
        index.add(user_id=user_id, document_id=document_id, title=title, chunks=[chunk])
        if done % 500 == 0:
            say(f"indexed {done} of {len(chunks)} documents")
    return user_id, names


def _wait_until_settled(client: QdrantClient, collection: str) -> None:
    """Qdrant may still be building its index; searching meanwhile could give other results."""
    deadline = time.monotonic() + 600
    while client.get_collection(collection).status != models.CollectionStatus.GREEN:
        if time.monotonic() > deadline:
            raise TimeoutError(f"Qdrant did not finish indexing {collection}")
        time.sleep(1)


def evaluate(
    service: SearchService,
    mode: SearchMode,
    user_id: UUID,
    names: dict[UUID, str],
    data: beir.Dataset,
) -> dict[str, float]:
    """The mean scores over every question, and the times of one search at a time."""

    def search(question: str) -> list[str]:
        hits = service.search(user_id, question, mode=mode, limit=LIMIT).hits
        return [names[hit.document_id] for hit in hits]

    search(next(iter(data.questions.values())))  # warm up: the first search is slower
    ndcg, recall, mrr, times = [], [], [], []
    for key, question in data.questions.items():
        started = time.perf_counter()
        ranked = search(question)
        times.append((time.perf_counter() - started) * 1000)
        ndcg.append(ndcg_at(ranked, data.relevant[key], 10))
        recall.append(recall_at(ranked, data.relevant[key], LIMIT))
        mrr.append(mrr_at(ranked, data.relevant[key], 10))
    return {
        "ndcg@10": round(statistics.fmean(ndcg), 4),
        "recall@20": round(statistics.fmean(recall), 4),
        "mrr@10": round(statistics.fmean(mrr), 4),
        "median_ms": round(statistics.median(times), 1),
        "p95_ms": round(percentile(times, 95), 1),
    }


@contextmanager
def indexed(
    data: beir.Dataset,
    client: QdrantClient,
    embedder: Embedder,
    reranker: Reranker,
    say: Callable[[str], None] = _quiet,
) -> Iterator[tuple[SearchService, UUID, dict[UUID, str]]]:
    """The app's search over ``data``, on a database and collection made for this and removed:
    the service, the user, and which document each document ID stands for."""
    with scratch(client) as prefix:
        index = ChunkIndex(client, embedder, CHUNKER, prefix=prefix)
        index.ensure()
        user_id, names = index_corpus(index, data, say)
        _wait_until_settled(client, index.collection)
        yield SearchService(index, reranker), user_id, names


def measure(
    data: beir.Dataset,
    client: QdrantClient,
    embedder: Embedder,
    reranker: Reranker,
    say: Callable[[str], None] = _quiet,
) -> dict[str, dict[str, float]]:
    """``evaluate`` for every mode, on a database and collection made for this and removed."""
    with indexed(data, client, embedder, reranker, say) as (service, user_id, names):
        results: dict[str, dict[str, float]] = {}
        for mode in MODES:
            say(f"searching {len(data.questions)} questions: {MODE_NAMES[mode]}")
            results[mode] = evaluate(service, mode, user_id, names, data)
        return results


def hardware() -> dict[str, Any]:
    """What the times were measured on. No computer name, user name or path."""
    if sys.platform == "win32":
        import ctypes
        import winreg

        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as opened:
            processor = str(winreg.QueryValueEx(opened, "ProcessorNameString")[0])
        kilobytes = ctypes.c_ulonglong()
        ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kilobytes))
        memory = kilobytes.value * 1024
    else:
        cpuinfo = Path("/proc/cpuinfo")
        lines = cpuinfo.read_text().splitlines() if cpuinfo.exists() else []
        named = (line.partition(":")[2] for line in lines if line.startswith("model name"))
        processor = next(named, platform.machine())
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return {
        "processor": " ".join(processor.split()),
        "logical_cores": os.cpu_count(),
        "memory_gb": round(memory / 2**30, 1),
        "system": f"{platform.system()} {platform.release()}",
    }


def commit() -> str:
    """The commit that was measured, and whether the code differed from it."""

    def git(*arguments: str) -> str:
        done = subprocess.run(
            ["git", *arguments], cwd=ROOT, capture_output=True, text=True, check=True
        )
        return done.stdout.strip()

    code = ["src", "benchmarks/*.py", "pyproject.toml", "uv.lock"]
    try:
        head = git("rev-parse", "HEAD")
        changed = git("status", "--porcelain", "--", *code)
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{head} with uncommitted changes" if changed else head


def below_baseline(result: dict[str, Any], baseline: dict[str, Any]) -> list[str]:
    """Why ``result`` does not pass against ``baseline``; empty when it does."""
    problems = [
        f"{what} differs from the baseline's ({result[what]} and {baseline[what]}): "
        "measure the baseline again"
        for what in ("dataset", "questions", "documents", "data")
        if result[what] != baseline[what]
    ]
    for mode, expected in baseline["modes"].items():
        if mode not in result["modes"]:
            problems.append(f"{mode} was not measured")
            continue
        found, wanted = result["modes"][mode]["ndcg@10"], expected["ndcg@10"]
        if wanted - found > ALLOWED_DROP + 1e-9:
            problems.append(
                f"{mode}: nDCG@10 is {found:.4f}, more than {ALLOWED_DROP} below {wanted:.4f}"
            )
    return problems


def markdown_table(result: dict[str, Any]) -> str:
    """The result as a table, for benchmarks/README.md."""
    rows = [
        "| Search | nDCG@10 | Recall@20 | MRR@10 | Median time | 95th percentile |",
        "|---|---|---|---|---|---|",
    ]
    for mode, scored in result["modes"].items():
        rows.append(
            f"| {MODE_NAMES[mode]} | {scored['ndcg@10']:.3f} | {scored['recall@20']:.3f} "
            f"| {scored['mrr@10']:.3f} | {scored['median_ms']:.0f} ms | {scored['p95_ms']:.0f} ms |"
        )
    return "\n".join(rows)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure the app's search.")
    parser.add_argument("--dataset", required=True, choices=["scifact", "nfcorpus", "small"])
    parser.add_argument(
        "--baseline",
        type=Path,
        help=f"with 'small': fail when an nDCG@10 is more than {ALLOWED_DROP} below this file's",
    )
    parser.add_argument("--output", type=Path, default=RESULTS, help="folder for the result file")
    options = parser.parse_args(arguments)
    if options.baseline and options.dataset != "small":
        parser.error("--baseline goes with --dataset small")
    baseline = json.loads(options.baseline.read_text("utf-8")) if options.baseline else None

    started = time.monotonic()

    def say(message: str) -> None:
        print(f"[{time.monotonic() - started:5.0f} s] {message}", flush=True)

    settings = settings_or_exit()
    models_dir = settings.models_dir.expanduser()
    data = beir.load(options.dataset, models_dir.parent / "datasets")
    say(f"{data.name}: {len(data.questions)} questions, {len(data.corpus)} documents")
    embedder = Embedder(settings.embed_model, models_dir)
    reranker = Reranker(settings.rerank_model, models_dir)
    client = make_qdrant_client(settings.qdrant_url, timeout=60)
    try:
        server = client.info().version
        modes = measure(data, client, embedder, reranker, say)
    finally:
        client.close()

    result = {
        "dataset": data.name,
        "date": datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"),
        "commit": commit(),
        "questions": len(data.questions),
        "documents": len(data.corpus),
        "results_per_search": LIMIT,
        "data": data.revisions,
        "models": {
            "embedding": settings.embed_model,
            "reranking": settings.rerank_model,
            "keyword": "BM25 of Qdrant, English stop words and stemmer",
        },
        "versions": {"qdrant": server, "fastembed": version("fastembed")},
        "hardware": hardware(),
        "modes": modes,
    }
    if data.name in beir.PUBLISHED:
        result["published_ndcg@10"] = {
            "sources": beir.PUBLISHED["sources"],
            "values": beir.PUBLISHED[data.name],
        }
    options.output.mkdir(parents=True, exist_ok=True)
    target = options.output / f"{data.name}.json"
    target.write_text(json.dumps(result, indent=2) + "\n", "utf-8", newline="\n")
    say(f"written: {target.name}")
    print(markdown_table(result))
    if baseline is None:
        return 0
    problems = below_baseline(result, baseline)
    for problem in problems:
        print(f"FAILED: {problem}")
    if not problems:
        print(f"passed: no nDCG@10 is more than {ALLOWED_DROP} below the baseline")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
