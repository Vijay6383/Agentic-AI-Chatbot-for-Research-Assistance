"""``ChunkIndex.ensure`` right after another program created the collection."""

from typing import Any

import pytest
from httpx import Headers
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from service_support import delete_test_qdrant_objects

from research_assistant.search import index as index_module
from research_assistant.search.index import ChunkIndex


class NotReady:
    """The real client, except that ``get_collection`` fails the first ``failures`` times."""

    def __init__(self, real: QdrantClient, failures: int | None, status: int = 500) -> None:
        self._real = real
        self._failures = failures  # None: always
        self._status = status
        self.calls = 0

    def get_collection(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        if self._failures is None or self.calls <= self._failures:
            raise UnexpectedResponse(
                self._status,
                "Error",
                b"Service internal error: 0 of 0 read operations failed",
                Headers(),
            )
        return self._real.get_collection(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


@pytest.fixture
def quick_retries(monkeypatch: pytest.MonkeyPatch, qdrant: QdrantClient):
    monkeypatch.setattr(index_module, "RETRY_SECONDS", 0.6)
    monkeypatch.setattr(index_module, "RETRY_PAUSE", 0.05)
    delete_test_qdrant_objects(qdrant)
    yield
    delete_test_qdrant_objects(qdrant)


def test_ensure_tries_again_when_qdrant_answers_5xx_for_a_moment(qdrant, embedder, quick_retries):
    client = NotReady(qdrant, failures=2)
    ChunkIndex(client, embedder, "retry1").ensure()  # type: ignore[arg-type]
    assert client.calls == 3


def test_ensure_gives_up_with_the_original_error_when_it_never_works(
    qdrant, embedder, quick_retries
):
    client = NotReady(qdrant, failures=None)
    with pytest.raises(UnexpectedResponse) as error:
        ChunkIndex(client, embedder, "retry2").ensure()  # type: ignore[arg-type]
    assert error.value.status_code == 500
    assert client.calls > 2


def test_ensure_does_not_retry_errors_that_are_not_5xx(qdrant, embedder, quick_retries):
    client = NotReady(qdrant, failures=None, status=400)
    with pytest.raises(UnexpectedResponse):
        ChunkIndex(client, embedder, "retry3").ensure()  # type: ignore[arg-type]
    assert client.calls == 1


class PayloadIndexNotReady:
    """The real client, except that the first ``failures`` payload index calls fail."""

    def __init__(self, real: QdrantClient, failures: int) -> None:
        self._real = real
        self._failures = failures
        self.calls = 0

    def create_payload_index(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        if self.calls <= self._failures:
            raise UnexpectedResponse(503, "Unavailable", b"not ready", Headers())
        return self._real.create_payload_index(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


def test_creating_a_payload_index_is_tried_again_too(qdrant, embedder, quick_retries):
    client = PayloadIndexNotReady(qdrant, failures=2)
    index = ChunkIndex(client, embedder, "retry4")  # type: ignore[arg-type]
    index.ensure()
    assert client.calls == 2 + 3  # two failures, then three indexes made
    assert set(qdrant.get_collection(index.collection).payload_schema) == {
        "user_id",
        "document_id",
        "keyword_text",
    }
