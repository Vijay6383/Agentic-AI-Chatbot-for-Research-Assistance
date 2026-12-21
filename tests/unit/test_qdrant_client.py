import httpx

from research_assistant.search import qdrant as qdrant_module


def test_the_client_keeps_connections_open_for_reuse(monkeypatch):
    made: dict[str, object] = {}

    class Recorder:
        def __init__(self, **kwargs: object) -> None:
            made.update(kwargs)

    monkeypatch.setattr(qdrant_module, "QdrantClient", Recorder)
    qdrant_module.make_qdrant_client("http://127.0.0.1:6333")
    limits = made["limits"]
    assert isinstance(limits, httpx.Limits)
    assert limits.max_keepalive_connections is None and limits.max_connections is None
    assert made["url"] == "http://127.0.0.1:6333" and made["timeout"] == 10


def test_idle_connections_are_dropped_before_qdrant_closes_them(monkeypatch):
    """Qdrant closes a connection after 5 idle seconds; one kept that long fails the next call."""
    made: dict[str, object] = {}
    monkeypatch.setattr(
        qdrant_module, "QdrantClient", lambda **kwargs: made.update(kwargs) or object()
    )
    qdrant_module.make_qdrant_client("http://127.0.0.1:6333")
    limits = made["limits"]
    assert isinstance(limits, httpx.Limits) and limits.keepalive_expiry == 2.0
