"""The one place the Qdrant client is made, for the app and for the tests."""

import httpx
from qdrant_client import QdrantClient


def make_qdrant_client(url: str, timeout: int = 10) -> QdrantClient:
    """A client that can be shared between threads.

    For ``localhost`` and ``127.0.0.1`` qdrant-client turns connection reuse off. Then httpcore
    may close a connection that another thread was just given (WinError 10038 on Windows), and
    every call uses up one network port for about two minutes. Allowing reuse again fixes both.
    """
    return QdrantClient(
        url=url,
        timeout=timeout,
        check_compatibility=False,
        # Qdrant closes a connection that was idle for 5 s, and httpx would keep it for 5 s too: a
        # request right then can fail with "Server disconnected". Keeping them 2 s avoids that.
        limits=httpx.Limits(
            max_connections=None, max_keepalive_connections=None, keepalive_expiry=2.0
        ),
    )
