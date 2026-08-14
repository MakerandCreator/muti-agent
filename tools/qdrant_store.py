"""Shared Qdrant client for document retrieval and long-term memory."""

import atexit

from qdrant_client import QdrantClient

from config import (
    DEFAULT_QDRANT_API_KEY,
    DEFAULT_QDRANT_PATH,
    DEFAULT_QDRANT_TIMEOUT_SECONDS,
    DEFAULT_QDRANT_URL,
)


_client: QdrantClient | None = None


def get_qdrant_client() -> QdrantClient:
    """Create one shared remote or embedded persistent Qdrant client."""
    global _client
    if _client is not None:
        return _client

    if DEFAULT_QDRANT_URL:
        _client = QdrantClient(
            url=DEFAULT_QDRANT_URL,
            api_key=DEFAULT_QDRANT_API_KEY,
            timeout=DEFAULT_QDRANT_TIMEOUT_SECONDS,
        )
    else:
        DEFAULT_QDRANT_PATH.mkdir(parents=True, exist_ok=True)
        _client = QdrantClient(
            path=str(DEFAULT_QDRANT_PATH),
            force_disable_check_same_thread=True,
        )
    return _client


def close_qdrant_client() -> None:
    """Close the shared client before Python tears down import state."""
    global _client
    if _client is not None:
        _client.close()
        _client = None


atexit.register(close_qdrant_client)
