"""Qdrant-backed semantic long-term memory for verified customers."""

from __future__ import annotations

from datetime import UTC, datetime
from functools import lru_cache
import logging
import math
import re
from typing import TypedDict
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import models

from config import (
    DEFAULT_EMBEDDING_PROVIDER,
    DEFAULT_LONG_TERM_MEMORY_MAX_CHARS,
    DEFAULT_LONG_TERM_MEMORY_EMBEDDING_MODEL,
    DEFAULT_LONG_TERM_MEMORY_CANDIDATE_K,
    DEFAULT_LONG_TERM_MEMORY_HALF_LIFE_DAYS,
    DEFAULT_LONG_TERM_MEMORY_MAX_ITEMS,
    DEFAULT_LONG_TERM_MEMORY_RECENCY_WEIGHT,
    DEFAULT_LONG_TERM_MEMORY_RETRIEVAL_K,
    DEFAULT_LONG_TERM_MEMORY_SCORE_THRESHOLD,
    DEFAULT_LONG_TERM_MEMORY_SEMANTIC_WEIGHT,
    DEFAULT_QDRANT_COLLECTION,
    DEFAULT_QDRANT_URL,
)
from tools.memory import content_to_text
from tools.qdrant_store import get_qdrant_client


logger = logging.getLogger(__name__)
ALLOWED_MEMORY_TYPES = {"consultation_summary"}
SENSITIVE_PATTERNS = (
    re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE),
    re.compile(r"\b(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b"),
    re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
)


class LongTermMemory(TypedDict):
    memory_type: str
    subject: str
    content: str


@lru_cache(maxsize=1)
def get_long_term_memory_embeddings():
    """Load a multilingual model so memories work across query languages."""
    from data.data_generation.build_vectorstore import get_embeddings
    from langchain_huggingface import HuggingFaceEmbeddings

    if DEFAULT_EMBEDDING_PROVIDER == "openai":
        return get_embeddings(DEFAULT_EMBEDDING_PROVIDER)
    return HuggingFaceEmbeddings(model_name=DEFAULT_LONG_TERM_MEMORY_EMBEDDING_MODEL)


def _embedding_dimension() -> int:
    return len(get_long_term_memory_embeddings().embed_query("memory dimension probe"))


@lru_cache(maxsize=1)
def ensure_long_term_memory_collection() -> None:
    """Create the Qdrant collection and customer filter index when needed."""
    client = get_qdrant_client()
    dimension = _embedding_dimension()
    if client.collection_exists(DEFAULT_QDRANT_COLLECTION):
        collection = client.get_collection(DEFAULT_QDRANT_COLLECTION)
        vector_config = collection.config.params.vectors
        existing_size = getattr(vector_config, "size", None)
        if existing_size is not None and existing_size != dimension:
            raise RuntimeError(
                "Qdrant long-term memory vector size does not match the configured "
                "embedding model. Recreate the collection after changing providers."
            )
        return

    client.create_collection(
        collection_name=DEFAULT_QDRANT_COLLECTION,
        vectors_config=models.VectorParams(
            size=dimension,
            distance=models.Distance.COSINE,
        ),
        on_disk_payload=True,
    )
    if DEFAULT_QDRANT_URL:
        for field_name in ("customer_id", "memory_type", "subject"):
            client.create_payload_index(
                collection_name=DEFAULT_QDRANT_COLLECTION,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True,
            )


def check_long_term_memory_store() -> bool:
    """Return True when Qdrant is reachable and the collection can be prepared."""
    try:
        ensure_long_term_memory_collection()
        return True
    except Exception:
        return False


def _customer_filter(
    customer_id: str,
    *,
    memory_types: tuple[str, ...] | None = None,
) -> models.Filter:
    must_conditions = [
        models.FieldCondition(
            key="customer_id",
            match=models.MatchValue(value=customer_id),
        )
    ]
    if memory_types:
        must_conditions.append(
            models.FieldCondition(
                key="memory_type",
                match=models.MatchAny(any=list(memory_types)),
            )
        )
    return models.Filter(
        must=must_conditions
    )


def _point_id(customer_id: str, memory_type: str, subject: str) -> str:
    """Build a stable ID so the same user/type/subject is updated in place."""
    key = f"techhub-memory:{customer_id}:{memory_type}:{subject.casefold()}"
    return str(uuid5(NAMESPACE_URL, key))


def episodic_chunk_subject(
    session_id: str,
    archived_items: list[dict],
) -> str:
    """Return an idempotent subject for one independently retrievable archive chunk."""
    fingerprint_parts = [session_id]
    for item in archived_items:
        fingerprint_parts.extend(
            (
                str(item.get("created_at", "unknown")),
                content_to_text(item.get("user_message", "")),
                content_to_text(item.get("agent_response", "")),
            )
        )
    fingerprint_source = "\n".join(fingerprint_parts)
    fingerprint = uuid5(NAMESPACE_URL, fingerprint_source).hex[:16]
    return f"episodic-chunk:{session_id}:{fingerprint}"[:128]


def _embedding_text(memory_type: str, subject: str, content: str) -> str:
    return f"{memory_type.replace('_', ' ')} | {subject}\n{content}"


def _parse_timestamp(value: object, *, fallback: datetime) -> datetime:
    if not value:
        return fallback
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return fallback
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def recency_score(
    timestamp: object,
    *,
    now: datetime | None = None,
    half_life_days: float = DEFAULT_LONG_TERM_MEMORY_HALF_LIFE_DAYS,
) -> float:
    """Return an exponential time-decay score in [0, 1]."""
    reference_time = now or datetime.now(UTC)
    memory_time = _parse_timestamp(timestamp, fallback=reference_time)
    age_days = max(0.0, (reference_time - memory_time).total_seconds() / 86400)
    safe_half_life = max(float(half_life_days), 1e-6)
    return math.exp(-math.log(2) * age_days / safe_half_life)


def combined_memory_score(
    semantic_score: float,
    timestamp: object,
    *,
    now: datetime | None = None,
    semantic_weight: float = DEFAULT_LONG_TERM_MEMORY_SEMANTIC_WEIGHT,
    recency_weight: float = DEFAULT_LONG_TERM_MEMORY_RECENCY_WEIGHT,
    half_life_days: float = DEFAULT_LONG_TERM_MEMORY_HALF_LIFE_DAYS,
) -> tuple[float, float, float]:
    """Blend normalized cosine relevance with exponential time decay."""
    semantic_weight = max(0.0, semantic_weight)
    recency_weight = max(0.0, recency_weight)
    weight_total = semantic_weight + recency_weight
    if weight_total <= 0:
        semantic_weight, recency_weight, weight_total = 1.0, 0.0, 1.0
    semantic_component = max(0.0, min(1.0, float(semantic_score)))
    time_component = recency_score(
        timestamp,
        now=now,
        half_life_days=half_life_days,
    )
    final_score = (
        semantic_weight * semantic_component + recency_weight * time_component
    ) / weight_total
    return final_score, semantic_component, time_component


def save_long_term_memories(
    *,
    customer_id: str,
    session_id: str,
    memories: list[LongTermMemory],
) -> int:
    """Embed and upsert stable, non-sensitive customer facts into Qdrant."""
    if not customer_id or not memories:
        return 0

    valid_memories: list[tuple[str, str, str, str]] = []
    for memory in memories[:DEFAULT_LONG_TERM_MEMORY_MAX_ITEMS]:
        memory_type = str(memory.get("memory_type", "")).strip().lower()
        subject = str(memory.get("subject", "")).strip()[:128]
        content = str(memory.get("content", "")).strip()[
            :DEFAULT_LONG_TERM_MEMORY_MAX_CHARS
        ]
        if memory_type not in ALLOWED_MEMORY_TYPES or not subject or not content:
            continue
        if any(pattern.search(f"{subject} {content}") for pattern in SENSITIVE_PATTERNS):
            continue
        point_id = _point_id(customer_id, memory_type, subject)
        valid_memories.append((point_id, memory_type, subject, content))

    if not valid_memories:
        return 0

    ensure_long_term_memory_collection()
    client = get_qdrant_client()
    point_ids = [value[0] for value in valid_memories]
    existing = {
        str(record.id): record.payload or {}
        for record in client.retrieve(
            collection_name=DEFAULT_QDRANT_COLLECTION,
            ids=point_ids,
            with_payload=True,
            with_vectors=False,
        )
    }
    vectors = get_long_term_memory_embeddings().embed_documents(
        [
            _embedding_text(memory_type, subject, content)
            for _, memory_type, subject, content in valid_memories
        ]
    )
    now = datetime.now(UTC).isoformat()
    points = []
    for (point_id, memory_type, subject, content), vector in zip(
        valid_memories, vectors, strict=True
    ):
        previous_payload = existing.get(point_id, {})
        points.append(
            models.PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "customer_id": customer_id,
                    "memory_type": memory_type,
                    "subject": subject,
                    "content": content,
                    "source_session_id": session_id,
                    "created_at": previous_payload.get("created_at", now),
                    "updated_at": now,
                },
            )
        )

    client.upsert(
        collection_name=DEFAULT_QDRANT_COLLECTION,
        points=points,
        wait=True,
    )
    return len(points)


def load_long_term_memory(
    *,
    customer_id: str,
    query: object,
    limit: int = DEFAULT_LONG_TERM_MEMORY_RETRIEVAL_K,
) -> str:
    """Semantically retrieve relevant durable memories for one customer."""
    query_text = content_to_text(query).strip()
    if not customer_id or not query_text:
        return ""
    try:
        ensure_long_term_memory_collection()
        result = get_qdrant_client().query_points(
            collection_name=DEFAULT_QDRANT_COLLECTION,
            query=get_long_term_memory_embeddings().embed_query(query_text),
            query_filter=_customer_filter(
                customer_id,
                memory_types=("consultation_summary",),
            ),
            limit=min(
                max(limit, DEFAULT_LONG_TERM_MEMORY_CANDIDATE_K),
                DEFAULT_LONG_TERM_MEMORY_MAX_ITEMS,
            ),
            with_payload=True,
            with_vectors=False,
            score_threshold=DEFAULT_LONG_TERM_MEMORY_SCORE_THRESHOLD,
        )
    except Exception as exc:
        logger.warning("Qdrant long-term memory retrieval skipped: %s", exc)
        return ""

    if not result.points:
        return ""

    now = datetime.now(UTC)
    reranked = []
    for point in result.points:
        payload = point.payload or {}
        timestamp = payload.get("memory_at") or payload.get("updated_at")
        final_score, semantic_score, time_score = combined_memory_score(
            point.score,
            timestamp,
            now=now,
        )
        reranked.append((final_score, semantic_score, time_score, point))
    reranked.sort(key=lambda item: item[0], reverse=True)

    lines = [
        "Relevant durable customer memory "
        "(semantic relevance plus recency-decay retrieval):"
    ]
    for _final_score, _semantic_score, _time_score, point in reranked[:limit]:
        payload = point.payload or {}
        memory_at = payload.get("memory_at") or payload.get("updated_at", "")
        lines.append(
            f"- [{payload.get('memory_type', '')} at {memory_at}] "
            f"{payload.get('subject', '')}: {payload.get('content', '')}"
        )
    return "\n".join(lines)


def delete_customer_memory_types(
    customer_id: str,
    memory_types: tuple[str, ...],
) -> int:
    """Delete selected Qdrant memory types for one customer."""
    if not customer_id or not memory_types:
        return 0
    ensure_long_term_memory_collection()
    client = get_qdrant_client()
    memory_filter = _customer_filter(customer_id, memory_types=memory_types)
    count = client.count(
        collection_name=DEFAULT_QDRANT_COLLECTION,
        count_filter=memory_filter,
        exact=True,
    ).count
    if count:
        client.delete(
            collection_name=DEFAULT_QDRANT_COLLECTION,
            points_selector=models.FilterSelector(filter=memory_filter),
            wait=True,
        )
    return int(count)


def save_episodic_memory_chunk(
    *,
    customer_id: str,
    session_id: str,
    archived_items: list[dict],
    summary: str,
) -> bool:
    """Store one immutable-style archive summary as an independent vector chunk."""
    if not customer_id or not session_id or not archived_items or not summary.strip():
        return False
    subject = episodic_chunk_subject(session_id, archived_items)
    point_id = _point_id(customer_id, "consultation_summary", subject)
    memory_at = str(
        archived_items[-1].get("created_at") or datetime.now(UTC).isoformat()
    )
    now = datetime.now(UTC).isoformat()
    try:
        ensure_long_term_memory_collection()
        vector = get_long_term_memory_embeddings().embed_query(
            _embedding_text("consultation_summary", subject, summary.strip())
        )
        get_qdrant_client().upsert(
            collection_name=DEFAULT_QDRANT_COLLECTION,
            points=[
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "customer_id": customer_id,
                        "memory_type": "consultation_summary",
                        "subject": subject,
                        "content": summary.strip()[:DEFAULT_LONG_TERM_MEMORY_MAX_CHARS],
                        "source_session_id": session_id,
                        "turn_count": len(archived_items),
                        "chunk_start_at": str(
                            archived_items[0].get("created_at", memory_at)
                        ),
                        "chunk_end_at": memory_at,
                        "memory_at": memory_at,
                        "created_at": now,
                        "updated_at": now,
                    },
                )
            ],
            wait=True,
        )
    except Exception as exc:
        logger.warning("Qdrant episodic memory archive skipped: %s", exc)
        return False
    return True


def delete_customer_memories(customer_id: str) -> int:
    """Delete all Qdrant memories for one customer and return the prior count."""
    if not customer_id:
        return 0
    ensure_long_term_memory_collection()
    client = get_qdrant_client()
    customer_filter = _customer_filter(customer_id)
    count = client.count(
        collection_name=DEFAULT_QDRANT_COLLECTION,
        count_filter=customer_filter,
        exact=True,
    ).count
    if count:
        client.delete(
            collection_name=DEFAULT_QDRANT_COLLECTION,
            points_selector=models.FilterSelector(filter=customer_filter),
            wait=True,
        )
    return int(count)
