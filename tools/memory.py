"""Redis-backed short-term session memory for customer support agents.

LangGraph checkpointers keep graph execution state. This module stores a
separate short-term conversation window in Redis, keyed by customer_id and
session_id, so the supervisor can recover recent context without persisting
every message forever.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from typing import Callable

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.messages.utils import count_tokens_approximately
from redis import Redis
from redis.exceptions import RedisError

from config import (
    DEFAULT_REDIS_URL,
    DEFAULT_SESSION_MEMORY_MAX_TOKENS,
    DEFAULT_SESSION_MEMORY_SUMMARY_KEEP_RECENT,
    DEFAULT_SESSION_MEMORY_SUMMARY_TRIGGER,
    DEFAULT_SESSION_MEMORY_TTL_SECONDS,
    DEFAULT_SESSION_MEMORY_WINDOW,
)


MAX_MEMORY_CHARS = 4000
logger = logging.getLogger(__name__)
MemoryArchiveCallback = Callable[[list[dict]], bool]


def content_to_text(content: object) -> str:
    """Normalize LangChain string or structured text-block content."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        return "\n".join(
            value for item in content if (value := content_to_text(item))
        )
    if isinstance(content, dict):
        for key in ("text", "content", "value"):
            if key in content:
                return content_to_text(content[key])
        return ""
    return str(content)


@lru_cache(maxsize=1)
def get_memory_client() -> Redis:
    """Create a cached Redis client for session memory."""
    # RESP2 keeps the client compatible with Redis 5 while remaining supported
    # by newer Redis releases. Redis 5 does not implement the RESP3 HELLO command.
    return Redis.from_url(
        DEFAULT_REDIS_URL,
        decode_responses=True,
        protocol=2,
    )


def memory_key(customer_id: str, session_id: str) -> str:
    """Build the Redis key for one customer's session memory."""
    return f"agent:session:{customer_id}:{session_id}:messages"


def session_index_key(customer_id: str) -> str:
    """Build the Redis sorted-set key that indexes a customer's sessions."""
    return f"agent:session:{customer_id}:index"


def _created_at_score(value: object) -> float:
    """Convert a stored ISO timestamp to a sortable Redis score."""
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return 0.0


def _touch_session_index(client: Redis, customer_id: str, session_id: str) -> None:
    """Record the latest activity time for a customer session."""
    index_key = session_index_key(customer_id)
    now = datetime.now(UTC)
    cutoff = (now - timedelta(seconds=DEFAULT_SESSION_MEMORY_TTL_SECONDS)).timestamp()
    try:
        client.zadd(index_key, {session_id: now.timestamp()})
        client.zremrangebyscore(index_key, "-inf", cutoff)
        client.expire(index_key, DEFAULT_SESSION_MEMORY_TTL_SECONDS)
    except (AttributeError, RedisError) as exc:
        # Session data remains usable even if the optional cross-session index
        # cannot be updated.
        logger.warning(
            "Redis session index update failed for customer=%s session=%s: %s",
            customer_id,
            session_id,
            exc,
        )


def _backfill_session_index(client: Redis, customer_id: str) -> list[str]:
    """Discover legacy session keys created before the sorted-set index existed."""
    prefix = f"agent:session:{customer_id}:"
    suffix = ":messages"
    sessions: dict[str, float] = {}
    try:
        for key in client.scan_iter(match=f"{prefix}*{suffix}", count=100):
            key_text = content_to_text(key)
            if not key_text.startswith(prefix) or not key_text.endswith(suffix):
                continue
            session_id = key_text[len(prefix) : -len(suffix)]
            if not session_id:
                continue
            latest = client.lindex(key_text, -1)
            score = 0.0
            if latest:
                try:
                    score = _created_at_score(json.loads(latest).get("created_at"))
                except (json.JSONDecodeError, AttributeError):
                    pass
            sessions[session_id] = score
        if sessions:
            index_key = session_index_key(customer_id)
            client.zadd(index_key, sessions)
            client.expire(index_key, DEFAULT_SESSION_MEMORY_TTL_SECONDS)
    except (AttributeError, RedisError):
        return []
    return [
        session_id
        for session_id, _score in sorted(
            sessions.items(), key=lambda item: item[1], reverse=True
        )
    ]


def check_memory_store() -> bool:
    """Return True when Redis is reachable."""
    try:
        return bool(get_memory_client().ping())
    except RedisError:
        return False


def _memory_token_count(item: dict) -> int:
    """Estimate the prompt tokens contributed by one saved exchange."""
    return count_tokens_approximately(
        [
            HumanMessage(content=content_to_text(item.get("user_message", ""))),
            AIMessage(content=content_to_text(item.get("agent_response", ""))),
        ]
    )


def trim_memory_items(
    items: list[dict],
    *,
    max_turns: int = DEFAULT_SESSION_MEMORY_WINDOW,
    max_tokens: int = DEFAULT_SESSION_MEMORY_MAX_TOKENS,
) -> list[dict]:
    """Keep the newest complete exchanges within turn and token budgets."""
    kept: list[dict] = []
    total_tokens = 0
    for item in reversed(items[-max_turns:]):
        item_tokens = int(item.get("token_count") or _memory_token_count(item))
        if kept and total_tokens + item_tokens > max_tokens:
            break
        if not kept and item_tokens > max_tokens:
            # Keep a bounded part of the newest exchange so context is never empty.
            item = {
                **item,
                "user_message": str(item.get("user_message", ""))[: max_tokens * 2],
                "agent_response": str(item.get("agent_response", ""))[: max_tokens * 2],
            }
            item_tokens = _memory_token_count(item)
        kept.append({**item, "token_count": item_tokens})
        total_tokens += item_tokens
    return list(reversed(kept))


def archive_count_for_limits(
    items: list[dict],
    *,
    summary_trigger: int,
    keep_recent: int,
    max_tokens: int = DEFAULT_SESSION_MEMORY_MAX_TOKENS,
) -> int:
    """Choose the oldest turns to archive before turn or token trimming occurs."""
    archive_count = max(0, len(items) - keep_recent) if len(items) >= summary_trigger else 0
    remaining_tokens = sum(
        int(item.get("token_count") or _memory_token_count(item))
        for item in items[archive_count:]
    )
    while remaining_tokens > max_tokens and archive_count < len(items) - 1:
        removed = items[archive_count]
        remaining_tokens -= int(
            removed.get("token_count") or _memory_token_count(removed)
        )
        archive_count += 1
    return archive_count


def save_conversation_memory(
    *,
    customer_id: str,
    session_id: str,
    user_message: object,
    agent_response: object,
    archive_callback: MemoryArchiveCallback | None = None,
) -> bool:
    """Save one exchange, progressively archiving older turns when configured."""
    user_text = content_to_text(user_message).strip()
    response_text = content_to_text(agent_response).strip()
    if not customer_id or not session_id or not user_message or not agent_response:
        return False
    if not user_text or not response_text:
        return False

    item = {
        "user_message": user_text[:MAX_MEMORY_CHARS],
        "agent_response": response_text[:MAX_MEMORY_CHARS],
        "created_at": datetime.now(UTC).isoformat(),
    }
    item["token_count"] = _memory_token_count(item)

    key = memory_key(customer_id, session_id)
    try:
        client = get_memory_client()
        raw_items = client.lrange(key, 0, -1)
        items = []
        for raw_item in raw_items:
            try:
                items.append(json.loads(raw_item))
            except json.JSONDecodeError:
                continue
        candidate_items = [*items, item]
        summary_trigger = max(
            2,
            min(DEFAULT_SESSION_MEMORY_SUMMARY_TRIGGER, DEFAULT_SESSION_MEMORY_WINDOW),
        )
        keep_recent = max(
            1,
            min(DEFAULT_SESSION_MEMORY_SUMMARY_KEEP_RECENT, summary_trigger - 1),
        )
        archive_count = 0
        archived = False
        if archive_callback:
            archive_count = archive_count_for_limits(
                candidate_items,
                summary_trigger=summary_trigger,
                keep_recent=keep_recent,
            )
            archived_items = candidate_items[:archive_count]
            if archived_items:
                try:
                    archived = archive_callback(archived_items)
                except Exception as exc:
                    logger.warning(
                        "Progressive session-memory archive failed for key=%s: %s",
                        key,
                        exc,
                    )
                    archived = False
                if archived:
                    candidate_items = candidate_items[archive_count:]

        # Keep an overflow backlog in Redis when Qdrant is unavailable. Prompt
        # loading still applies the configured window/token limits, and a later
        # successful archive removes the backlog.
        items = (
            candidate_items
            if archive_count and not archived
            else trim_memory_items(candidate_items)
        )

        pipe = client.pipeline(transaction=True)
        pipe.delete(key)
        if items:
            pipe.rpush(
                key,
                *(json.dumps(value, ensure_ascii=False) for value in items),
            )
        pipe.expire(key, DEFAULT_SESSION_MEMORY_TTL_SECONDS)
        pipe.execute()
        _touch_session_index(client, customer_id, session_id)
        return True
    except RedisError as exc:
        # Memory should improve context, not break the customer support flow.
        logger.warning(
            "Redis short-term memory write failed for key=%s: %s",
            key,
            exc,
        )
        return False


def load_conversation_memory(
    *,
    customer_id: str,
    session_id: str,
    limit: int = DEFAULT_SESSION_MEMORY_WINDOW,
) -> str:
    """Load recent Redis session memory as prompt context."""
    if not customer_id or not session_id:
        return ""

    try:
        raw_items = get_memory_client().lrange(
            memory_key(customer_id, session_id),
            -limit,
            -1,
        )
    except RedisError:
        return ""

    items = []
    for raw_item in raw_items:
        try:
            items.append(json.loads(raw_item))
        except json.JSONDecodeError:
            continue

    items = trim_memory_items(items, max_turns=limit)
    if not items:
        return ""

    lines = ["Recent Redis session memory for this customer/session:"]
    for item in items:
        lines.append(f"- User: {item.get('user_message', '')}")
        lines.append(f"  Agent: {item.get('agent_response', '')}")
    return "\n".join(lines)


def load_recent_customer_conversation_memory(
    *,
    customer_id: str,
    current_session_id: str,
    exclude_user_message: object = "",
    limit: int = DEFAULT_SESSION_MEMORY_WINDOW,
) -> str:
    """Load the newest Redis exchanges across one verified customer's sessions."""
    if not customer_id:
        return ""

    try:
        client = get_memory_client()
        index_key = session_index_key(customer_id)
        session_ids = client.zrevrange(index_key, 0, -1)
        if not session_ids:
            session_ids = _backfill_session_index(client, customer_id)

        items: list[dict] = []
        stale_sessions: list[str] = []
        for session_id in session_ids:
            raw_items = client.lrange(
                memory_key(customer_id, content_to_text(session_id)),
                -limit,
                -1,
            )
            if not raw_items:
                stale_sessions.append(content_to_text(session_id))
                continue
            for raw_item in raw_items:
                try:
                    item = json.loads(raw_item)
                except json.JSONDecodeError:
                    continue
                item["session_id"] = content_to_text(session_id)
                items.append(item)

        if stale_sessions:
            client.zrem(index_key, *stale_sessions)
    except RedisError:
        return ""

    excluded_text = " ".join(content_to_text(exclude_user_message).split()).casefold()
    if excluded_text:
        items = [
            item
            for item in items
            if " ".join(content_to_text(item.get("user_message")).split()).casefold()
            != excluded_text
        ]
    items.sort(key=lambda item: _created_at_score(item.get("created_at")))
    items = trim_memory_items(items, max_turns=limit)
    if not items:
        return ""

    lines = [
        "Recent Redis conversation memory across sessions for this verified customer:"
    ]
    for item in items:
        session_label = (
            "current session"
            if item.get("session_id") == current_session_id
            else "previous session"
        )
        lines.append(f"- [{session_label}] User: {item.get('user_message', '')}")
        lines.append(f"  Agent: {item.get('agent_response', '')}")
    return "\n".join(lines)


def load_recent_customer_questions(
    *,
    customer_id: str,
    current_session_id: str,
    exclude_user_message: object = "",
    limit: int = DEFAULT_SESSION_MEMORY_WINDOW,
) -> list[str]:
    """Return recent user messages across one verified customer's Redis sessions."""
    if not customer_id:
        return []

    try:
        client = get_memory_client()
        index_key = session_index_key(customer_id)
        session_ids = client.zrevrange(index_key, 0, -1)
        if not session_ids:
            session_ids = _backfill_session_index(client, customer_id)

        items: list[dict] = []
        stale_sessions: list[str] = []
        for session_id in session_ids:
            session_text = content_to_text(session_id)
            raw_items = client.lrange(
                memory_key(customer_id, session_text),
                -limit,
                -1,
            )
            if not raw_items:
                stale_sessions.append(session_text)
                continue
            for raw_item in raw_items:
                try:
                    item = json.loads(raw_item)
                except json.JSONDecodeError:
                    continue
                item["session_id"] = session_text
                items.append(item)

        if stale_sessions:
            client.zrem(index_key, *stale_sessions)
    except RedisError:
        return []

    excluded_text = " ".join(content_to_text(exclude_user_message).split()).casefold()
    if excluded_text:
        items = [
            item
            for item in items
            if " ".join(content_to_text(item.get("user_message")).split()).casefold()
            != excluded_text
        ]
    items.sort(key=lambda item: _created_at_score(item.get("created_at")), reverse=True)

    questions: list[str] = []
    seen: set[str] = set()
    for item in items:
        question = content_to_text(item.get("user_message")).strip()
        normalized = " ".join(question.split()).casefold()
        if not question or normalized in seen:
            continue
        seen.add(normalized)
        questions.append(question)
        if len(questions) >= limit:
            break
    return questions
