"""Permanent Redis-backed user preferences for verified customers."""

from __future__ import annotations

from datetime import UTC, datetime
import json
import logging
import re
from typing import TypedDict
from uuid import uuid4

from redis.exceptions import RedisError

from tools.memory import get_memory_client


logger = logging.getLogger(__name__)
MAX_PREFERENCE_CHARS = 1000
SENSITIVE_PATTERNS = (
    re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE),
    re.compile(r"\b(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b"),
    re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
)


class UserPreference(TypedDict):
    preference_id: str
    subject: str
    content: str
    recorded_at: str
    source_session_id: str


def preference_key(customer_id: str) -> str:
    """Build the permanent Redis key for one customer's explicit preferences."""
    return f"agent:profile:{customer_id}:preferences"


def create_user_preference(
    *,
    subject: str,
    content: str,
    session_id: str,
    recorded_at: str | None = None,
    preference_id: str | None = None,
) -> UserPreference | None:
    """Validate and create one timestamped preference record."""
    clean_subject = " ".join(str(subject).strip().split())[:128]
    clean_content = " ".join(str(content).strip().split())[:MAX_PREFERENCE_CHARS]
    if not clean_subject or not clean_content:
        return None
    if any(
        pattern.search(f"{clean_subject} {clean_content}")
        for pattern in SENSITIVE_PATTERNS
    ):
        return None
    return {
        "preference_id": preference_id or str(uuid4()),
        "subject": clean_subject,
        "content": clean_content,
        "recorded_at": recorded_at or datetime.now(UTC).isoformat(),
        "source_session_id": str(session_id),
    }


def load_user_preferences(*, customer_id: str) -> list[UserPreference]:
    """Load every explicit preference for a customer from Redis."""
    if not customer_id:
        return []
    try:
        raw_value = get_memory_client().get(preference_key(customer_id))
    except RedisError as exc:
        logger.warning("Redis preference read failed for customer=%s: %s", customer_id, exc)
        return []
    if not raw_value:
        return []
    try:
        values = json.loads(raw_value)
    except (TypeError, json.JSONDecodeError):
        return []
    if not isinstance(values, list):
        return []

    preferences = []
    for value in values:
        if not isinstance(value, dict):
            continue
        preference = create_user_preference(
            subject=value.get("subject", ""),
            content=value.get("content", ""),
            session_id=value.get("source_session_id", ""),
            recorded_at=value.get("recorded_at") or None,
            preference_id=value.get("preference_id") or None,
        )
        if preference:
            preferences.append(preference)
    return sorted(preferences, key=lambda item: item["recorded_at"])


def save_user_preferences(
    *,
    customer_id: str,
    preferences: list[UserPreference],
) -> bool:
    """Atomically replace a customer's preference profile without setting a TTL."""
    if not customer_id:
        return False
    valid_preferences = []
    seen_ids = set()
    for value in preferences:
        preference = create_user_preference(
            subject=value.get("subject", ""),
            content=value.get("content", ""),
            session_id=value.get("source_session_id", ""),
            recorded_at=value.get("recorded_at") or None,
            preference_id=value.get("preference_id") or None,
        )
        if preference and preference["preference_id"] not in seen_ids:
            seen_ids.add(preference["preference_id"])
            valid_preferences.append(preference)
    try:
        client = get_memory_client()
        key = preference_key(customer_id)
        if valid_preferences:
            client.set(key, json.dumps(valid_preferences, ensure_ascii=False))
            client.persist(key)
        else:
            client.delete(key)
        return True
    except RedisError as exc:
        logger.warning("Redis preference write failed for customer=%s: %s", customer_id, exc)
        return False


def load_user_preference_context(*, customer_id: str) -> str:
    """Render all current preferences for direct prompt injection."""
    preferences = load_user_preferences(customer_id=customer_id)
    if not preferences:
        return ""
    lines = ["Permanent Redis user preferences (load all; newest conflicts already won):"]
    for preference in preferences:
        lines.append(
            f"- [{preference['recorded_at']}] {preference['subject']}: "
            f"{preference['content']}"
        )
    return "\n".join(lines)
