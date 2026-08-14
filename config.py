"""Runtime configuration for the TechHub multi-agent support system."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

load_dotenv()

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

# Qwen is accessed through an OpenAI-compatible endpoint.
DEFAULT_MODEL = os.getenv("MODEL", "openai:qwen-plus")

# ============================================================================
# EMBEDDING CONFIGURATION
# ============================================================================

# Embedding provider for the Qdrant document collection.
# Options: "huggingface" (default, local model) or "openai" (requires OPENAI_API_KEY).
DEFAULT_EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "huggingface")

# RAG retrieval settings
DEFAULT_VECTOR_RETRIEVAL_K = int(os.getenv("VECTOR_RETRIEVAL_K", "32"))
DEFAULT_RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "4"))
DEFAULT_RERANK_MODEL = os.getenv(
    "RERANK_MODEL",
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
)
DEFAULT_RERANK_SCORE_WEIGHT = float(os.getenv("RERANK_SCORE_WEIGHT", "1.0"))
DEFAULT_LEXICAL_BOOST_WEIGHT = float(os.getenv("LEXICAL_BOOST_WEIGHT", "1.0"))

# ============================================================================
# RUNTIME CONFIGURATION
# ============================================================================


@dataclass
class Context:
    """Runtime configuration exposed to LangGraph/LangSmith."""

    model: Literal[
        "openai:qwen-plus",
        "openai:qwen-turbo",
        "openai:qwen-max",
    ] = DEFAULT_MODEL


# ============================================================================
# DATA PATHS CONFIGURATION
# ============================================================================

# Determine the base path (works in both local dev and LangGraph deployments).
if Path("/deps/techhub-agent").exists():
    BASE_PATH = Path("/deps/techhub-agent")
else:
    # Running locally
    BASE_PATH = Path(__file__).parent

DEFAULT_DB_PATH = BASE_PATH / "data" / "structured" / "techhub.db"
DEFAULT_DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"sqlite:///{DEFAULT_DB_PATH.as_posix()}",
)
DEFAULT_SQL_AGENT_DATABASE_URL = os.getenv(
    "SQL_AGENT_DATABASE_URL",
    DEFAULT_DATABASE_URL,
)
DEFAULT_DB_CONNECT_TIMEOUT_SECONDS = int(
    os.getenv("DB_CONNECT_TIMEOUT_SECONDS", "10")
)
DEFAULT_SQL_MAX_ROWS = int(os.getenv("SQL_MAX_ROWS", "100"))
DEFAULT_SQL_MAX_RESULT_CHARS = int(os.getenv("SQL_MAX_RESULT_CHARS", "12000"))
# ============================================================================
# DEPLOYMENT CONFIGURATION
# ============================================================================

# LangGraph deployment URL (optional).
DEFAULT_DEPLOYMENT_URL = os.getenv("LANGGRAPH_DEPLOYMENT_URL")

# ============================================================================
# SESSION MEMORY CONFIGURATION
# ============================================================================

# Short-term Agent session memory is stored in Redis, keyed by
# customer_id + session_id. This is separate from LangGraph checkpoint state.
DEFAULT_REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
DEFAULT_SESSION_MEMORY_WINDOW = int(os.getenv("SESSION_MEMORY_WINDOW", "8"))
DEFAULT_SESSION_MEMORY_MAX_TOKENS = int(
    os.getenv("SESSION_MEMORY_MAX_TOKENS", "2000")
)
DEFAULT_SESSION_MEMORY_TTL_SECONDS = int(
    os.getenv("SESSION_MEMORY_TTL_SECONDS", "86400")
)
DEFAULT_SESSION_MEMORY_SUMMARY_TRIGGER = int(
    os.getenv("SESSION_MEMORY_SUMMARY_TRIGGER", "8")
)
DEFAULT_SESSION_MEMORY_SUMMARY_KEEP_RECENT = int(
    os.getenv("SESSION_MEMORY_SUMMARY_KEEP_RECENT", "4")
)

# Durable customer memory is stored and semantically retrieved from Qdrant.
# QDRANT_URL targets a standalone/cloud service. Without it, Qdrant uses the
# local on-disk path so the project remains runnable without another service.
DEFAULT_QDRANT_URL = os.getenv("QDRANT_URL", "").strip()
DEFAULT_QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "").strip() or None
_configured_qdrant_path = Path(os.getenv("QDRANT_PATH", "data/qdrant"))
DEFAULT_QDRANT_PATH = (
    _configured_qdrant_path
    if _configured_qdrant_path.is_absolute()
    else BASE_PATH / _configured_qdrant_path
)
DEFAULT_QDRANT_COLLECTION = os.getenv(
    "QDRANT_COLLECTION", "techhub_customer_memories_multilingual_v1"
)
DEFAULT_QDRANT_DOCUMENT_COLLECTION = os.getenv(
    "QDRANT_DOCUMENT_COLLECTION",
    f"techhub_documents_{DEFAULT_EMBEDDING_PROVIDER}_v1",
)
DEFAULT_QDRANT_TIMEOUT_SECONDS = int(os.getenv("QDRANT_TIMEOUT_SECONDS", "10"))
DEFAULT_LONG_TERM_MEMORY_EMBEDDING_MODEL = os.getenv(
    "LONG_TERM_MEMORY_EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
DEFAULT_LONG_TERM_MEMORY_MAX_ITEMS = int(
    os.getenv("LONG_TERM_MEMORY_MAX_ITEMS", "20")
)
DEFAULT_LONG_TERM_MEMORY_MAX_CHARS = int(
    os.getenv("LONG_TERM_MEMORY_MAX_CHARS", "4000")
)
DEFAULT_LONG_TERM_MEMORY_RETRIEVAL_K = int(
    os.getenv("LONG_TERM_MEMORY_RETRIEVAL_K", "5")
)
DEFAULT_LONG_TERM_MEMORY_CANDIDATE_K = int(
    os.getenv("LONG_TERM_MEMORY_CANDIDATE_K", "20")
)
DEFAULT_LONG_TERM_MEMORY_SCORE_THRESHOLD = float(
    os.getenv("LONG_TERM_MEMORY_SCORE_THRESHOLD", "0.30")
)
DEFAULT_LONG_TERM_MEMORY_SEMANTIC_WEIGHT = float(
    os.getenv("LONG_TERM_MEMORY_SEMANTIC_WEIGHT", "0.80")
)
DEFAULT_LONG_TERM_MEMORY_RECENCY_WEIGHT = float(
    os.getenv("LONG_TERM_MEMORY_RECENCY_WEIGHT", "0.20")
)
DEFAULT_LONG_TERM_MEMORY_HALF_LIFE_DAYS = float(
    os.getenv("LONG_TERM_MEMORY_HALF_LIFE_DAYS", "30")
)
DEFAULT_LONG_TERM_MEMORY_ENABLED = os.getenv(
    "LONG_TERM_MEMORY_ENABLED", "true"
).lower() in {"1", "true", "yes", "on"}
