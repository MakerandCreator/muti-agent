"""RAG tools for TechHub product documentation and policies.

The document agent uses a production-style retrieval pipeline:
1. Qdrant vector recall with HuggingFace/OpenAI embeddings.
2. Candidate de-duplication.
3. CrossEncoder reranking when available, with a deterministic score fallback.

Tools use response_format="content_and_artifact" to return both formatted
content for the LLM and raw Document objects for LangSmith tracing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.tools import tool
from qdrant_client import models

from config import (
    DEFAULT_EMBEDDING_PROVIDER,
    DEFAULT_LEXICAL_BOOST_WEIGHT,
    DEFAULT_QDRANT_DOCUMENT_COLLECTION,
    DEFAULT_RERANK_MODEL,
    DEFAULT_RERANK_SCORE_WEIGHT,
    DEFAULT_RERANK_TOP_K,
    DEFAULT_VECTOR_RETRIEVAL_K,
)
from tools.qdrant_store import get_qdrant_client


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")

POLICY_QUERY_EXPANSIONS = {
    "return": (
        {"return", "refund", "exchange", "opened", "unopened", "restocking"},
        "return eligibility windows condition requirements restocking fees refund process exchanges",
        {"return_policy.md", "support_faq.md"},
    ),
    "warranty": (
        {"warranty", "coverage", "defect", "claim", "applecare"},
        "warranty coverage exclusions extended protection claim process manufacturer support",
        {"warranty_guide.md", "return_policy.md"},
    ),
    "shipping": (
        {"shipping", "delivery", "tracking", "carrier", "address"},
        "shipping options processing tracking delivery destinations address problems contact support",
        {"shipping_guide.md", "support_faq.md"},
    ),
    "compatibility": (
        {"compatible", "compatibility", "adapter", "connect", "connection"},
        "product compatibility ports adapters connections setup",
        {"compatibility_guide.md"},
    ),
}

SUPPORT_FAQ_QUERY_GROUPS = {
    "orders": (
        {"order", "orders", "cancel", "cancellation"},
        "order tracking order changes and cancellation rules",
    ),
    "account": (
        {"account", "profile", "password", "security"},
        "account creation profile management password reset and account security",
    ),
    "payments": (
        {"payment", "payments", "price", "matching", "charge", "promo", "code", "codes"},
        "payment methods price matching charge timing and promotional codes",
    ),
    "contact": (
        {"contact", "channel", "channels", "phone", "email", "chat"},
        "customer support contact channels phone email and live chat",
    ),
    "returns": (
        {"return", "returns", "refund"},
        "returns refunds and wrong-item support",
    ),
}

PRODUCT_QUERY_ASPECTS = {
    "specifications": (
        {
            "spec",
            "specification",
            "specifications",
            "port",
            "ports",
            "material",
            "materials",
            "resolution",
            "display",
            "battery",
            "power",
        },
        "key specifications ports materials display battery and power limits",
    ),
    "compatibility": (
        {
            "compatible",
            "compatibility",
            "android",
            "windows",
            "macbook",
            "macos",
            "device",
            "devices",
            "monitor",
            "system",
        },
        "device operating system peripheral and display compatibility",
    ),
    "setup": (
        {
            "setup",
            "install",
            "installation",
            "pair",
            "pairing",
            "connect",
            "connection",
            "mounting",
            "configure",
        },
        "setup installation connection pairing and initial configuration",
    ),
    "usage": (
        {
            "control",
            "controls",
            "behavior",
            "capacity",
            "reusable",
            "included",
            "accessories",
            "difference",
            "limitations",
            "multi",
        },
        "daily use controls included accessories capacity and limitations",
    ),
    "warranty_return": (
        {
            "warranty",
            "return",
            "returns",
            "opened",
            "refund",
            "restocking",
        },
        "warranty coverage opened item returns refunds and restocking terms",
    ),
    "troubleshooting": (
        {
            "troubleshooting",
            "fix",
            "fixes",
            "issue",
            "issues",
            "problem",
            "problems",
            "working",
            "drain",
            "draining",
            "drops",
            "failed",
            "failure",
        },
        "troubleshooting failures connection problems power issues and fixes",
    ),
}


@dataclass
class Candidate:
    doc: Document
    vector_rank: int | None = None

    @property
    def vector_score(self) -> float:
        if self.vector_rank is not None:
            return 1.0 / (self.vector_rank + 1)
        return 0.0

    @property
    def fallback_score(self) -> float:
        return self.vector_score

    def lexical_boost(self, query: str) -> float:
        """Boost exact identifiers, headings, and content-term coverage."""
        query_tokens = [token for token in tokenize(query) if len(token) >= 2]
        query_terms = {token for token in query_tokens if len(token) >= 3}
        if not query_terms:
            return 0.0

        metadata_text = " ".join(
            str(value)
            for key, value in self.doc.metadata.items()
            if key in {"product_id", "product_name", "policy_name", "source"}
        ).lower()
        metadata_terms = set(tokenize(metadata_text))
        matched_terms = query_terms & metadata_terms

        boost = 3.0 * (len(matched_terms) / len(query_terms))
        content_text = self.doc.page_content[:1200].lower()
        content_terms = set(tokenize(content_text))
        boost += 2.0 * (len(query_terms & content_terms) / len(query_terms))
        for size in (3, 2):
            for index in range(0, len(query_tokens) - size + 1):
                phrase = " ".join(query_tokens[index : index + size])
                if phrase in metadata_text:
                    boost += 3.0
                if phrase in content_text:
                    boost += 1.0
        query_lower = query.lower()
        for value in (
            self.doc.metadata.get("product_id"),
            self.doc.metadata.get("product_name"),
            self.doc.metadata.get("policy_name"),
        ):
            if value and str(value).lower() in query_lower:
                boost += 2.0
        return boost


@dataclass(frozen=True)
class ProductEntity:
    """Searchable product identity backed by Qdrant payload metadata."""

    product_id: str
    product_name: str
    source_name: str
    aliases: tuple[str, ...]


def tokenize(text: str) -> list[str]:
    """Tokenize text for lexical metadata boosting."""
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


def normalize_product_entity(text: str) -> str:
    """Normalize product names while preserving model numbers and identifiers."""
    tokens = [token for token in tokenize(text) if token not in {"inch", "inches"}]
    return " ".join(tokens)


def product_aliases(product_id: str, product_name: str) -> tuple[str, ...]:
    """Generate conservative aliases from indexed product metadata."""
    aliases = {
        normalize_product_entity(product_id),
        normalize_product_entity(product_name),
    }
    without_parenthetical = re.sub(r"\s*\([^)]*\)\s*", " ", product_name)
    aliases.add(normalize_product_entity(without_parenthetical))
    return tuple(
        sorted(
            (alias for alias in aliases if len(alias.split()) >= 2),
            key=len,
            reverse=True,
        )
    )


@lru_cache(maxsize=1)
def get_product_entities() -> tuple[ProductEntity, ...]:
    """Load one de-duplicated product catalog from Qdrant payloads."""
    ensure_document_collection()
    client = get_qdrant_client()
    entities: dict[str, ProductEntity] = {}
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=DEFAULT_QDRANT_DOCUMENT_COLLECTION,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_type",
                        match=models.MatchValue(value="product"),
                    )
                ]
            ),
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            metadata = dict(payload.get("metadata") or {})
            product_id = str(metadata.get("product_id") or "").strip()
            product_name = str(metadata.get("product_name") or "").strip()
            source_name = str(payload.get("source_name") or "").strip()
            if not source_name:
                source_name = Path(str(metadata.get("source") or "")).name
            if not product_id or not product_name or not source_name:
                continue
            entities[product_id] = ProductEntity(
                product_id=product_id,
                product_name=product_name,
                source_name=source_name,
                aliases=product_aliases(product_id, product_name),
            )
        if offset is None:
            break
    return tuple(sorted(entities.values(), key=lambda entity: entity.product_id))


def identify_product_entities(
    query: str,
    entities: tuple[ProductEntity, ...] | None = None,
) -> tuple[ProductEntity, ...]:
    """Identify explicitly named products without guessing from generic terms."""
    normalized_query = f" {normalize_product_entity(query)} "
    catalog = entities if entities is not None else get_product_entities()
    matches = []
    for entity in catalog:
        if any(f" {alias} " in normalized_query for alias in entity.aliases):
            matches.append(entity)
    return tuple(matches)


def document_key(doc: Document) -> tuple[str, int, str]:
    """Stable key used to de-duplicate vector candidates."""
    return (
        str(doc.metadata.get("source", "")),
        int(doc.metadata.get("start_index", 0) or 0),
        doc.page_content[:80],
    )


@lru_cache(maxsize=1)
def get_document_embeddings():
    """Load the embedding model used by the Qdrant document collection."""
    from data.data_generation.build_vectorstore import get_embeddings

    return get_embeddings(DEFAULT_EMBEDDING_PROVIDER)


def _document_embedding_dimension() -> int:
    return len(get_document_embeddings().embed_query("document dimension probe"))


@lru_cache(maxsize=1)
def ensure_document_collection() -> None:
    """Ensure the configured Qdrant document collection exists and is compatible."""
    client = get_qdrant_client()
    if not client.collection_exists(DEFAULT_QDRANT_DOCUMENT_COLLECTION):
        from data.data_generation.build_vectorstore import build_vectorstore

        build_vectorstore(client=client)

    collection = client.get_collection(DEFAULT_QDRANT_DOCUMENT_COLLECTION)
    vector_config = collection.config.params.vectors
    existing_size = getattr(vector_config, "size", None)
    expected_size = _document_embedding_dimension()
    if existing_size is not None and existing_size != expected_size:
        raise RuntimeError(
            "Qdrant document vector size does not match the configured embedding "
            "provider. Rebuild with `uv run python "
            "data/data_generation/build_vectorstore.py`."
        )


def check_document_store() -> bool:
    """Return True when the Qdrant document collection exists and contains data."""
    try:
        client = get_qdrant_client()
        if not client.collection_exists(DEFAULT_QDRANT_DOCUMENT_COLLECTION):
            return False
        return bool(
            client.count(
                collection_name=DEFAULT_QDRANT_DOCUMENT_COLLECTION,
                exact=True,
            ).count
        )
    except Exception:
        return False


@lru_cache(maxsize=1)
def get_reranker():
    """Lazy load the CrossEncoder reranker."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(DEFAULT_RERANK_MODEL)


def vector_recall(
    query: str,
    doc_type: str,
    k: int,
    allowed_sources: set[str] | None = None,
) -> list[Document]:
    """Recall candidate documents with Qdrant similarity and payload filters."""
    ensure_document_collection()
    must_conditions = [
        models.FieldCondition(
            key="doc_type",
            match=models.MatchValue(value=doc_type),
        )
    ]
    if allowed_sources:
        must_conditions.append(
            models.FieldCondition(
                key="source_name",
                match=models.MatchAny(any=sorted(allowed_sources)),
            )
        )

    response = get_qdrant_client().query_points(
        collection_name=DEFAULT_QDRANT_DOCUMENT_COLLECTION,
        query=get_document_embeddings().embed_query(query),
        query_filter=models.Filter(must=must_conditions),
        limit=k,
        with_payload=True,
        with_vectors=False,
    )

    results = []
    for point in response.points:
        payload = point.payload or {}
        page_content = str(payload.get("page_content", "")).strip()
        if not page_content:
            continue
        metadata = dict(payload.get("metadata") or {})
        source_name = str(payload.get("source_name") or "")
        if source_name and not metadata.get("source"):
            metadata["source"] = str(Path(source_name))
        metadata.update(
            {
                "retrieval_method": "qdrant_vector",
                "qdrant_score": float(point.score),
                "source_filter": sorted(allowed_sources) if allowed_sources else [],
            }
        )
        results.append(Document(page_content=page_content, metadata=metadata))
    return results


def build_vector_candidates(vector_docs: list[Document]) -> list[Candidate]:
    """Build de-duplicated vector candidates."""
    candidates: dict[tuple[str, int, str], Candidate] = {}

    for rank, doc in enumerate(vector_docs):
        key = document_key(doc)
        if key not in candidates:
            candidates[key] = Candidate(doc=doc, vector_rank=rank)

    return list(candidates.values())


def policy_retrieval_queries(
    query: str,
    doc_type: str,
) -> list[tuple[str, set[str]]]:
    """Rewrite compound policy questions into independently ranked aspects."""
    if doc_type != "policy":
        return []
    terms = set(tokenize(query))
    query_lower = query.lower()

    support_matches = []
    for group, (keywords, expansion) in SUPPORT_FAQ_QUERY_GROUPS.items():
        matched = bool(terms & keywords)
        if group == "returns" and any(
            phrase in query_lower for phrase in ("wrong item", "wrong-item")
        ):
            matched = True
        if matched:
            support_matches.append((group, expansion))
    if len(support_matches) >= 2:
        return [
            (expansion, {"support_faq.md"})
            for _group, expansion in support_matches
        ]

    result: list[tuple[str, set[str]]] = []
    for topic, (keywords, expansion, sources) in POLICY_QUERY_EXPANSIONS.items():
        matched_keywords = terms & keywords
        if topic == "shipping":
            has_address_phrase = any(
                phrase in query_lower
                for phrase in (
                    "shipping address",
                    "delivery address",
                    "wrong address",
                    "wrong-address",
                )
            )
            if not (matched_keywords - {"address"}) and not has_address_phrase:
                continue
        elif not matched_keywords:
            continue
        if (
            topic == "shipping"
            and terms & keywords == {"shipping"}
            and "return shipping" in query_lower
        ):
            continue

        aspects: list[str] = []
        if topic == "return":
            if terms & {"return", "window", "opened", "unopened", "eligibility"}:
                aspects.append(
                    "return windows opened electronics unopened electronics delivery date eligibility"
                )
            if terms & {"condition", "conditions", "requirements"}:
                aspects.append(
                    "return condition requirements original accessories packaging physical damage"
                )
            if terms & {"restocking", "fee", "fees"}:
                aspects.append("return restocking fees defective unopened electronics over 500")
            if (
                "return shipping" in query_lower
                or "return process" in query_lower
                or "return steps" in query_lower
                or "rma" in terms
            ):
                aspects.append("return process RMA prepare package return shipping refund")
            if terms & {"exchange", "exchanges"}:
                aspects.append("exchange policy return original item place replacement order")
        elif topic == "warranty":
            if terms & {"warranty", "coverage", "covered", "defect"}:
                aspects.append(
                    "standard warranty coverage manufacturing defects hardware failures one year"
                )
            if terms & {"coverage", "exclude", "excludes", "excluded"}:
                aspects.append(
                    "warranty not covered accidental damage water cosmetic unauthorized repairs"
                )
            if terms & {"extended", "applecare", "protection"}:
                aspects.append("extended warranty AppleCare protection plans coverage years")
            if terms & {"claim", "file", "filing"}:
                aspects.append("filing warranty claim manufacturer proof of purchase assessment")
        elif topic == "shipping":
            if terms & {"shipping", "options", "processing"}:
                aspects.append(
                    "shipping options standard express overnight processing time cost"
                )
            if terms & {"tracking", "track"}:
                aspects.append(
                    "track shipment confirmation email tracking number carrier website"
                )
            if terms & {"delivery", "signature"}:
                aspects.append("delivery expectations signature carrier package delivery")
            if terms & {"destination", "destinations", "international", "po"}:
                aspects.append("shipping destinations international territories PO boxes")
            if any(
                phrase in query_lower
                for phrase in (
                    "shipping address",
                    "delivery address",
                    "wrong address",
                    "wrong-address",
                )
            ):
                aspects.append("wrong shipping address correction before after shipment carrier")
            if terms & {"contact", "support"}:
                aspects.append("shipping support contact phone email live chat")
        elif topic == "compatibility":
            aspects.append(expansion)

        if not aspects:
            aspects.append(expansion)
        result.extend((aspect, sources) for aspect in aspects)
    return result


def product_retrieval_queries(
    query: str,
    entities: tuple[ProductEntity, ...] = (),
) -> list[tuple[str, str]]:
    """Identify requested product-document aspects for coverage-aware ranking."""
    terms = set(tokenize(query))
    query_lower = query.lower()
    product_context = " and ".join(entity.product_name for entity in entities)
    result = []
    for aspect, (keywords, expansion) in PRODUCT_QUERY_ASPECTS.items():
        matched = bool(terms & keywords)
        if aspect == "troubleshooting" and "not working" in query_lower:
            matched = True
        if not matched:
            continue
        scoring_query = f"{product_context}: {expansion}" if product_context else expansion
        result.append((aspect, scoring_query))
    return result


def rerank_candidates(
    query: str,
    candidates: list[Candidate],
    top_k: int,
) -> list[Document]:
    """Rerank merged candidates and return the strongest documents."""
    if not candidates:
        return []

    try:
        pairs = [(query, candidate.doc.page_content) for candidate in candidates]
        scores = get_reranker().predict(pairs)
        scored_candidates = [
            (
                candidate,
                float(score),
                DEFAULT_RERANK_SCORE_WEIGHT * float(score)
                + candidate.fallback_score
                + DEFAULT_LEXICAL_BOOST_WEIGHT * candidate.lexical_boost(query),
            )
            for candidate, score in zip(candidates, scores, strict=False)
        ]
        ranked = sorted(
            scored_candidates,
            key=lambda item: item[2],
            reverse=True,
        )
        results = []
        for candidate, rerank_score, final_score in ranked[:top_k]:
            metadata = {
                **candidate.doc.metadata,
                "retrieval_method": "vector_rerank",
                "rerank_score": rerank_score,
                "final_retrieval_score": final_score,
                "vector_score": candidate.vector_score,
                "rerank_score_weight": DEFAULT_RERANK_SCORE_WEIGHT,
                "lexical_boost_weight": DEFAULT_LEXICAL_BOOST_WEIGHT,
                "vector_rank": candidate.vector_rank,
            }
            results.append(
                Document(page_content=candidate.doc.page_content, metadata=metadata)
            )
        return results
    except Exception:
        ranked = sorted(
            candidates,
            key=lambda candidate: candidate.fallback_score,
            reverse=True,
        )
        results = []
        for candidate in ranked[:top_k]:
            metadata = {
                **candidate.doc.metadata,
                "retrieval_method": "vector_fallback",
                "vector_score": candidate.vector_score,
                "vector_rank": candidate.vector_rank,
            }
            results.append(
                Document(page_content=candidate.doc.page_content, metadata=metadata)
            )
        return results


def select_specific_product_results(
    ranked_documents: list[Document],
    top_k: int,
    requested_aspects: set[str],
) -> list[Document]:
    """Prefer focused facts over generic or unrequested product sections.

    A long, multi-aspect query often gives a product overview an artificially
    high CrossEncoder score because the overview repeats many query terms. It
    contributes less evidence than the detailed sections that follow. Product
    warranty/return FAQ chunks have the same problem when the user did not ask
    about policy. These documents are deferred, not discarded, so small or
    sparse product manuals can still fill the requested result count.
    """
    preferred: list[Document] = []
    deferred: list[tuple[Document, str]] = []
    asks_for_policy = "warranty_return" in requested_aspects

    for document in ranked_documents:
        start_index = int(document.metadata.get("start_index", -1))
        content_start = document.page_content[:320].lower()
        reason = None
        if start_index == 0 and "product overview" in content_start:
            reason = "generic_product_overview"
        elif not asks_for_policy and (
            "what's the warranty coverage" in content_start
            or "what is the warranty coverage" in content_start
            or "can i return this" in content_start
        ):
            reason = "unrequested_warranty_or_return"

        if reason:
            deferred.append((document, reason))
        else:
            preferred.append(document)

    selected: list[tuple[Document, str | None]] = [
        (document, None) for document in preferred[:top_k]
    ]
    if len(selected) < top_k:
        selected.extend(deferred[: top_k - len(selected)])

    return [
        Document(
            page_content=document.page_content,
            metadata={
                **document.metadata,
                "product_selection_method": "specificity_aware",
                **({"deferred_reason": reason} if reason else {}),
            },
        )
        for document, reason in selected
    ]


def vector_rerank_search(
    query: str,
    doc_type: str,
    top_k: int,
    candidate_k: int | None = None,
) -> list[Document]:
    """Run vector retrieval followed by CrossEncoder reranking."""
    retrieval_k = candidate_k or DEFAULT_VECTOR_RETRIEVAL_K
    if retrieval_k < top_k:
        raise ValueError("candidate_k must be greater than or equal to top_k")

    if doc_type == "product":
        product_entities = identify_product_entities(query)
        allowed_sources = {
            entity.source_name for entity in product_entities
        } or None
        vector_docs = vector_recall(
            query,
            doc_type,
            retrieval_k,
            allowed_sources=allowed_sources,
        )
        candidates = build_vector_candidates(vector_docs)
        aspect_queries = product_retrieval_queries(query, product_entities)
        if len(aspect_queries) >= 2:
            ranked_documents = rerank_candidates(query, candidates, len(candidates))
            return select_specific_product_results(
                ranked_documents,
                top_k,
                {aspect for aspect, _scoring_query in aspect_queries},
            )
        return rerank_candidates(query, candidates, top_k)

    policy_queries = policy_retrieval_queries(query, doc_type)
    if len(policy_queries) <= 1:
        allowed_sources = policy_queries[0][1] if policy_queries else None
        vector_docs = vector_recall(
            query,
            doc_type,
            retrieval_k,
            allowed_sources=allowed_sources,
        )
        candidates = build_vector_candidates(vector_docs)
        return rerank_candidates(query, candidates, top_k)

    # Compound policy questions need coverage across topics. Each sub-query is
    # independently recalled/reranked, then a deterministic quota merge keeps
    # one topic from consuming the entire final context window.
    topic_results: list[list[Document]] = []
    for subquery, allowed_sources in policy_queries:
        vector_docs = vector_recall(
            subquery,
            doc_type,
            retrieval_k,
            allowed_sources=allowed_sources,
        )
        candidates = build_vector_candidates(vector_docs)
        topic_results.append(rerank_candidates(subquery, candidates, top_k))

    merged: list[Document] = []
    seen: set[tuple[str, int, str]] = set()
    rank = 0
    while len(merged) < top_k and any(rank < len(items) for items in topic_results):
        for items in topic_results:
            if rank >= len(items):
                continue
            document = items[rank]
            key = document_key(document)
            if key not in seen:
                seen.add(key)
                merged.append(document)
                if len(merged) >= top_k:
                    break
        rank += 1
    return merged


@tool(response_format="content_and_artifact")
def search_product_docs(query: str) -> tuple[str, list[Document]]:
    """Search product documentation with vector retrieval and reranking.

    Use this tool for product specifications, features, setup instructions,
    technical details, and product comparisons.
    """
    results = vector_rerank_search(query, doc_type="product", top_k=DEFAULT_RERANK_TOP_K)

    if not results:
        return "No relevant product documentation found.", []

    formatted_results = []
    for doc in results:
        product_name = doc.metadata.get("product_name", "Unknown Product")
        product_id = doc.metadata.get("product_id", "")
        formatted_results.append(f"[{product_name} ({product_id})]\n{doc.page_content}")

    return "\n\n---\n\n".join(formatted_results), results


@tool(response_format="content_and_artifact")
def search_policy_docs(query: str) -> tuple[str, list[Document]]:
    """Search store policies with vector retrieval and reranking.

    Use this tool for return policies, warranties, shipping information,
    customer support policies, and general store policies.
    """
    results = vector_rerank_search(query, doc_type="policy", top_k=DEFAULT_RERANK_TOP_K)

    if not results:
        return "No relevant policy information found.", []

    formatted_results = []
    for doc in results:
        policy_name = doc.metadata.get("policy_name", "Unknown Policy")
        formatted_results.append(f"[{policy_name}]\n{doc.page_content}")

    return "\n\n---\n\n".join(formatted_results), results
