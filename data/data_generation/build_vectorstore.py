"""Build the Qdrant document collection from TechHub markdown files.

The document collection is separate from the customer-memory collection. This
script can safely rebuild public RAG data without deleting private memories.
"""

from functools import lru_cache
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient, models

from config import (
    BASE_PATH,
    DEFAULT_EMBEDDING_PROVIDER,
    DEFAULT_QDRANT_DOCUMENT_COLLECTION,
    DEFAULT_QDRANT_URL,
)
from tools.qdrant_store import get_qdrant_client


@lru_cache(maxsize=2)
def get_embeddings(provider: str = "huggingface"):
    """Return the configured document embedding model."""
    if provider == "openai":
        return OpenAIEmbeddings(model="text-embedding-3-small")
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )


def load_document_chunks() -> tuple[list, int, int]:
    """Load product and policy markdown files and split them into chunks."""
    product_docs = []
    products_dir = BASE_PATH / "data" / "documents" / "products"
    for md_file in sorted(products_dir.glob("*.md")):
        product_docs.extend(TextLoader(str(md_file), encoding="utf-8").load())

    for doc in product_docs:
        doc.metadata["doc_type"] = "product"
        source_path = Path(doc.metadata["source"])
        doc.metadata["source"] = source_path.relative_to(BASE_PATH).as_posix()
        doc.metadata["product_id"] = source_path.stem
        first_line = doc.page_content.split("\n", 1)[0]
        if first_line.startswith("# "):
            doc.metadata["product_name"] = first_line[2:].strip()

    policy_docs = []
    policies_dir = BASE_PATH / "data" / "documents" / "policies"
    for md_file in sorted(policies_dir.glob("*.md")):
        policy_docs.extend(TextLoader(str(md_file), encoding="utf-8").load())

    for doc in policy_docs:
        doc.metadata["doc_type"] = "policy"
        source_path = Path(doc.metadata["source"])
        doc.metadata["source"] = source_path.relative_to(BASE_PATH).as_posix()
        doc.metadata["policy_name"] = source_path.stem

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True,
    )
    chunks = splitter.split_documents(product_docs + policy_docs)
    return chunks, len(product_docs), len(policy_docs)


def document_point_id(document) -> str:
    """Create an idempotent Qdrant point ID for one document chunk."""
    source = str(document.metadata.get("source", ""))
    start_index = int(document.metadata.get("start_index", 0) or 0)
    key = f"techhub-document:{source}:{start_index}:{document.page_content}"
    return str(uuid5(NAMESPACE_URL, key))


def build_vectorstore(client: QdrantClient | None = None) -> int:
    """Rebuild the public TechHub RAG collection in Qdrant."""
    print("Building TechHub Qdrant document collection...")
    print("=" * 60)
    print(f"Embedding provider: {DEFAULT_EMBEDDING_PROVIDER}")
    print(f"Collection: {DEFAULT_QDRANT_DOCUMENT_COLLECTION}")

    chunks, product_count, policy_count = load_document_chunks()
    if not chunks:
        raise RuntimeError("No product or policy documents were found.")

    embeddings = get_embeddings(DEFAULT_EMBEDDING_PROVIDER)
    vectors = embeddings.embed_documents([doc.page_content for doc in chunks])
    if not vectors or not vectors[0]:
        raise RuntimeError("The embedding model returned no document vectors.")

    qdrant = client or get_qdrant_client()
    if qdrant.collection_exists(DEFAULT_QDRANT_DOCUMENT_COLLECTION):
        qdrant.delete_collection(DEFAULT_QDRANT_DOCUMENT_COLLECTION)

    qdrant.create_collection(
        collection_name=DEFAULT_QDRANT_DOCUMENT_COLLECTION,
        vectors_config=models.VectorParams(
            size=len(vectors[0]),
            distance=models.Distance.COSINE,
        ),
        on_disk_payload=True,
    )

    if DEFAULT_QDRANT_URL:
        for field_name in ("doc_type", "source_name"):
            qdrant.create_payload_index(
                collection_name=DEFAULT_QDRANT_DOCUMENT_COLLECTION,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True,
            )

    points = []
    for doc, vector in zip(chunks, vectors, strict=True):
        source_name = Path(str(doc.metadata.get("source", ""))).name
        points.append(
            models.PointStruct(
                id=document_point_id(doc),
                vector=vector,
                payload={
                    "page_content": doc.page_content,
                    "metadata": doc.metadata,
                    "doc_type": doc.metadata.get("doc_type"),
                    "source_name": source_name,
                    "embedding_provider": DEFAULT_EMBEDDING_PROVIDER,
                },
            )
        )

    for offset in range(0, len(points), 64):
        qdrant.upsert(
            collection_name=DEFAULT_QDRANT_DOCUMENT_COLLECTION,
            points=points[offset : offset + 64],
            wait=True,
        )

    product_chunks = sum(
        1 for doc in chunks if doc.metadata.get("doc_type") == "product"
    )
    policy_chunks = len(chunks) - product_chunks
    mode = "remote Qdrant" if DEFAULT_QDRANT_URL else "local persistent Qdrant"
    print(f"Stored {len(chunks)} chunks in {mode}.")
    print(f"Products: {product_count} files -> {product_chunks} chunks")
    print(f"Policies: {policy_count} files -> {policy_chunks} chunks")
    return len(chunks)


if __name__ == "__main__":
    build_vectorstore()
