import re
from functools import lru_cache
from typing import Any

from rank_bm25 import BM25Plus

from app.core.config import settings
from app.services.vector_store import get_chunks_from_store


def tokenize(text: str) -> list[str]:
    """Tokenize text while preserving hyphenated technical terms."""
    lowered = text.lower()
    return re.findall(r"\w+(?:-\w+)*", lowered)


def get_stored_chunks(
    workspace_id: str | None = None,
    document_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Retrieve stored chunks from ChromaDB scoped to workspace and document IDs."""
    return get_chunks_from_store(
        workspace_id=workspace_id or settings.default_workspace_id,
        document_ids=document_ids,
    )


@lru_cache(maxsize=16)
def build_bm25_index(corpus: tuple[str, ...]) -> BM25Plus:
    """Build and cache a BM25Plus index for a given corpus tuple."""
    tokenized_corpus = [tokenize(text) for text in corpus]
    if not any(tokenized_corpus):
        raise ValueError("No searchable terms found.")

    return BM25Plus(
        tokenized_corpus,
        k1=1.5,
        b=0.75,
        delta=0,
    )


def invalidate_bm25_cache() -> None:
    """Invalidate cached BM25 indexes after document upload, delete, or reindex."""
    build_bm25_index.cache_clear()


def search_bm25(
    query: str,
    top_k: int = 3,
    document_ids: list[str] | None = None,
    workspace_id: str | None = None,
) -> list[dict[str, Any]]:
    """Run BM25Plus sparse retrieval over chunks from selected PDF documents."""
    if document_ids is not None and len(document_ids) == 0:
        return []

    chunks = get_stored_chunks(
        workspace_id=workspace_id,
        document_ids=document_ids,
    )
    if not chunks:
        return []

    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    corpus = tuple(chunk["content"] for chunk in chunks)
    bm25 = build_bm25_index(corpus)
    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: (-scores[index], chunks[index]["chunk_id"]),
    )

    results: list[dict[str, Any]] = []
    for index in ranked_indices:
        score = float(scores[index])
        if score <= 0:
            continue

        chunk = chunks[index]
        results.append(
            {
                "rank": len(results) + 1,
                "chunk_id": chunk["chunk_id"],
                "content": chunk["content"],
                "metadata": chunk["metadata"],
                "bm25_score": round(score, 4),
            }
        )
        if len(results) >= top_k:
            break

    return results
