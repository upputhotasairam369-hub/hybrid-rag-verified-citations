from functools import lru_cache
from typing import Any

from sentence_transformers import CrossEncoder

from app.core.config import settings
from app.services.hybrid_search import hybrid_search


RERANKER_MODEL_NAME = settings.reranker_model_name
MAX_PAIR_TOKENS = 512


@lru_cache(maxsize=1)
def get_reranker_model(model_name: str | None = None) -> CrossEncoder:
    """Load and cache the CrossEncoder reranking model."""
    resolved_name = model_name or settings.reranker_model_name
    return CrossEncoder(resolved_name, device="cpu")


def rerank_documents(
    query: str,
    candidates: list[dict[str, Any]],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Score and rerank hybrid retrieval candidates using CrossEncoder."""
    if not candidates:
        return []

    model = get_reranker_model()
    pairs = [(query, candidate["content"]) for candidate in candidates]

    for question, passage in pairs:
        token_ids = model.tokenizer(
            question,
            passage,
            truncation=False,
        )["input_ids"]
        if len(token_ids) > MAX_PAIR_TOKENS:
            raise ValueError(
                "Query and passage exceed the reranker token limit."
            )

    scores = model.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False,
    )

    reranked_results: list[dict[str, Any]] = []
    for candidate, score in zip(candidates, scores):
        reranked_results.append(
            {
                **candidate,
                "hybrid_rank": candidate["rank"],
                "rerank_score": float(score),
            }
        )

    reranked_results.sort(
        key=lambda item: (-item["rerank_score"], item["hybrid_rank"])
    )

    for rank, result in enumerate(reranked_results, start=1):
        result["rank"] = rank
        result["rerank_score"] = round(result["rerank_score"], 4)

    return reranked_results[:top_k]


def hybrid_search_with_reranking(
    query: str,
    top_k: int | None = None,
    rerank_k: int | None = None,
    candidate_k: int | None = None,
    rrf_k: int | None = None,
    document_ids: list[str] | None = None,
    workspace_id: str | None = None,
) -> dict[str, Any]:
    """Run hybrid search followed by Cross-Encoder reranking on selected PDFs."""
    resolved_top_k = top_k if top_k is not None else settings.top_k
    resolved_rerank_k = rerank_k if rerank_k is not None else settings.rerank_k
    resolved_candidate_k = (
        candidate_k if candidate_k is not None else settings.candidate_k
    )
    resolved_rrf_k = rrf_k if rrf_k is not None else settings.rrf_k

    if not 1 <= resolved_top_k <= resolved_rerank_k <= resolved_candidate_k:
        raise ValueError(
            "Expected top_k <= rerank_k <= candidate_k."
        )

    hybrid_results = hybrid_search(
        query=query,
        top_k=resolved_rerank_k,
        candidate_k=resolved_candidate_k,
        rrf_k=resolved_rrf_k,
        document_ids=document_ids,
        workspace_id=workspace_id,
    )

    candidates = hybrid_results["results"]
    reranked_results = rerank_documents(
        query=query,
        candidates=candidates,
        top_k=resolved_top_k,
    )

    return {
        "query": query,
        "retrieval_type": "Hybrid Search with Reranking",
        "fusion_method": "Reciprocal Rank Fusion",
        "reranker_model": RERANKER_MODEL_NAME,
        "candidate_k": resolved_candidate_k,
        "rerank_k": resolved_rerank_k,
        "top_k": resolved_top_k,
        "rrf_k": resolved_rrf_k,
        "dense_results_count": hybrid_results["dense_results_count"],
        "bm25_results_count": hybrid_results["bm25_results_count"],
        "total_candidates": len(candidates),
        "total_results": len(reranked_results),
        "results": reranked_results,
    }
