from typing import Any

from app.core.config import settings
from app.services.bm25_service import search_bm25
from app.services.vector_store import search_embeddings


def reciprocal_rank_fusion(
    dense_results: list[dict[str, Any]],
    bm25_results: list[dict[str, Any]],
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    """Combine dense and sparse rankings via Reciprocal Rank Fusion."""
    if rrf_k < 1:
        raise ValueError("RRF K must be at least 1.")

    fused_results: dict[str, dict[str, Any]] = {}
    retrieval_lists = {
        "dense": dense_results,
        "bm25": bm25_results,
    }

    for retrieval_type, results in retrieval_lists.items():
        seen_ids: set[str] = set()
        for rank, result in enumerate(results, start=1):
            chunk_id = result["chunk_id"]
            if chunk_id in seen_ids:
                continue
            seen_ids.add(chunk_id)

            if chunk_id not in fused_results:
                fused_results[chunk_id] = {
                    "chunk_id": chunk_id,
                    "content": result["content"],
                    "metadata": result["metadata"],
                    "dense_rank": None,
                    "bm25_rank": None,
                    "dense_score": None,
                    "bm25_score": None,
                    "rrf_score": 0.0,
                }

            fused_results[chunk_id]["rrf_score"] += 1 / (rrf_k + rank)

            if retrieval_type == "dense":
                fused_results[chunk_id]["dense_rank"] = rank
                fused_results[chunk_id]["dense_score"] = result["similarity_score"]
            elif retrieval_type == "bm25":
                fused_results[chunk_id]["bm25_rank"] = rank
                fused_results[chunk_id]["bm25_score"] = result["bm25_score"]

    ranked_results = sorted(
        fused_results.values(),
        key=lambda item: (-item["rrf_score"], item["chunk_id"]),
    )

    for rank, result in enumerate(ranked_results, start=1):
        result["rank"] = rank
        result["rrf_score"] = round(result["rrf_score"], 8)

    return ranked_results


def hybrid_search(
    query: str,
    top_k: int | None = None,
    candidate_k: int | None = None,
    rrf_k: int | None = None,
    document_ids: list[str] | None = None,
    workspace_id: str | None = None,
) -> dict[str, Any]:
    """Run dense + BM25 search scoped to selected PDFs and fuse via RRF."""
    resolved_top_k = top_k if top_k is not None else settings.top_k
    resolved_candidate_k = (
        candidate_k if candidate_k is not None else settings.candidate_k
    )
    resolved_rrf_k = rrf_k if rrf_k is not None else settings.rrf_k

    if resolved_candidate_k < resolved_top_k:
        raise ValueError(
            "Candidate K must be greater than or equal to Top K."
        )

    dense_results = search_embeddings(
        query=query,
        top_k=resolved_candidate_k,
        document_ids=document_ids,
        workspace_id=workspace_id,
    )

    bm25_results = search_bm25(
        query=query,
        top_k=resolved_candidate_k,
        document_ids=document_ids,
        workspace_id=workspace_id,
    )

    fused_results = reciprocal_rank_fusion(
        dense_results=dense_results,
        bm25_results=bm25_results,
        rrf_k=resolved_rrf_k,
    )

    return {
        "query": query,
        "retrieval_type": "Hybrid Search",
        "fusion_method": "Reciprocal Rank Fusion",
        "rrf_k": resolved_rrf_k,
        "top_k": resolved_top_k,
        "candidate_k": resolved_candidate_k,
        "dense_results_count": len(dense_results),
        "bm25_results_count": len(bm25_results),
        "unique_chunks": len(fused_results),
        "total_results": len(fused_results[:resolved_top_k]),
        "results": fused_results[:resolved_top_k],
    }
