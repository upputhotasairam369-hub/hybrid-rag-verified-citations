from math import isclose

import pytest

from app.services.hybrid_search import reciprocal_rank_fusion


def test_rrf_ranking_and_deduplication():
    dense_results = [
        {
            "chunk_id": "A",
            "content": "Document A",
            "metadata": {},
            "similarity_score": 0.95,
        },
        {
            "chunk_id": "B",
            "content": "Document B",
            "metadata": {},
            "similarity_score": 0.88,
        },
        {
            "chunk_id": "C",
            "content": "Document C",
            "metadata": {},
            "similarity_score": 0.76,
        },
    ]

    bm25_results = [
        {
            "chunk_id": "B",
            "content": "Document B",
            "metadata": {},
            "bm25_score": 12.50,
        },
        {
            "chunk_id": "D",
            "content": "Document D",
            "metadata": {},
            "bm25_score": 8.40,
        },
        {
            "chunk_id": "A",
            "content": "Document A",
            "metadata": {},
            "bm25_score": 5.20,
        },
        # Duplicate chunk ID within same retrieval list should be ignored.
        {
            "chunk_id": "A",
            "content": "Document A",
            "metadata": {},
            "bm25_score": 4.00,
        },
    ]

    results = reciprocal_rank_fusion(
        dense_results=dense_results,
        bm25_results=bm25_results,
        rrf_k=60,
    )

    assert len(results) == 4
    assert [r["chunk_id"] for r in results] == ["B", "A", "D", "C"]
    assert isclose(results[0]["rrf_score"], 1 / 62 + 1 / 61, abs_tol=1e-8)
    assert reciprocal_rank_fusion([], []) == []


def test_rrf_rejects_invalid_k():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], [], rrf_k=0)
