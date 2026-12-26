import pytest

from app.services.bm25_service import search_bm25
from app.services.document_service import (
    delete_document,
    list_documents,
    reindex_document,
    upload_and_index_pdf,
)
from app.services.hybrid_search import hybrid_search
from app.services.reranker_service import hybrid_search_with_reranking
from app.services.vector_store import reset_vector_store_cache, search_embeddings
from tests.conftest import make_synthetic_pdf_bytes


def test_retrieval_scoping_cache_invalidation_and_persistence(
    isolated_storage,
    fake_embeddings,
):
    pdf_a = make_synthetic_pdf_bytes(
        ["Employees receive 20 days of annual paid leave under company policy."]
    )
    pdf_b = make_synthetic_pdf_bytes(
        ["Remote engineers must connect using WireGuard VPN-GW01 before SSH access."]
    )

    doc_a = upload_and_index_pdf(pdf_a, "leave_policy.pdf", workspace_id="team_alpha")
    doc_b = upload_and_index_pdf(pdf_b, "vpn_guide.pdf", workspace_id="team_alpha")

    # Workspace isolation: another workspace must not see team_alpha's PDFs.
    assert list_documents(workspace_id="team_beta") == []
    assert search_embeddings("annual paid leave", workspace_id="team_beta") == []

    # Dense and BM25 search restricted to doc_b should never return doc_a.
    dense_b = search_embeddings(
        "annual paid leave",
        top_k=5,
        document_ids=[doc_b["document_id"]],
        workspace_id="team_alpha",
    )
    assert all(r["metadata"]["document_id"] == doc_b["document_id"] for r in dense_b)

    bm25_b = search_bm25(
        "WireGuard VPN-GW01",
        top_k=5,
        document_ids=[doc_b["document_id"]],
        workspace_id="team_alpha",
    )
    assert len(bm25_b) == 1
    assert bm25_b[0]["metadata"]["document_id"] == doc_b["document_id"]
    assert bm25_b[0]["metadata"]["page_number"] == 1

    # Hybrid search across both docs merges results without duplicates.
    hybrid = hybrid_search(
        query="annual paid leave VPN-GW01",
        top_k=5,
        candidate_k=10,
        document_ids=[doc_a["document_id"], doc_b["document_id"]],
        workspace_id="team_alpha",
    )
    chunk_ids = [item["chunk_id"] for item in hybrid["results"]]
    assert len(chunk_ids) == len(set(chunk_ids))

    # Delete doc_b -> doc_a remains intact and BM25 cache invalidates immediately.
    delete_res = delete_document(doc_b["document_id"], workspace_id="team_alpha")
    assert delete_res["removed_chunks"] >= 1
    assert search_bm25("VPN-GW01", workspace_id="team_alpha") == []
    assert len(search_bm25("annual paid leave", workspace_id="team_alpha")) == 1

    # Simulated restart: reset ChromaDB handle cache and verify data persists.
    reset_vector_store_cache()
    docs_after_restart = list_documents(workspace_id="team_alpha")
    assert len(docs_after_restart) == 1
    assert docs_after_restart[0]["document_id"] == doc_a["document_id"]
    assert len(search_embeddings("annual paid leave", workspace_id="team_alpha")) == 1

    # Reindex doc_a cleanly preserves its chunks.
    reindex_res = reindex_document(doc_a["document_id"], workspace_id="team_alpha")
    assert reindex_res["document"]["status"] == "indexed"


@pytest.mark.live_model
def test_live_end_to_end_hybrid_rerank_retrieval(isolated_storage):
    pdf = make_synthetic_pdf_bytes(
        [
            "Employees receive 20 days of annual paid leave each year.",
            "Employees must connect to the corporate VPN before accessing internal repos.",
        ]
    )
    doc = upload_and_index_pdf(pdf, "handbook.pdf", workspace_id="live")
    res = hybrid_search_with_reranking(
        query="How many vacation days do employees get?",
        top_k=1,
        rerank_k=2,
        candidate_k=5,
        document_ids=[doc["document_id"]],
        workspace_id="live",
    )
    assert res["total_results"] == 1
    assert res["results"][0]["metadata"]["page_number"] == 1
    assert "20 days" in res["results"][0]["content"]
