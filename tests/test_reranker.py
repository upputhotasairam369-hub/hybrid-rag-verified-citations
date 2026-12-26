import pytest

from app.services.reranker_service import rerank_documents


def test_rerank_empty_candidates():
    assert rerank_documents("Any question", []) == []


def test_rerank_with_mocked_cross_encoder(monkeypatch):
    class _FakeTokenizer:
        def __call__(self, q, p, truncation=False):
            return {"input_ids": (q + " " + p).split()}

    class _FakeCrossEncoder:
        tokenizer = _FakeTokenizer()

        def predict(self, pairs, batch_size=16, show_progress_bar=False):
            # Score passage containing "sick leave" highest.
            return [
                0.95 if "sick leave" in passage.lower() else 0.1
                for _, passage in pairs
            ]

    import app.services.reranker_service as rerank_svc

    monkeypatch.setattr(rerank_svc, "get_reranker_model", lambda *a, **kw: _FakeCrossEncoder())

    candidates = [
        {"chunk_id": "A", "rank": 1, "content": "Annual leave is 20 days.", "metadata": {"page_number": 1}},
        {"chunk_id": "C", "rank": 2, "content": "Sick leave is 10 days.", "metadata": {"page_number": 2}},
    ]
    results = rerank_documents("How many sick leave days?", candidates, top_k=2)
    assert results[0]["chunk_id"] == "C"
    assert results[0]["metadata"]["page_number"] == 2
    assert results[0]["hybrid_rank"] == 2
    assert results[0]["rank"] == 1


@pytest.mark.live_model
def test_live_cross_encoder_reranking():
    query = "How many sick leave days are employees entitled to?"
    candidates = [
        {"chunk_id": "A", "rank": 1, "content": "Employees receive 20 days of annual paid leave.", "metadata": {"source": "leave.pdf"}},
        {"chunk_id": "B", "rank": 2, "content": "Employees must apply for leave 7 days in advance.", "metadata": {"source": "leave.pdf"}},
        {"chunk_id": "C", "rank": 3, "content": "Employees receive 10 days of sick leave per year.", "metadata": {"source": "leave.pdf"}},
        {"chunk_id": "D", "rank": 4, "content": "The office opens at 9 AM.", "metadata": {"source": "company.pdf"}},
    ]
    results = rerank_documents(query=query, candidates=candidates, top_k=4)
    assert len(results) == 4
    assert results[0]["chunk_id"] == "C"
