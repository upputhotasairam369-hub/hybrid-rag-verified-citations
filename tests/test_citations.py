from pathlib import Path

from app.services.citation_service import (
    verify_citations,
    verify_generated_citations,
)
from app.services.context_builder import build_context
from app.services.document_service import (
    get_document_file_path,
    upload_and_index_pdf,
)
from app.services.ollama_service import INSUFFICIENT_EVIDENCE_MESSAGE
from app.services.vector_store import get_chunks_from_store
from tests.conftest import make_synthetic_pdf_bytes


def _setup_single_pdf_context(isolated_storage, fake_embeddings):
    pdf_bytes = make_synthetic_pdf_bytes(
        [
            "Employees receive 20 days of annual paid leave.",
            "VPN access is mandatory for remote engineering work.",
        ]
    )
    doc = upload_and_index_pdf(pdf_bytes, "employee_handbook.pdf")
    stored_chunks = get_chunks_from_store(document_ids=[doc["document_id"]])
    context = build_context(stored_chunks)
    return doc, context


def test_valid_pdf_citation(isolated_storage, fake_embeddings):
    doc, context = _setup_single_pdf_context(isolated_storage, fake_embeddings)
    res = verify_citations(
        context,
        {"source_ids": ["S1"], "sufficient_evidence": True},
    )
    assert res["status"] == "quotes_verified"
    assert res["source_verification"] == "verified"
    assert res["claim_verification"] == "extractive_quotes_verified"
    assert res["citations"][0]["document_id"] == doc["document_id"]
    assert res["citations"][0]["page_number"] == 1
    assert res["citations"][0]["verified"] is True
    assert "20 days" in res["citations"][0]["quote"]


def test_incorrect_page_number_rejected(isolated_storage, fake_embeddings):
    _, context = _setup_single_pdf_context(isolated_storage, fake_embeddings)
    context[0]["page_number"] = 99
    res = verify_citations(
        context,
        {"source_ids": ["S1"], "sufficient_evidence": True},
    )
    assert res["status"] == "verification_failed"

    # Existing wrong page (page 2 instead of page 1) also fails content/hash check.
    context[0]["page_number"] = 2
    res_wrong = verify_citations(
        context,
        {"source_ids": ["S1"], "sufficient_evidence": True},
    )
    assert res_wrong["status"] == "verification_failed"


def test_fabricated_source_id_rejected(isolated_storage, fake_embeddings):
    _, context = _setup_single_pdf_context(isolated_storage, fake_embeddings)
    res = verify_citations(
        context,
        {"source_ids": ["S99"], "sufficient_evidence": True},
    )
    assert res["status"] == "verification_failed"
    assert "Unknown or fabricated" in res["reason"]


def test_modified_original_pdf_rejected(isolated_storage, fake_embeddings):
    doc, context = _setup_single_pdf_context(isolated_storage, fake_embeddings)
    _, pdf_path = get_document_file_path(doc["document_id"])
    pdf_path.write_bytes(
        make_synthetic_pdf_bytes(["Employees receive 35 days of annual paid leave."])
    )
    res = verify_citations(
        context,
        {"source_ids": ["S1"], "sufficient_evidence": True},
    )
    assert res["status"] == "verification_failed"
    assert "checksum" in res["reason"].lower()


def test_missing_original_pdf_rejected(isolated_storage, fake_embeddings):
    doc, context = _setup_single_pdf_context(isolated_storage, fake_embeddings)
    _, pdf_path = get_document_file_path(doc["document_id"])
    Path(pdf_path).unlink()
    res = verify_citations(
        context,
        {"source_ids": ["S1"], "sufficient_evidence": True},
    )
    assert res["status"] == "verification_failed"


def test_incorrect_chunk_hash_rejected(isolated_storage, fake_embeddings):
    _, context = _setup_single_pdf_context(isolated_storage, fake_embeddings)
    context[0]["chunk_id"] = "tampered-hash"
    res = verify_citations(
        context,
        {"source_ids": ["S1"], "sufficient_evidence": True},
    )
    assert res["status"] == "verification_failed"


def test_invalid_quotation_rejected(isolated_storage, fake_embeddings):
    _, context = _setup_single_pdf_context(isolated_storage, fake_embeddings)
    context[0]["content"] = "Fabricated quotation not on PDF page."
    res = verify_citations(
        context,
        {"source_ids": ["S1"], "sufficient_evidence": True},
    )
    assert res["status"] == "verification_failed"


def test_duplicate_citations_deduplicated(isolated_storage, fake_embeddings):
    _, context = _setup_single_pdf_context(isolated_storage, fake_embeddings)
    res = verify_citations(
        context,
        {"source_ids": ["S1", "S1"], "sufficient_evidence": True},
    )
    assert res["status"] == "quotes_verified"
    assert res["total_citations"] == 1


def test_insufficient_evidence_and_unrelated_question(isolated_storage, fake_embeddings):
    _, context = _setup_single_pdf_context(isolated_storage, fake_embeddings)
    res = verify_citations(
        context,
        {"source_ids": [], "sufficient_evidence": False},
    )
    assert res["status"] == "insufficient_evidence"
    assert res["answer"] == INSUFFICIENT_EVIDENCE_MESSAGE
    assert res["citations"] == []


def test_generated_mode_distinguishes_source_vs_claim_verification(
    isolated_storage,
    fake_embeddings,
):
    _, context = _setup_single_pdf_context(isolated_storage, fake_embeddings)
    res = verify_generated_citations(
        context,
        {
            "answer": "Employees get 20 days of annual leave. [S1]",
            "source_ids": ["S1"],
            "sufficient_evidence": True,
        },
    )
    assert res["status"] == "generated_with_verified_sources"
    assert res["source_verification"] == "verified"
    assert res["claim_verification"] == "unverified_generated_summary"
    assert len(res["citations"]) == 1

    # Fabricated citation in generated mode must also be rejected.
    bad = verify_generated_citations(
        context,
        {
            "answer": "Fake claim [S42]",
            "source_ids": ["S42"],
            "sufficient_evidence": True,
        },
    )
    assert bad["status"] == "verification_failed"


def test_workspace_authorization_blocks_cross_workspace_citation(
    isolated_storage,
    fake_embeddings,
):
    doc, context = _setup_single_pdf_context(isolated_storage, fake_embeddings)
    res = verify_citations(
        context,
        {"source_ids": ["S1"], "sufficient_evidence": True},
        workspace_id="other_workspace",
    )
    assert res["status"] == "verification_failed"
    assert "unauthorized" in res["reason"].lower()
