from hashlib import sha256
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.services.document_service import (
    DocumentNotFoundError,
    get_document_file_path,
)
from app.services.ollama_service import INSUFFICIENT_EVIDENCE_MESSAGE
from app.services.pdf_loader import (
    PDFValidationError,
    calculate_sha256,
    extract_pdf_page_text,
)


def verify_pdf_chunk(
    evidence: dict[str, Any],
    workspace_id: str | None = None,
) -> dict[str, Any]:
    """Verify retrieved evidence independently against the original PDF page."""
    document_id = evidence.get("document_id")
    source = evidence.get("source")
    page_number = evidence.get("page_number")
    start_index = evidence.get("start_index")
    end_index = evidence.get("end_index")
    retrieved_content = evidence.get("content")
    stored_chunk_id = evidence.get("chunk_id")
    expected_file_hash = evidence.get("file_hash")

    if not isinstance(document_id, str) or not document_id:
        return {"verified": False, "reason": "Missing or invalid document_id."}

    if (
        not isinstance(source, str)
        or not source
        or Path(source).name != source
        or Path(source).suffix.lower() != ".pdf"
    ):
        return {"verified": False, "reason": "Invalid PDF source filename."}

    if not isinstance(retrieved_content, str) or not retrieved_content.strip():
        return {"verified": False, "reason": "Invalid retrieved quotation."}

    if "quote" in evidence and evidence["quote"] != retrieved_content:
        return {
            "verified": False,
            "reason": "Quoted evidence does not match retrieved passage.",
        }

    active_workspace = workspace_id or evidence.get(
        "workspace_id",
        settings.default_workspace_id,
    )

    try:
        record, file_path = get_document_file_path(
            document_id=document_id,
            workspace_id=active_workspace,
        )
    except (DocumentNotFoundError, PDFValidationError):
        return {
            "verified": False,
            "reason": "Original PDF document does not exist or is unauthorized.",
        }

    if record["filename"] != source:
        return {
            "verified": False,
            "reason": "Source filename does not match registered document.",
        }

    try:
        actual_file_hash = calculate_sha256(file_path.read_bytes())
    except OSError:
        return {"verified": False, "reason": "Unable to read original PDF file."}

    if actual_file_hash != record["file_hash"]:
        return {
            "verified": False,
            "reason": "Original PDF file checksum has changed.",
        }

    if expected_file_hash and actual_file_hash != expected_file_hash:
        return {
            "verified": False,
            "reason": "Citation file checksum mismatch.",
        }

    if not isinstance(page_number, int) or isinstance(page_number, bool) or page_number < 1:
        return {"verified": False, "reason": "Invalid PDF page number."}

    try:
        page_text, _ = extract_pdf_page_text(file_path, page_number)
    except PDFValidationError:
        return {
            "verified": False,
            "reason": "Requested PDF page does not exist or cannot be read.",
        }

    if not (
        isinstance(start_index, int)
        and isinstance(end_index, int)
        and not isinstance(start_index, bool)
        and not isinstance(end_index, bool)
        and 0 <= start_index < end_index <= len(page_text)
    ):
        return {"verified": False, "reason": "Invalid character positions."}

    original_evidence = page_text[start_index:end_index]
    if original_evidence != retrieved_content:
        return {
            "verified": False,
            "reason": "Retrieved content does not match the original PDF page.",
        }

    recalculated_chunk_id = sha256(
        f"{document_id}|{page_number}|{start_index}|{original_evidence}".encode(
            "utf-8"
        )
    ).hexdigest()
    if recalculated_chunk_id != stored_chunk_id:
        return {"verified": False, "reason": "Chunk integrity hash check failed."}

    return {
        "verified": True,
        "source_id": evidence["source_id"],
        "document_id": document_id,
        "chunk_id": stored_chunk_id,
        "source": source,
        "page_number": page_number,
        "start_index": start_index,
        "end_index": end_index,
        "quote": original_evidence,
        "dense_score": evidence.get("dense_score"),
        "bm25_score": evidence.get("bm25_score"),
        "rrf_score": evidence.get("rrf_score"),
        "rerank_score": evidence.get("rerank_score"),
    }


def _verify_selected_ids(
    context: list[dict[str, Any]],
    selected_ids: list[str],
    workspace_id: str | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    available_sources = {item["source_id"]: item for item in context}
    unique_ids = list(dict.fromkeys(selected_ids))
    verified_citations: list[dict[str, Any]] = []

    for source_id in unique_ids:
        if source_id not in available_sources:
            return [], "Unknown or fabricated citation ID."

        evidence = available_sources[source_id]
        try:
            verification = verify_pdf_chunk(evidence, workspace_id=workspace_id)
        except (KeyError, TypeError, ValueError):
            return [], "Invalid citation metadata."

        if not verification["verified"]:
            return [], str(verification["reason"])

        verified_citations.append(verification)

    return verified_citations, None


def verify_citations(
    context: list[dict[str, Any]],
    selection: dict[str, Any],
    workspace_id: str | None = None,
) -> dict[str, Any]:
    """Strict Verified Mode: verify selected citations and return exact quotes."""
    if not selection.get("sufficient_evidence") or not selection.get("source_ids"):
        return {
            "status": "insufficient_evidence",
            "answer": INSUFFICIENT_EVIDENCE_MESSAGE,
            "source_verification": "not_applicable",
            "claim_verification": "not_applicable",
            "citations": [],
        }

    verified_citations, failure_reason = _verify_selected_ids(
        context=context,
        selected_ids=selection["source_ids"],
        workspace_id=workspace_id,
    )
    if failure_reason is not None:
        return {
            "status": "verification_failed",
            "answer": None,
            "reason": failure_reason,
            "source_verification": "failed",
            "claim_verification": "failed",
            "citations": [],
        }

    answer_parts = [
        f'{citation["quote"]} [{citation["source_id"]}]'
        for citation in verified_citations
    ]
    return {
        "status": "quotes_verified",
        "answer": "\n\n".join(answer_parts),
        "source_verification": "verified",
        "claim_verification": "extractive_quotes_verified",
        "total_citations": len(verified_citations),
        "citations": verified_citations,
    }


def verify_generated_citations(
    context: list[dict[str, Any]],
    generated: dict[str, Any],
    workspace_id: str | None = None,
) -> dict[str, Any]:
    """Generated Answer Mode: verify cited PDF sources separately from prose claims."""
    answer_text = (generated.get("answer") or "").strip()
    source_ids = generated.get("source_ids") or []

    if (
        not generated.get("sufficient_evidence")
        or not source_ids
        or not answer_text
    ):
        return {
            "status": "insufficient_evidence",
            "answer": INSUFFICIENT_EVIDENCE_MESSAGE,
            "source_verification": "not_applicable",
            "claim_verification": "not_applicable",
            "citations": [],
        }

    verified_citations, failure_reason = _verify_selected_ids(
        context=context,
        selected_ids=source_ids,
        workspace_id=workspace_id,
    )
    if failure_reason is not None:
        return {
            "status": "verification_failed",
            "answer": None,
            "reason": failure_reason,
            "source_verification": "failed",
            "claim_verification": "failed",
            "citations": [],
        }

    return {
        "status": "generated_with_verified_sources",
        "answer": answer_text,
        "source_verification": "verified",
        "claim_verification": "unverified_generated_summary",
        "citations": verified_citations,
    }
