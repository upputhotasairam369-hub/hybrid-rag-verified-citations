import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

from app.core.config import ensure_storage_directories, settings
from app.services.bm25_service import invalidate_bm25_cache
from app.services.embedding_service import generate_embeddings
from app.services.pdf_loader import (
    PDFOCRRequiredError,
    PDFValidationError,
    calculate_sha256,
    extract_pdf_page_text,
    extract_pdf_pages_from_file,
    validate_and_extract_pdf_bytes,
)
from app.services.text_chunker import chunk_documents
from app.services.vector_store import (
    delete_document_embeddings,
    store_embeddings,
)


WORKSPACE_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_registry_lock = RLock()


class DocumentNotFoundError(LookupError):
    """Raised when a document ID does not exist in the active workspace."""


class DuplicateDocumentError(ValueError):
    """Raised when an identical PDF file hash already exists in a workspace."""

    def __init__(self, message: str, existing_document_id: str, existing_filename: str):
        super().__init__(message)
        self.existing_document_id = existing_document_id
        self.existing_filename = existing_filename


def sanitize_workspace_id(workspace_id: str | None) -> str:
    """Validate and normalize a workspace identifier."""
    candidate = (workspace_id or settings.default_workspace_id).strip()
    if not WORKSPACE_PATTERN.fullmatch(candidate):
        raise PDFValidationError(
            "Invalid workspace_id. Use 1-64 alphanumeric, '-' or '_' characters.",
            status_code=400,
        )
    return candidate


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _get_connection():
    ensure_storage_directories()
    conn = sqlite3.connect(str(settings.metadata_db_path), timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_document_registry() -> None:
    """Create SQLite schema for persistent PDF metadata and status tracking."""
    with _registry_lock, _get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                document_id TEXT PRIMARY KEY,
                workspace_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                stored_rel_path TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                page_count INTEGER NOT NULL,
                extractable_pages INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                ocr_required INTEGER NOT NULL DEFAULT 0,
                error_message TEXT,
                uploaded_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(workspace_id, file_hash)
            )
            """
        )


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "document_id": row["document_id"],
        "workspace_id": row["workspace_id"],
        "filename": row["filename"],
        "stored_rel_path": row["stored_rel_path"],
        "file_hash": row["file_hash"],
        "file_size_bytes": int(row["file_size_bytes"]),
        "page_count": int(row["page_count"]),
        "extractable_pages": int(row["extractable_pages"]),
        "chunk_count": int(row["chunk_count"]),
        "status": row["status"],
        "ocr_required": bool(row["ocr_required"]),
        "error_message": row["error_message"],
        "uploaded_at": row["uploaded_at"],
        "updated_at": row["updated_at"],
    }


def _resolve_stored_file_path(stored_rel_path: str) -> Path:
    base_uploads = settings.upload_dir.resolve()
    candidate = (base_uploads / stored_rel_path).resolve()
    if base_uploads not in candidate.parents:
        raise PDFValidationError("Invalid stored document path.", status_code=400)
    return candidate


def upload_and_index_pdf(
    file_bytes: bytes,
    filename: str | None,
    workspace_id: str | None = None,
) -> dict[str, Any]:
    """Validate, persist, chunk, embed, and index an uploaded PDF document."""
    init_document_registry()
    active_workspace = sanitize_workspace_id(workspace_id)

    extraction = validate_and_extract_pdf_bytes(
        file_bytes=file_bytes,
        filename=filename,
        max_file_size_bytes=settings.max_file_size_bytes,
        max_pdf_pages=settings.max_pdf_pages,
    )

    with _registry_lock, _get_connection() as conn:
        existing = conn.execute(
            """
            SELECT document_id, filename
            FROM documents
            WHERE workspace_id = ? AND file_hash = ?
            """,
            (active_workspace, extraction.file_hash),
        ).fetchone()

        if existing is not None:
            raise DuplicateDocumentError(
                f"Duplicate PDF detected: '{existing['filename']}' is already "
                f"uploaded in workspace '{active_workspace}' "
                f"(document_id={existing['document_id']}).",
                existing_document_id=existing["document_id"],
                existing_filename=existing["filename"],
            )

    document_id = str(uuid4())
    rel_path = f"{active_workspace}/{document_id}.pdf"
    target_path = _resolve_stored_file_path(rel_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_bytes(file_bytes)

    now = _utc_now_iso()

    try:
        page_docs = [
            {
                "document_id": document_id,
                "workspace_id": active_workspace,
                "source": extraction.filename,
                "file_hash": extraction.file_hash,
                "page_number": page.page_number,
                "content": page.content,
            }
            for page in extraction.pages
            if page.content.strip()
        ]

        chunks = chunk_documents(
            documents=page_docs,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        if not chunks:
            raise PDFOCRRequiredError(
                "No indexable text chunks could be extracted from this PDF.",
                page_count=extraction.page_count,
            )

        embedded_chunks = generate_embeddings(chunks)
        store_embeddings(
            embedded_chunks=embedded_chunks,
            document_id=document_id,
            workspace_id=active_workspace,
        )
        invalidate_bm25_cache()

        with _registry_lock, _get_connection() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    document_id, workspace_id, filename, stored_rel_path,
                    file_hash, file_size_bytes, page_count, extractable_pages,
                    chunk_count, status, ocr_required, error_message,
                    uploaded_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    active_workspace,
                    extraction.filename,
                    rel_path,
                    extraction.file_hash,
                    extraction.file_size_bytes,
                    extraction.page_count,
                    extraction.extractable_pages,
                    len(embedded_chunks),
                    "indexed",
                    0,
                    None,
                    now,
                    now,
                ),
            )
    except Exception:
        # Roll back partial file or vector storage if ingestion fails.
        delete_document_embeddings(document_id, workspace_id=active_workspace)
        if target_path.exists():
            target_path.unlink()
        raise

    return get_document(document_id, workspace_id=active_workspace)


def list_documents(workspace_id: str | None = None) -> list[dict[str, Any]]:
    """List all registered PDF documents for the requested workspace."""
    init_document_registry()
    active_workspace = sanitize_workspace_id(workspace_id)
    with _registry_lock, _get_connection() as conn:
        rows = conn.execute(
            """
            SELECT * FROM documents
            WHERE workspace_id = ?
            ORDER BY uploaded_at DESC, filename ASC
            """,
            (active_workspace,),
        ).fetchall()
    return [_row_to_dict(row) for row in rows]


def get_document(
    document_id: str,
    workspace_id: str | None = None,
) -> dict[str, Any]:
    """Fetch a single document record scoped to its workspace."""
    init_document_registry()
    active_workspace = sanitize_workspace_id(workspace_id)
    with _registry_lock, _get_connection() as conn:
        row = conn.execute(
            """
            SELECT * FROM documents
            WHERE document_id = ? AND workspace_id = ?
            """,
            (document_id, active_workspace),
        ).fetchone()
    if row is None:
        raise DocumentNotFoundError(
            f"Document '{document_id}' not found in workspace '{active_workspace}'."
        )
    return _row_to_dict(row)


def get_document_file_path(
    document_id: str,
    workspace_id: str | None = None,
) -> tuple[dict[str, Any], Path]:
    """Resolve and verify the on-disk PDF path for an authorized document."""
    record = get_document(document_id, workspace_id=workspace_id)
    file_path = _resolve_stored_file_path(record["stored_rel_path"])
    if not file_path.is_file():
        raise DocumentNotFoundError(
            f"Original PDF file for document '{document_id}' is missing from storage."
        )
    return record, file_path


def get_document_page(
    document_id: str,
    page_number: int,
    workspace_id: str | None = None,
) -> dict[str, Any]:
    """Extract and return text for a specific 1-indexed page of an uploaded PDF."""
    record, file_path = get_document_file_path(document_id, workspace_id=workspace_id)
    page_text, total_pages = extract_pdf_page_text(file_path, page_number)
    return {
        "document_id": record["document_id"],
        "workspace_id": record["workspace_id"],
        "filename": record["filename"],
        "page_number": page_number,
        "total_pages": total_pages,
        "content": page_text,
    }


def delete_document(
    document_id: str,
    workspace_id: str | None = None,
) -> dict[str, Any]:
    """Delete a PDF document, its vector chunks, and invalidate BM25 cache."""
    record = get_document(document_id, workspace_id=workspace_id)
    active_workspace = record["workspace_id"]

    removed_chunks = delete_document_embeddings(
        document_id=document_id,
        workspace_id=active_workspace,
    )
    invalidate_bm25_cache()

    file_path = _resolve_stored_file_path(record["stored_rel_path"])
    if file_path.is_file():
        file_path.unlink()

    with _registry_lock, _get_connection() as conn:
        conn.execute(
            """
            DELETE FROM documents
            WHERE document_id = ? AND workspace_id = ?
            """,
            (document_id, active_workspace),
        )

    return {
        "message": "Document deleted successfully.",
        "document_id": document_id,
        "workspace_id": active_workspace,
        "removed_chunks": removed_chunks,
    }


def reindex_document(
    document_id: str,
    workspace_id: str | None = None,
) -> dict[str, Any]:
    """Re-extract, re-chunk, and re-embed an already uploaded PDF document."""
    record, file_path = get_document_file_path(document_id, workspace_id=workspace_id)
    active_workspace = record["workspace_id"]
    current_hash = calculate_sha256(file_path.read_bytes())

    pages = extract_pdf_pages_from_file(file_path)
    extractable_pages = sum(1 for page in pages if page.content.strip())
    if extractable_pages == 0:
        delete_document_embeddings(document_id, workspace_id=active_workspace)
        invalidate_bm25_cache()
        with _registry_lock, _get_connection() as conn:
            conn.execute(
                """
                UPDATE documents
                SET status = ?, ocr_required = 1, chunk_count = 0,
                    error_message = ?, updated_at = ?
                WHERE document_id = ? AND workspace_id = ?
                """,
                (
                    "ocr_required",
                    "No extractable text layer found during reindex. OCR required.",
                    _utc_now_iso(),
                    document_id,
                    active_workspace,
                ),
            )
        raise PDFOCRRequiredError(
            "No extractable text layer found during reindex. OCR is required.",
            page_count=len(pages),
        )

    page_docs = [
        {
            "document_id": document_id,
            "workspace_id": active_workspace,
            "source": record["filename"],
            "file_hash": current_hash,
            "page_number": page.page_number,
            "content": page.content,
        }
        for page in pages
        if page.content.strip()
    ]

    chunks = chunk_documents(
        documents=page_docs,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    embedded_chunks = generate_embeddings(chunks)
    store_result = store_embeddings(
        embedded_chunks=embedded_chunks,
        document_id=document_id,
        workspace_id=active_workspace,
    )
    invalidate_bm25_cache()

    with _registry_lock, _get_connection() as conn:
        conn.execute(
            """
            UPDATE documents
            SET file_hash = ?, page_count = ?, extractable_pages = ?,
                chunk_count = ?, status = ?, ocr_required = 0,
                error_message = NULL, updated_at = ?
            WHERE document_id = ? AND workspace_id = ?
            """,
            (
                current_hash,
                len(pages),
                extractable_pages,
                len(embedded_chunks),
                "indexed",
                _utc_now_iso(),
                document_id,
                active_workspace,
            ),
        )

    updated = get_document(document_id, workspace_id=active_workspace)
    return {
        "message": "Document reindexed successfully.",
        "document": updated,
        "removed_stale_chunks": store_result["removed_stale_chunks"],
    }


def resolve_selected_document_ids(
    document_ids: list[str] | None,
    workspace_id: str | None = None,
) -> tuple[str, list[str]]:
    """Validate and resolve selected document IDs within a workspace."""
    active_workspace = sanitize_workspace_id(workspace_id)
    docs = list_documents(workspace_id=active_workspace)
    indexed_ids = [doc["document_id"] for doc in docs if doc["status"] == "indexed"]
    indexed_set = set(indexed_ids)

    if document_ids is None:
        return active_workspace, indexed_ids

    unique_requested = list(dict.fromkeys(document_ids))
    for doc_id in unique_requested:
        if doc_id not in indexed_set:
            raise DocumentNotFoundError(
                f"Document '{doc_id}' is not indexed or does not belong to workspace '{active_workspace}'."
            )

    return active_workspace, unique_requested
