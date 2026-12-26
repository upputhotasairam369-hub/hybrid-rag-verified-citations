import os
from typing import Any

import httpx


DEFAULT_BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
PUBLIC_BACKEND_URL = os.getenv("PUBLIC_BACKEND_URL", DEFAULT_BACKEND_URL).rstrip("/")


class BackendAPIError(RuntimeError):
    """Raised when the FastAPI backend returns an error or is unreachable."""

    def __init__(self, message: str, status_code: int | None = None, payload: Any = None):
        super().__init__(message)
        self.status_code = status_code
        self.payload = payload


class BackendClient:
    """Thin HTTP client communicating exclusively with the FastAPI REST API."""

    def __init__(self, base_url: str | None = None):
        self.base_url = (base_url or DEFAULT_BACKEND_URL).rstrip("/")

    def _request(
        self,
        method: str,
        path: str,
        *,
        timeout: float = 30.0,
        **kwargs,
    ) -> httpx.Response:
        url = f"{self.base_url}{path}"
        try:
            response = httpx.request(method, url, timeout=timeout, **kwargs)
        except httpx.TimeoutException as error:
            raise BackendAPIError(
                f"Backend request timed out ({url})."
            ) from error
        except httpx.HTTPError as error:
            raise BackendAPIError(
                f"Cannot reach FastAPI backend at {self.base_url}: {error}"
            ) from error

        if response.status_code >= 400:
            detail = f"HTTP {response.status_code}"
            payload: Any = None
            try:
                payload = response.json()
                if isinstance(payload, dict) and "detail" in payload:
                    detail = str(payload["detail"])
            except ValueError:
                if response.text:
                    detail = response.text
            raise BackendAPIError(
                detail,
                status_code=response.status_code,
                payload=payload,
            )
        return response

    def get_health(self, workspace_id: str = "default") -> dict[str, Any]:
        return self._request(
            "GET",
            "/health",
            params={"workspace_id": workspace_id},
            timeout=5.0,
        ).json()

    def get_ollama_status(self) -> dict[str, Any]:
        return self._request("GET", "/ollama/status", timeout=8.0).json()

    def list_documents(self, workspace_id: str = "default") -> dict[str, Any]:
        return self._request(
            "GET",
            "/documents",
            params={"workspace_id": workspace_id},
            timeout=10.0,
        ).json()

    def upload_pdf(
        self,
        filename: str,
        file_bytes: bytes,
        workspace_id: str = "default",
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/documents/upload",
            files={"file": (filename, file_bytes, "application/pdf")},
            data={"workspace_id": workspace_id},
            timeout=180.0,
        ).json()

    def delete_document(
        self,
        document_id: str,
        workspace_id: str = "default",
    ) -> dict[str, Any]:
        return self._request(
            "DELETE",
            f"/documents/{document_id}",
            params={"workspace_id": workspace_id},
            timeout=30.0,
        ).json()

    def reindex_document(
        self,
        document_id: str,
        workspace_id: str = "default",
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/documents/{document_id}/reindex",
            params={"workspace_id": workspace_id},
            timeout=180.0,
        ).json()

    def get_document_file(
        self,
        document_id: str,
        workspace_id: str = "default",
    ) -> bytes:
        return self._request(
            "GET",
            f"/documents/{document_id}/file",
            params={"workspace_id": workspace_id},
            timeout=30.0,
        ).content

    def get_document_page(
        self,
        document_id: str,
        page_number: int,
        workspace_id: str = "default",
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/documents/{document_id}/pages/{page_number}",
            params={"workspace_id": workspace_id},
            timeout=15.0,
        ).json()

    def get_document_page_preview(
        self,
        document_id: str,
        page_number: int,
        workspace_id: str = "default",
    ) -> bytes:
        return self._request(
            "GET",
            f"/documents/{document_id}/pages/{page_number}/preview",
            params={"workspace_id": workspace_id},
            timeout=20.0,
        ).content

    def ask(
        self,
        *,
        question: str,
        document_ids: list[str],
        top_k: int,
        rerank_k: int,
        candidate_k: int,
        rrf_k: int,
        answer_mode: str,
        workspace_id: str = "default",
    ) -> dict[str, Any]:
        endpoint = "/ask/verified" if answer_mode == "verified" else "/ask"
        return self._request(
            "POST",
            endpoint,
            json={
                "question": question,
                "document_ids": document_ids,
                "top_k": top_k,
                "rerank_k": rerank_k,
                "candidate_k": candidate_k,
                "rrf_k": rrf_k,
                "answer_mode": answer_mode,
                "workspace_id": workspace_id,
            },
            timeout=200.0,
        ).json()

    def build_public_page_url(
        self,
        document_id: str,
        page_number: int,
        workspace_id: str = "default",
    ) -> str:
        return (
            f"{PUBLIC_BACKEND_URL}/documents/{document_id}/file"
            f"?workspace_id={workspace_id}#page={page_number}"
        )
