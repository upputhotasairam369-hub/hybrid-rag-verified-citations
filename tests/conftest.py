from pathlib import Path
import sys

import pymupdf
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.core import config
from app.services.bm25_service import invalidate_bm25_cache
from app.services.document_service import init_document_registry
from app.services.vector_store import reset_vector_store_cache


def make_synthetic_pdf_bytes(
    pages: list[str],
    *,
    encrypt_password: str | None = None,
) -> bytes:
    """Create a synthetic in-memory PDF with PyMuPDF for automated testing."""
    doc = pymupdf.open()
    for page_text in pages:
        page = doc.new_page()
        if page_text:
            page.insert_text((72, 72), page_text, fontsize=11)

    if encrypt_password:
        raw = doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw=encrypt_password,
            user_pw=encrypt_password,
        )
    else:
        raw = doc.tobytes()
    doc.close()
    return raw


def make_scanned_blank_pdf_bytes(num_pages: int = 2) -> bytes:
    """Create a PDF containing pages with vector/blank content and zero extractable text."""
    doc = pymupdf.open()
    for _ in range(num_pages):
        page = doc.new_page()
        page.draw_rect(pymupdf.Rect(50, 50, 200, 200), color=(0, 0, 0))
    raw = doc.tobytes()
    doc.close()
    return raw


@pytest.fixture()
def isolated_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point all persistent app paths to an isolated temp directory per test."""
    storage_dir = tmp_path / "storage"
    upload_dir = storage_dir / "uploads"
    chroma_path = storage_dir / "chroma_db"
    metadata_db_path = storage_dir / "metadata" / "documents.db"

    monkeypatch.setenv("STORAGE_DIR", str(storage_dir))
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("CHROMA_PATH", str(chroma_path))
    monkeypatch.setenv("METADATA_DB_PATH", str(metadata_db_path))

    new_settings = config.load_settings()
    monkeypatch.setattr(config, "settings", new_settings)

    # Update modules that imported settings by reference.
    import app.api.chat as chat_api
    import app.api.health as health_api
    import app.services.bm25_service as bm25_svc
    import app.services.citation_service as cit_svc
    import app.services.document_service as doc_svc
    import app.services.hybrid_search as hybrid_svc
    import app.services.ollama_service as ollama_svc
    import app.services.reranker_service as rerank_svc
    import app.services.text_chunker as chunker_svc
    import app.services.vector_store as vs_svc

    for mod in (
        chat_api,
        health_api,
        bm25_svc,
        cit_svc,
        doc_svc,
        hybrid_svc,
        ollama_svc,
        rerank_svc,
        chunker_svc,
        vs_svc,
    ):
        monkeypatch.setattr(mod, "settings", new_settings, raising=False)

    reset_vector_store_cache()
    invalidate_bm25_cache()
    config.ensure_storage_directories(new_settings)
    init_document_registry()

    yield new_settings

    reset_vector_store_cache()
    invalidate_bm25_cache()


@pytest.fixture()
def fake_embeddings(monkeypatch: pytest.MonkeyPatch):
    """Deterministic lightweight 4D embeddings for fast offline unit/API tests."""

    def _embed_text(text: str) -> list[float]:
        lowered = text.lower()
        vec = [
            float(lowered.count("leave") + lowered.count("vacation") + 0.1),
            float(lowered.count("vpn") + lowered.count("remote") + 0.1),
            float(lowered.count("security") + lowered.count("password") + 0.1),
            float(len(lowered) % 17 + 0.5),
        ]
        norm = sum(x * x for x in vec) ** 0.5
        return [x / norm for x in vec]

    class _FakeTokenizer:
        def __call__(self, text: str, *args, **kwargs):
            if args:
                combined = f"{text} {args[0]}"
            else:
                combined = text
            return {"input_ids": combined.split()}

    class _FakeEmbeddingModel:
        max_seq_length = 256
        tokenizer = _FakeTokenizer()

        def encode(self, inputs, **kwargs):
            import numpy as np

            if isinstance(inputs, str):
                return np.array(_embed_text(inputs), dtype=float)
            return np.array([_embed_text(item) for item in inputs], dtype=float)

        def get_sentence_embedding_dimension(self):
            return 4

    fake_model = _FakeEmbeddingModel()

    import app.services.embedding_service as emb_svc
    import app.services.vector_store as vs_svc

    monkeypatch.setattr(emb_svc, "get_embedding_model", lambda *a, **kw: fake_model)
    monkeypatch.setattr(vs_svc, "get_embedding_model", lambda *a, **kw: fake_model)
    return fake_model
