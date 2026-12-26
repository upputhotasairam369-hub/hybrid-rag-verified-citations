import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional fallback if dotenv is absent
    load_dotenv = None


BASE_DIR = Path(__file__).resolve().parents[2]

if load_dotenv is not None:
    env_file = BASE_DIR / ".env"
    if env_file.is_file():
        load_dotenv(dotenv_path=env_file, override=False)


def _resolve_path(env_name: str, default_relative: Path) -> Path:
    raw_value = os.getenv(env_name)
    if not raw_value:
        return default_relative.resolve()
    candidate = Path(raw_value)
    if not candidate.is_absolute():
        candidate = BASE_DIR / candidate
    return candidate.resolve()


@dataclass(frozen=True)
class Settings:
    """Runtime application settings loaded from environment variables."""

    base_dir: Path
    storage_dir: Path
    upload_dir: Path
    chroma_path: Path
    metadata_db_path: Path
    chroma_collection_name: str
    default_workspace_id: str

    max_file_size_mb: int
    max_pdf_pages: int

    chunk_size: int
    chunk_overlap: int

    candidate_k: int
    rerank_k: int
    top_k: int
    rrf_k: int

    embedding_model_name: str
    reranker_model_name: str

    ollama_base_url: str
    ollama_model: str
    ollama_timeout_seconds: int

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024


def load_settings() -> Settings:
    """Construct Settings from the current process environment."""
    storage_dir = _resolve_path("STORAGE_DIR", BASE_DIR / "storage")
    upload_dir = _resolve_path("UPLOAD_DIR", storage_dir / "uploads")
    chroma_path = _resolve_path("CHROMA_PATH", storage_dir / "chroma_db")
    metadata_db_path = _resolve_path(
        "METADATA_DB_PATH",
        storage_dir / "metadata" / "documents.db",
    )

    return Settings(
        base_dir=BASE_DIR,
        storage_dir=storage_dir,
        upload_dir=upload_dir,
        chroma_path=chroma_path,
        metadata_db_path=metadata_db_path,
        chroma_collection_name=os.getenv(
            "CHROMA_COLLECTION_NAME",
            "rag_pdf_documents",
        ),
        default_workspace_id=os.getenv("DEFAULT_WORKSPACE_ID", "default"),
        max_file_size_mb=int(os.getenv("MAX_FILE_SIZE_MB", "25")),
        max_pdf_pages=int(os.getenv("MAX_PDF_PAGES", "200")),
        chunk_size=int(os.getenv("CHUNK_SIZE", "500")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "100")),
        candidate_k=int(os.getenv("CANDIDATE_K", "20")),
        rerank_k=int(os.getenv("RERANK_K", "10")),
        top_k=int(os.getenv("TOP_K", "3")),
        rrf_k=int(os.getenv("RRF_K", "60")),
        embedding_model_name=os.getenv(
            "EMBEDDING_MODEL_NAME",
            "sentence-transformers/all-MiniLM-L6-v2",
        ),
        reranker_model_name=os.getenv(
            "RERANKER_MODEL_NAME",
            "cross-encoder/ms-marco-MiniLM-L6-v2",
        ),
        ollama_base_url=os.getenv(
            "OLLAMA_BASE_URL",
            "http://127.0.0.1:11434",
        ).rstrip("/"),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5:3b"),
        ollama_timeout_seconds=int(
            os.getenv("OLLAMA_TIMEOUT_SECONDS", "180")
        ),
    )


settings = load_settings()


def ensure_storage_directories(active_settings: Settings | None = None) -> None:
    """Create persistent upload, ChromaDB, and metadata directories."""
    cfg = active_settings or settings
    cfg.storage_dir.mkdir(parents=True, exist_ok=True)
    cfg.upload_dir.mkdir(parents=True, exist_ok=True)
    cfg.chroma_path.mkdir(parents=True, exist_ok=True)
    cfg.metadata_db_path.parent.mkdir(parents=True, exist_ok=True)
