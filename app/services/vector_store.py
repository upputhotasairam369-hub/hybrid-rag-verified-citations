from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

import chromadb

from app.core.config import ensure_storage_directories, settings
from app.services.embedding_service import get_embedding_model


COLLECTION_NAME = settings.chroma_collection_name
store_lock = Lock()


@lru_cache(maxsize=4)
def _get_cached_collection(chroma_path_str: str, collection_name: str):
    """Create or open a persistent ChromaDB cosine collection."""
    Path(chroma_path_str).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=chroma_path_str)
    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=None,
        configuration={
            "hnsw": {
                "space": "cosine",
            }
        },
    )


def get_collection(
    chroma_path: Path | None = None,
    collection_name: str | None = None,
):
    """Return the active persistent ChromaDB collection."""
    ensure_storage_directories()
    resolved_path = str((chroma_path or settings.chroma_path).resolve())
    resolved_name = collection_name or settings.chroma_collection_name
    return _get_cached_collection(resolved_path, resolved_name)


def reset_vector_store_cache() -> None:
    """Clear cached ChromaDB collection handles (primarily for tests)."""
    _get_cached_collection.cache_clear()


def _build_where_filter(
    workspace_id: str,
    document_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Build a ChromaDB metadata filter scoped to workspace and optional docs."""
    if document_ids is None:
        return {"workspace_id": workspace_id}

    unique_doc_ids = list(dict.fromkeys(document_ids))
    return {
        "$and": [
            {"workspace_id": workspace_id},
            {"document_id": {"$in": unique_doc_ids}},
        ]
    }


def store_embeddings(
    embedded_chunks: list[dict[str, Any]],
    document_id: str | None = None,
    workspace_id: str | None = None,
) -> dict[str, Any]:
    """Upsert chunks for a single document and prune only that document's stale IDs."""
    if not embedded_chunks:
        raise ValueError("No chunks available for indexing.")

    active_workspace = workspace_id or embedded_chunks[0].get(
        "workspace_id",
        settings.default_workspace_id,
    )
    active_document_id = document_id or embedded_chunks[0]["document_id"]
    collection = get_collection()

    ids: list[str] = []
    documents: list[str] = []
    embeddings: list[list[float]] = []
    metadatas: list[dict[str, Any]] = []

    for chunk in embedded_chunks:
        ids.append(chunk["chunk_id"])
        documents.append(chunk["content"])
        embeddings.append(chunk["embedding"])
        metadatas.append(
            {
                "document_id": chunk["document_id"],
                "workspace_id": chunk.get("workspace_id", active_workspace),
                "source": chunk["source"],
                "file_hash": chunk.get("file_hash", ""),
                "page_number": int(chunk["page_number"]),
                "chunk_index": int(chunk["chunk_index"]),
                "start_line": int(chunk["start_line"]),
                "end_line": int(chunk["end_line"]),
                "start_index": int(chunk["start_index"]),
                "end_index": int(chunk["end_index"]),
                "character_count": int(chunk["character_count"]),
            }
        )

    doc_filter = _build_where_filter(
        workspace_id=active_workspace,
        document_ids=[active_document_id],
    )

    with store_lock:
        existing = collection.get(where=doc_filter, include=[])
        existing_ids = set(existing["ids"])
        current_ids = set(ids)
        stale_ids = list(existing_ids - current_ids)

        collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        if stale_ids:
            collection.delete(ids=stale_ids)

        total_records = collection.count()

    return {
        "message": "Embeddings stored successfully",
        "collection_name": collection.name,
        "document_id": active_document_id,
        "workspace_id": active_workspace,
        "processed_chunks": len(ids),
        "removed_stale_chunks": len(stale_ids),
        "total_records": total_records,
    }


def delete_document_embeddings(
    document_id: str,
    workspace_id: str | None = None,
) -> int:
    """Delete all vector records belonging to a specific document."""
    active_workspace = workspace_id or settings.default_workspace_id
    collection = get_collection()
    doc_filter = _build_where_filter(
        workspace_id=active_workspace,
        document_ids=[document_id],
    )

    with store_lock:
        existing = collection.get(where=doc_filter, include=[])
        ids_to_delete = existing["ids"]
        if ids_to_delete:
            collection.delete(ids=ids_to_delete)
        return len(ids_to_delete)


def get_chunks_from_store(
    workspace_id: str | None = None,
    document_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Fetch stored chunks filtered by workspace and optional document IDs."""
    if document_ids is not None and len(document_ids) == 0:
        return []

    active_workspace = workspace_id or settings.default_workspace_id
    collection = get_collection()
    where_filter = _build_where_filter(
        workspace_id=active_workspace,
        document_ids=document_ids,
    )

    with store_lock:
        records = collection.get(
            where=where_filter,
            include=["documents", "metadatas"],
        )

    chunks: list[dict[str, Any]] = []
    for index, chunk_id in enumerate(records["ids"]):
        chunks.append(
            {
                "chunk_id": chunk_id,
                "content": records["documents"][index],
                "metadata": records["metadatas"][index],
            }
        )

    chunks.sort(
        key=lambda item: (
            item["metadata"].get("source", ""),
            int(item["metadata"].get("page_number", 0)),
            int(item["metadata"].get("chunk_index", 0)),
            item["chunk_id"],
        )
    )
    return chunks


def search_embeddings(
    query: str,
    top_k: int = 3,
    document_ids: list[str] | None = None,
    workspace_id: str | None = None,
) -> list[dict[str, Any]]:
    """Perform cosine similarity search scoped to workspace and selected PDFs."""
    if document_ids is not None and len(document_ids) == 0:
        return []

    active_workspace = workspace_id or settings.default_workspace_id
    collection = get_collection()
    model = get_embedding_model()

    token_ids = model.tokenizer(query, truncation=False)["input_ids"]
    if len(token_ids) > model.max_seq_length:
        raise ValueError("Query exceeds the model token limit.")

    query_embedding = model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    where_filter = _build_where_filter(
        workspace_id=active_workspace,
        document_ids=document_ids,
    )

    with store_lock:
        matching = collection.get(where=where_filter, include=[])
        matching_count = len(matching["ids"])
        if matching_count == 0:
            return []

        results = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, matching_count),
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

    search_results: list[dict[str, Any]] = []
    for index, chunk_id in enumerate(results["ids"][0]):
        distance = float(results["distances"][0][index])
        similarity = 1.0 - distance
        search_results.append(
            {
                "rank": index + 1,
                "chunk_id": chunk_id,
                "content": results["documents"][0][index],
                "metadata": results["metadatas"][0][index],
                "distance": round(distance, 4),
                "similarity_score": round(similarity, 4),
            }
        )

    return search_results


def get_vector_store_stats(workspace_id: str | None = None) -> dict[str, Any]:
    """Return status metadata for the persistent ChromaDB PDF collection."""
    active_workspace = workspace_id or settings.default_workspace_id
    collection = get_collection()
    with store_lock:
        total_records = collection.count()
        workspace_records = len(
            collection.get(
                where={"workspace_id": active_workspace},
                include=[],
            )["ids"]
        )

    return {
        "database": "ChromaDB",
        "collection_name": collection.name,
        "workspace_id": active_workspace,
        "workspace_records": workspace_records,
        "total_records": total_records,
        "storage_type": "Persistent",
        "distance_metric": "cosine",
    }
