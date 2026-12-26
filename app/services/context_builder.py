from typing import Any


def build_context(retrieved_chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Format reranked PDF chunks into labeled evidence passages (S1, S2, ...)."""
    context: list[dict[str, Any]] = []

    for index, chunk in enumerate(retrieved_chunks, start=1):
        metadata = chunk["metadata"]
        context.append(
            {
                "source_id": f"S{index}",
                "document_id": metadata["document_id"],
                "workspace_id": metadata.get("workspace_id", "default"),
                "chunk_id": chunk["chunk_id"],
                "source": metadata["source"],
                "file_hash": metadata.get("file_hash", ""),
                "page_number": int(metadata["page_number"]),
                "start_index": int(metadata["start_index"]),
                "end_index": int(metadata["end_index"]),
                "start_line": int(metadata["start_line"]),
                "end_line": int(metadata["end_line"]),
                "content": chunk["content"],
                "dense_score": chunk.get("dense_score"),
                "bm25_score": chunk.get("bm25_score"),
                "rrf_score": chunk.get("rrf_score"),
                "rerank_score": chunk.get("rerank_score"),
            }
        )

    return context
