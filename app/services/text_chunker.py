from hashlib import sha256
from typing import Any, Callable

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings


DEFAULT_SEPARATORS = ["\n\n", "\n", " ", ""]


def _default_token_counter(text: str) -> int:
    """Count embedding tokens lazily via the cached SentenceTransformer model."""
    from app.services.embedding_service import get_embedding_model

    model = get_embedding_model()
    return len(model.tokenizer(text, truncation=False)["input_ids"])


def _default_max_tokens() -> int:
    """Return the embedding model's maximum sequence length."""
    from app.services.embedding_service import get_embedding_model

    return int(get_embedding_model().max_seq_length)


def _split_oversized_slice(
    text_slice: str,
    base_start_index: int,
    chunk_overlap: int,
    separators: list[str],
    max_tokens: int,
    token_counter: Callable[[str], int],
) -> list[tuple[str, int]]:
    """Recursively split a text slice until every piece fits within max_tokens."""
    if token_counter(text_slice) <= max_tokens:
        return [(text_slice, base_start_index)]

    # Prevent infinite recursion on single-character edge cases.
    if len(text_slice) <= 16:
        raise ValueError(
            "Unable to split chunk below the embedding model token limit."
        )

    smaller_size = max(16, len(text_slice) // 2)
    smaller_overlap = min(chunk_overlap, max(0, smaller_size // 5))
    sub_splitter = RecursiveCharacterTextSplitter(
        chunk_size=smaller_size,
        chunk_overlap=smaller_overlap,
        length_function=len,
        separators=separators,
        add_start_index=True,
    )
    sub_docs = sub_splitter.create_documents(texts=[text_slice])

    # Fallback hard split by characters if separators cannot reduce size further.
    if len(sub_docs) <= 1:
        midpoint = len(text_slice) // 2
        left_slice = text_slice[:midpoint]
        right_slice = text_slice[midpoint:]
        pieces: list[tuple[str, int]] = []
        if left_slice.strip():
            pieces.extend(
                _split_oversized_slice(
                    left_slice,
                    base_start_index,
                    chunk_overlap,
                    separators,
                    max_tokens,
                    token_counter,
                )
            )
        if right_slice.strip():
            pieces.extend(
                _split_oversized_slice(
                    right_slice,
                    base_start_index + midpoint,
                    chunk_overlap,
                    separators,
                    max_tokens,
                    token_counter,
                )
            )
        return pieces

    pieces = []
    for sub_doc in sub_docs:
        sub_text = sub_doc.page_content
        sub_start = sub_doc.metadata["start_index"]
        if sub_start < 0:
            raise ValueError("Unable to verify sub-chunk start index.")
        pieces.extend(
            _split_oversized_slice(
                sub_text,
                base_start_index + sub_start,
                chunk_overlap,
                separators,
                max_tokens,
                token_counter,
            )
        )
    return pieces


def chunk_documents(
    documents: list[dict[str, Any]],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    separators: list[str] | None = None,
    max_tokens: int | None = None,
    token_counter: Callable[[str], int] | None = None,
) -> list[dict[str, Any]]:
    """Split page-level documents into verified chunks respecting token limits."""
    resolved_size = chunk_size if chunk_size is not None else settings.chunk_size
    resolved_overlap = (
        chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
    )
    if resolved_overlap >= resolved_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    active_separators = separators or DEFAULT_SEPARATORS
    counter_fn = token_counter or _default_token_counter
    token_limit = (
        max_tokens if max_tokens is not None else _default_max_tokens()
    )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=resolved_size,
        chunk_overlap=resolved_overlap,
        length_function=len,
        separators=active_separators,
        add_start_index=True,
    )

    chunks: list[dict[str, Any]] = []
    per_doc_chunk_counter: dict[str, int] = {}

    for document in documents:
        source = document["source"]
        content = document["content"]
        document_id = document.get("document_id", source)
        workspace_id = document.get("workspace_id", settings.default_workspace_id)
        file_hash = document.get("file_hash", "")
        page_number = int(document.get("page_number", 1))

        if page_number < 1:
            raise ValueError(f"Invalid page_number {page_number} for {source}.")

        if not content.strip():
            continue

        split_documents = text_splitter.create_documents(texts=[content])

        for split_doc in split_documents:
            raw_text = split_doc.page_content
            raw_start = split_doc.metadata["start_index"]
            if raw_start < 0 or content[raw_start : raw_start + len(raw_text)] != raw_text:
                raise ValueError(
                    f"Unable to verify chunk location in {source} page {page_number}"
                )

            bounded_slices = _split_oversized_slice(
                text_slice=raw_text,
                base_start_index=raw_start,
                chunk_overlap=resolved_overlap,
                separators=active_separators,
                max_tokens=token_limit,
                token_counter=counter_fn,
            )

            for chunk_text, start_index in bounded_slices:
                if not chunk_text.strip():
                    continue

                end_index = start_index + len(chunk_text)
                if start_index < 0 or content[start_index:end_index] != chunk_text:
                    raise ValueError(
                        f"Unable to verify chunk location in {source} page {page_number}"
                    )

                next_index = per_doc_chunk_counter.get(document_id, 0) + 1
                per_doc_chunk_counter[document_id] = next_index

                start_line = content.count("\n", 0, start_index) + 1
                end_line = content.count("\n", 0, end_index) + 1

                chunk_id = sha256(
                    f"{document_id}|{page_number}|{start_index}|{chunk_text}".encode(
                        "utf-8"
                    )
                ).hexdigest()

                chunks.append(
                    {
                        "document_id": document_id,
                        "workspace_id": workspace_id,
                        "chunk_id": chunk_id,
                        "source": source,
                        "file_hash": file_hash,
                        "page_number": page_number,
                        "chunk_index": next_index,
                        "start_line": start_line,
                        "end_line": end_line,
                        "start_index": start_index,
                        "end_index": end_index,
                        "character_count": len(chunk_text),
                        "content": chunk_text,
                    }
                )

    return chunks
