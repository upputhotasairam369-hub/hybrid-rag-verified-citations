from functools import lru_cache
from typing import Any

from sentence_transformers import SentenceTransformer

from app.core.config import settings


MODEL_NAME = settings.embedding_model_name


@lru_cache(maxsize=1)
def get_embedding_model(model_name: str | None = None) -> SentenceTransformer:
    """Load and cache the SentenceTransformer embedding model."""
    resolved_name = model_name or settings.embedding_model_name
    return SentenceTransformer(resolved_name)


def generate_embeddings(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Generate normalized dense embeddings for chunk dictionaries."""
    if not chunks:
        return []

    model = get_embedding_model()
    texts = [chunk["content"] for chunk in chunks]

    for text in texts:
        token_ids = model.tokenizer(text, truncation=False)["input_ids"]
        if len(token_ids) > model.max_seq_length:
            raise ValueError(
                "Chunk exceeds the embedding model token limit. "
                "Reduce the chunk size."
            )

    embeddings = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    embedded_chunks: list[dict[str, Any]] = []
    for chunk, embedding in zip(chunks, embeddings):
        embedded_chunks.append(
            {
                **chunk,
                "embedding": embedding.tolist(),
                "embedding_dimension": len(embedding),
            }
        )

    return embedded_chunks
