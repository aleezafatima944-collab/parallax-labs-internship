"""Semantic similarity search over the ChromaDB chunk collection."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from chromadb.api.models.Collection import Collection
    from sentence_transformers import SentenceTransformer


def search(
    collection: Collection,
    model: SentenceTransformer,
    query: str,
    n_results: int = 5,
) -> list[dict[str, Any]]:
    """Return the n_results chunks closest in meaning to the query.

    Each hit is a dict with chunk_id, doc_id, title, chunk_index, distance and text.
    A smaller cosine distance means a more similar chunk.

    Args:
        collection: ChromaDB collection containing embedded document chunks.
        model: SentenceTransformer model used to encode the search query.
        query: Natural-language search query string.
        n_results: Maximum number of nearest chunks to retrieve.

    Returns:
        List of dictionaries representing the top matching chunks.

    Raises:
        ValueError: If ``query`` is empty or contains only whitespace.
    """
    if not query or not query.strip():
        raise ValueError("query must not be empty")
    if collection.count() == 0:
        return []

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    result = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    ids = result["ids"][0]
    documents = result["documents"][0] if result["documents"] else []
    metadatas = result["metadatas"][0] if result["metadatas"] else []
    distances = result["distances"][0] if result["distances"] else []

    hits: list[dict[str, Any]] = []
    for chunk_id, text, meta, distance in zip(
        ids,
        documents,
        metadatas,
        distances,
        strict=True,
    ):
        hits.append(
            {
                "chunk_id": chunk_id,
                "doc_id": meta["doc_id"],
                "title": meta["title"],
                "chunk_index": meta["chunk_index"],
                "distance": distance,
                "text": text,
            }
        )
    return hits
