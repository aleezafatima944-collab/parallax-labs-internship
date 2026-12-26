"""Embedding helpers that log latency and memory use."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import psutil

if TYPE_CHECKING:
    import numpy as np
    from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def memory_mb() -> float:
    """Return memory used by this Python process, in MB.

    Returns:
        Resident set size (RSS) memory usage in megabytes.
    """
    return float(psutil.Process().memory_info().rss / (1024 * 1024))


def load_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    """Load the sentence-transformers model.

    Args:
        model_name: Hugging Face model identifier to load.

    Returns:
        An initialized ``SentenceTransformer`` model instance.
    """
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def embed_texts(
    model: SentenceTransformer,
    texts: list[str],
    batch_size: int = 64,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Embed texts and return embeddings along with timing and memory statistics.

    Args:
        model: Loaded ``SentenceTransformer`` model used for encoding.
        texts: List of text strings to embed.
        batch_size: Number of texts encoded per batch.

    Returns:
        A tuple of ``(embeddings, stats)`` where ``embeddings`` is a NumPy array
        and ``stats`` records latency and process memory usage.
    """
    memory_before = memory_mb()
    start = time.perf_counter()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    seconds = time.perf_counter() - start
    stats: dict[str, float | int] = {
        "num_texts": len(texts),
        "seconds": seconds,
        "ms_per_text": 1000 * seconds / max(len(texts), 1),
        "texts_per_second": len(texts) / seconds if seconds > 0 else float("inf"),
        "memory_before_mb": memory_before,
        "memory_after_mb": memory_mb(),
    }
    return embeddings, stats
