"""Recursive character chunking for the clean corpus."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
SEPARATORS = ["\n\n", "\n", ". ", " "]


def _split(text: str, max_len: int, separators: list[str]) -> list[str]:
    """Break text into pieces no longer than max_len, preferring natural breaks."""
    if len(text) <= max_len:
        return [text]
    if not separators:
        return [text[i : i + max_len] for i in range(0, len(text), max_len)]

    sep, rest = separators[0], separators[1:]
    parts = text.split(sep)
    pieces: list[str] = []
    for i, part in enumerate(parts):
        if i < len(parts) - 1:
            part += sep
        if len(part) > max_len:
            pieces.extend(_split(part, max_len, rest))
        else:
            pieces.append(part)
    return pieces


def _overlap_tail(text: str, overlap: int) -> str:
    """Return the last `overlap` characters, starting at a word boundary."""
    if overlap <= 0:
        return ""
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1 :] if space != -1 else tail


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split one document into overlapping chunks of at most chunk_size characters.

    Args:
        text: Input document text to split.
        chunk_size: Maximum character length of each output chunk.
        overlap: Number of overlapping characters carried between consecutive chunks.

    Returns:
        List of cleaned, non-empty text chunks.

    Raises:
        ValueError: If ``overlap`` is negative or greater than or equal to ``chunk_size``.
    """
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be at least 0 and smaller than chunk_size")
    if not text or not text.strip():
        return []

    pieces = _split(text, chunk_size - overlap, SEPARATORS)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) > chunk_size:
            chunks.append(current.strip())
            current = _overlap_tail(current, overlap) + piece
        else:
            current += piece
    if current.strip():
        chunks.append(current.strip())
    return chunks


def chunk_documents(
    df: pd.DataFrame,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict[str, str | int]]:
    """Turn a DataFrame of documents into a list of chunk records.

    Args:
        df: DataFrame with ``id``, ``title``, and ``text`` columns.
        chunk_size: Maximum character length of each output chunk.
        overlap: Number of overlapping characters carried between consecutive chunks.

    Returns:
        List of dictionaries containing chunk metadata and text.
    """
    records: list[dict[str, str | int]] = []
    for row in df.itertuples(index=False):
        text_val = str(row.text)
        doc_id = str(row.id)
        title = str(row.title)
        for i, chunk in enumerate(chunk_text(text_val, chunk_size, overlap)):
            records.append(
                {
                    "chunk_id": f"{doc_id}_{i}",
                    "doc_id": doc_id,
                    "title": title,
                    "chunk_index": i,
                    "text": chunk,
                }
            )
    return records
