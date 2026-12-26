"""ChromaDB helpers: a persistent local collection that uses cosine distance."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import chromadb

if TYPE_CHECKING:
    from chromadb.api import ClientAPI
    from chromadb.api.models.Collection import Collection

DB_PATH = Path("data/chroma_db")
COLLECTION_NAME = "wiki_chunks"


def get_client(path: Path | str = DB_PATH) -> ClientAPI:
    """Open (or create) a persistent ChromaDB database on disk.

    Args:
        path: Directory path where ChromaDB stores its persistent files.

    Returns:
        A persistent ChromaDB client instance.
    """
    Path(path).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path))


def get_collection(
    client: ClientAPI | None = None,
    name: str = COLLECTION_NAME,
) -> Collection:
    """Get the chunk collection, creating it with cosine distance if needed.

    Args:
        client: Optional existing ChromaDB client. Creates a default one if ``None``.
        name: Name of the ChromaDB collection to open or create.

    Returns:
        The ChromaDB collection configured with cosine distance.
    """
    active_client = client or get_client()
    return active_client.get_or_create_collection(
        name=name,
        configuration={"hnsw": {"space": "cosine"}},
    )
