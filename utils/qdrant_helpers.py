"""
Qdrant helper utilities for collection management and common operations.
"""

from typing import Any, Optional

from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

from config.settings import QDRANT_URL, QDRANT_API_KEY


def get_qdrant_client(url: str = None, api_key: str = None, timeout: int = 60) -> QdrantClient:
    """
    Get a configured Qdrant client.

    Args:
        url: Qdrant server URL (defaults to QDRANT_URL from settings)
        api_key: Qdrant API key (defaults to QDRANT_API_KEY from settings)
        timeout: Request timeout in seconds

    Returns:
        Configured QdrantClient instance
    """
    return QdrantClient(
        url=url or QDRANT_URL,
        api_key=api_key or QDRANT_API_KEY,
        timeout=timeout
    )


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int = 768,
    distance: Distance = Distance.COSINE,
    vectors_config: dict = None
) -> bool:
    """
    Ensure a collection exists, creating it if necessary.

    Args:
        client: Qdrant client instance
        collection_name: Name of the collection
        vector_size: Size of the vectors (used if vectors_config not provided)
        distance: Distance metric for similarity
        vectors_config: Optional custom vectors configuration

    Returns:
        True if collection was created, False if it already existed
    """
    collections = client.get_collections()
    existing_names = [c.name for c in collections.collections]

    if collection_name in existing_names:
        return False

    if vectors_config:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=vectors_config
        )
    else:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=distance)
        )

    return True


def scroll_all(
    client: QdrantClient,
    collection_name: str,
    batch_size: int = 1000,
    with_payload: bool = True,
    with_vectors: bool = False
) -> list:
    """
    Scroll through all points in a collection.

    Args:
        client: Qdrant client instance
        collection_name: Name of the collection
        batch_size: Number of points to fetch per request
        with_payload: Whether to include payload
        with_vectors: Whether to include vectors

    Returns:
        List of all points in the collection
    """
    all_points = []
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=batch_size,
            offset=offset,
            with_payload=with_payload,
            with_vectors=with_vectors
        )

        all_points.extend(points)

        if offset is None:
            break

    return all_points
