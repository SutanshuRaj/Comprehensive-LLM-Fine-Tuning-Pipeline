"""
Unified vector search client for Qdrant.

Unified vector search client for Qdrant collections.
"""

from typing import Any, Optional

from qdrant_client import QdrantClient
from qdrant_client.http.models import NamedVector

from config.settings import QDRANT_URL, QDRANT_API_KEY
from utils.embedding import get_embedding


class VectorSearch:
    """Unified vector search client for Qdrant collections."""

    def __init__(
        self,
        collection_name: str,
        vector_name: str = "nomic-embed-text",
        qdrant_url: str = None,
        qdrant_api_key: str = None,
        embedding_model: str = "nomic-embed-text"
    ):
        """
        Initialize vector search client.

        Args:
            collection_name: Name of the Qdrant collection to search
            vector_name: Name of the vector field in Qdrant
            qdrant_url: Qdrant server URL (defaults to settings)
            qdrant_api_key: Qdrant API key (defaults to settings)
            embedding_model: Model to use for generating query embeddings
        """
        self.client = QdrantClient(
            url=qdrant_url or QDRANT_URL,
            api_key=qdrant_api_key or QDRANT_API_KEY
        )
        self.collection_name = collection_name
        self.vector_name = vector_name
        self.embedding_model = embedding_model

    async def search(
        self,
        query: str,
        limit: int = 5,
        score_threshold: float = 0.7,
        payload_fields: Optional[list[str]] = None
    ) -> list[dict[str, Any]]:
        """
        Perform vector similarity search.

        Args:
            query: Search query text
            limit: Maximum number of results to return
            score_threshold: Minimum similarity score (0-1)
            payload_fields: Specific payload fields to return (None for all)

        Returns:
            List of results with scores and payloads
        """
        query_vector = await get_embedding(query, model=self.embedding_model)

        named_vector = NamedVector(
            name=self.vector_name,
            vector=query_vector
        )

        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=named_vector,
            limit=limit,
            score_threshold=score_threshold
        )

        return self._format_results(results, payload_fields)

    def search_with_vector(
        self,
        query_vector: list[float],
        limit: int = 5,
        score_threshold: float = 0.7,
        payload_fields: Optional[list[str]] = None
    ) -> list[dict[str, Any]]:
        """
        Perform vector similarity search with a pre-computed vector.

        Args:
            query_vector: Pre-computed query embedding
            limit: Maximum number of results to return
            score_threshold: Minimum similarity score (0-1)
            payload_fields: Specific payload fields to return (None for all)

        Returns:
            List of results with scores and payloads
        """
        named_vector = NamedVector(
            name=self.vector_name,
            vector=query_vector
        )

        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=named_vector,
            limit=limit,
            score_threshold=score_threshold
        )

        return self._format_results(results, payload_fields)

    def _format_results(
        self,
        results: list,
        payload_fields: Optional[list[str]] = None
    ) -> list[dict[str, Any]]:
        """Format search results into a consistent structure."""
        formatted = []
        for hit in results:
            result = {
                "score": hit.score,
                "id": hit.id
            }
            if payload_fields:
                result["payload"] = {k: hit.payload.get(k) for k in payload_fields}
            else:
                result["payload"] = hit.payload
            formatted.append(result)
        return formatted

    def scroll_all(
        self,
        batch_size: int = 1000,
        with_payload: bool = True,
        with_vectors: bool = False
    ) -> list:
        """
        Scroll through all points in the collection.

        Args:
            batch_size: Number of points to fetch per request
            with_payload: Whether to include payload
            with_vectors: Whether to include vectors

        Returns:
            List of all points in the collection
        """
        all_points = []
        offset = None

        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=batch_size,
                offset=offset,
                with_payload=with_payload,
                with_vectors=with_vectors
            )

            all_points.extend(points)

            if offset is None:
                break

        return all_points
