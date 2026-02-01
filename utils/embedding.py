"""
Consolidated embedding utilities.

Provides async and sync functions for getting embeddings from Ollama server.
"""

import asyncio
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import OLLAMA_URL


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
async def get_embedding(
    text: str,
    model: str = "nomic-embed-text",
    ollama_url: str = None
) -> list[float]:
    """
    Get embeddings from Ollama server (async version).

    Args:
        text: The text to embed
        model: The embedding model name
        ollama_url: Override the default Ollama URL

    Returns:
        List of floats representing the embedding vector
    """
    url = ollama_url or OLLAMA_URL
    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            f"{url}/api/embeddings",
            json={
                "model": model,
                "prompt": text,
                "options": {"embedding_only": True}
            }
        )
        response.raise_for_status()
        return response.json()["embedding"]


def get_embedding_sync(
    text: str,
    model: str = "nomic-embed-text",
    ollama_url: str = None
) -> list[float]:
    """
    Get embeddings from Ollama server (synchronous version).

    Args:
        text: The text to embed
        model: The embedding model name
        ollama_url: Override the default Ollama URL

    Returns:
        List of floats representing the embedding vector
    """
    return asyncio.run(get_embedding(text, model, ollama_url))
