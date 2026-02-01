import json
import asyncio
import aiofiles
import httpx
import logging
import os
import uuid
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.http import models
from tqdm.asyncio import tqdm

# Setup logging
import sys

# Define a custom formatter that highlights warnings
class WarningHighlightFormatter(logging.Formatter):
    def format(self, record):
        # Get the original formatted message
        message = super().format(record)
        
        # Highlight warnings
        if record.levelno == logging.WARNING:
            return f"\033[33m{message}\033[0m"  # Yellow for warnings
        elif record.levelno >= logging.ERROR:
            return f"\033[31m{message}\033[0m"  # Red for errors
        return message

# Configure the root logger
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(WarningHighlightFormatter('%(asctime)s - %(levelname)s - %(message)s'))
logging.root.setLevel(logging.INFO)
logging.root.addHandler(handler)
logger = logging.getLogger(__name__)

from config.settings import QDRANT_URL as _QDRANT_URL, QDRANT_API_KEY as _QDRANT_API_KEY, OLLAMA_URL as _OLLAMA_URL


class SummaryEmbedder:
    def __init__(self,
                 input_files: List[str],
                 ollama_url: str = None,
                 qdrant_url: str = None,
                 qdrant_api_key: str = None,
                 collection_name: str = "training_data",
                 batch_size: int = 10):
        """
        Initialize the summary embedder using Ollama local server.

        Args:
            input_files: List of paths to JSON files with conversation data
            ollama_url: URL for local Ollama server
            qdrant_url: URL for Qdrant database
            qdrant_api_key: API key for Qdrant
            collection_name: Name of the Qdrant collection
            batch_size: Number of summaries to process in each batch
        """
        self.input_files = input_files
        self.ollama_url = ollama_url or _OLLAMA_URL
        self.qdrant_url = qdrant_url or _QDRANT_URL
        self.qdrant_api_key = qdrant_api_key or _QDRANT_API_KEY
        self.collection_name = collection_name
        self.batch_size = batch_size
        
        # Initialize Qdrant client
        self.qdrant_client = QdrantClient(url=self.qdrant_url, api_key=self.qdrant_api_key)
        
        # Initialize HTTP client for API calls
        self.http_client = None
        
        # Counting variables for reporting
        self.total_items = 0
        self.processed_items = 0
        self.failed_items = 0
        
    async def load_data(self, file_path: str) -> List[Dict[str, Any]]:
        """Load conversation data from JSON file"""
        try:
            async with aiofiles.open(file_path, 'r', encoding='utf-8') as f:
                content = await f.read()
                # Make sure data is a valid JSON array
                if not content.strip().startswith('['):
                    content = f"[{content}]"
                return json.loads(content)
        except Exception as e:
            # Fallback to synchronous reading if aiofiles fails
            logger.warning(f"Async file read failed: {e}. Using synchronous file reading.")
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                # Make sure data is a valid JSON array
                if not content.strip().startswith('['):
                    content = f"[{content}]"
                return json.loads(content)
    
    async def get_embedding(self, text: str) -> List[float]:
        """Get embedding from Ollama local server for a text using nomic-embed-text model"""
        if not text:
            logger.warning("Empty text provided for embedding. Returning empty embedding.")
            return []
        
        # API endpoint for Ollama embeddings
        url = f"{self.ollama_url}/api/embeddings"
        
        # Request payload for Ollama
        payload = {
            "model": "nomic-embed-text",
            "prompt": text
        }
        
        try:
            # Make API call to Ollama to get embedding
            response = await self.http_client.post(url, json=payload)
            response.raise_for_status()  # Raise exception for HTTP errors
            
            # Parse response from Ollama
            data = response.json()
            
            # Extract embedding
            embedding = data.get("embedding", [])
            
            if not embedding:
                logger.warning("No embedding returned from Ollama")
                
            return embedding
        except Exception as e:
            logger.error(f"Error getting embedding from Ollama: {str(e)}")
            # Return empty embedding in case of error
            return []
    
    async def process_batch(self, items: List[Dict[str, Any]]) -> None:
        """Process a batch of items: get embeddings and upsert to Qdrant"""
        # Prepare points for Qdrant
        points = []
        
        for item in items:
            try:
                # Extract summary
                summary = item.get("summary", "")
                
                if not summary:
                    logger.warning(f"Item has no summary field, skipping")
                    self.failed_items += 1
                    continue
                
                # Get embedding for summary
                embedding = await self.get_embedding(summary)
                
                if not embedding:
                    logger.warning(f"Failed to get embedding for summary (first 100 chars): {summary[:100]}...")
                    self.failed_items += 1
                    continue
                
                # Generate a unique ID for the point
                point_id = str(uuid.uuid4())
                
                # Extract metadata based on different possible structures
                # Handle both direct metadata and metadata within conversation
                metadata = {}
                if "metadata" in item:
                    # Format found in paste-2.txt
                    metadata = item["metadata"]
                
                # Extract conversation level metadata
                sheet_name = item.get("sheet_name", "")
                file_name = item.get("file_name", "")
                processed_time = item.get("processed_time", "")
                
                # Extract complexity from either location
                complexity = ""
                if "complexity" in item:
                    complexity = item["complexity"]
                elif "conversation" in item and "complexity" in item["conversation"]:
                    complexity = item["conversation"]["complexity"]
                elif "metadata" in item and "complexity" in item["metadata"]:
                    complexity = item["metadata"]["complexity"]
                
                # Extract module info
                module = metadata.get("module", "")
                sub_module = metadata.get("sub_module", "")
                
                # Create point object for Qdrant
                point = models.PointStruct(
                    id=point_id,
                    vector={"nomic-embed-text": embedding},
                    payload={
                        "summary": summary,
                        "sheet_name": sheet_name,
                        "file_name": file_name,
                        "complexity": complexity,
                        "module": module,
                        "sub_module": sub_module,
                        "processed_time": processed_time,
                        "conversation": item.get("conversation", "")
                    }
                )
                
                points.append(point)
                self.processed_items += 1
            except Exception as e:
                logger.error(f"Error processing item: {str(e)}")
                self.failed_items += 1
                continue
        
        if not points:
            logger.warning("No valid points to upsert in this batch.")
            return
        
        try:
            # Upsert points to Qdrant
            self.qdrant_client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True
            )
            
            logger.info(f"Upserted {len(points)} points to Qdrant collection {self.collection_name}")
        except Exception as e:
            logger.error(f"Error upserting to Qdrant: {str(e)}")
            # Increment failed items counter
            self.failed_items += len(points)
            # Decrement processed items counter
            self.processed_items -= len(points)
    
    async def ensure_collection_exists(self) -> None:
        """Ensure the Qdrant collection exists, create it if it doesn't"""
        try:
            # Check if collection exists
            collections = self.qdrant_client.get_collections().collections
            collection_names = [collection.name for collection in collections]
            
            if self.collection_name not in collection_names:
                logger.info(f"Creating collection {self.collection_name}")
                
                # Get vector size directly from the model
                vector_size = await self.get_vector_size()
                
                if not vector_size:
                    # Use default value if we couldn't determine the size
                    vector_size = 768  # Common size for embeddings
                    logger.warning(f"Could not determine vector size from model, using default: {vector_size}")
                
                # Create collection with nomic-embed-text vector
                self.qdrant_client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config={
                        "nomic-embed-text": models.VectorParams(
                            size=vector_size,
                            distance=models.Distance.COSINE
                        )
                    }
                )
                
                logger.info(f"Created collection {self.collection_name}")
            else:
                logger.info(f"Collection {self.collection_name} already exists")
        except Exception as e:
            logger.error(f"Error ensuring collection exists: {str(e)}")
            raise
    
    async def get_vector_size(self) -> int:
        """Get the vector size from the model by embedding a test string"""
        try:
            # Get embedding for a short test string
            test_embedding = await self.get_embedding("Test sentence for dimension detection")
            
            # Return the length of the embedding
            return len(test_embedding)
        except Exception as e:
            logger.error(f"Error getting vector size: {str(e)}")
            return 0
    
    async def run(self) -> None:
        """Run the summary embedder"""
        # Initialize HTTP client
        self.http_client = httpx.AsyncClient(timeout=60.0)
        
        try:
            # Ensure collection exists
            await self.ensure_collection_exists()
            
            # Process each input file
            for file_path in self.input_files:
                logger.info(f"Processing file: {file_path}")
                
                # Load data from file
                data = await self.load_data(file_path)
                
                self.total_items += len(data)
                logger.info(f"Loaded {len(data)} items from {file_path}")
                
                # Process in batches
                batches = [data[i:i+self.batch_size] for i in range(0, len(data), self.batch_size)]
                
                for batch_idx, batch in enumerate(tqdm(batches, desc=f"Processing {file_path}")):
                    # Process batch
                    await self.process_batch(batch)
                    
                    # Small delay to avoid overwhelming the server
                    await asyncio.sleep(0.1)
                
                logger.info(f"Completed processing {file_path}")
            
            # Report final stats
            logger.info(f"Summary embedding and Qdrant upsert complete!")
            logger.info(f"Total items: {self.total_items}")
            logger.info(f"Successfully processed: {self.processed_items}")
            logger.info(f"Failed: {self.failed_items}")
        finally:
            # Close HTTP client
            if self.http_client:
                await self.http_client.aclose()


# Alias for backward compatibility
OracleSummaryEmbedder = SummaryEmbedder


async def main_async():
    """Async main function"""
    import argparse

    parser = argparse.ArgumentParser(description="Embed summaries with Ollama nomic-embed-text and upsert to Qdrant")
    parser.add_argument("--input", "-i", type=str, nargs="+", required=True, help="Input JSON file paths")
    parser.add_argument("--ollama-url", "-o", type=str, default=_OLLAMA_URL, help="Ollama server URL")
    parser.add_argument("--qdrant-url", "-q", type=str, default=_QDRANT_URL, help="Qdrant URL")
    parser.add_argument("--qdrant-api-key", "-k", default=_QDRANT_API_KEY, type=str, help="Qdrant API key")
    parser.add_argument("--collection", "-c", type=str, default="training_data", help="Qdrant collection name")
    parser.add_argument("--batch-size", "-b", type=int, default=50, help="Batch size for processing")

    args = parser.parse_args()

    # Create and run the embedder
    embedder = SummaryEmbedder(
        input_files=args.input,
        ollama_url=args.ollama_url,
        qdrant_url=args.qdrant_url,
        qdrant_api_key=args.qdrant_api_key,
        collection_name=args.collection,
        batch_size=args.batch_size
    )
    
    await embedder.run()

def main():
    """Main entry point"""
    # Try to import required packages
    try:
        import aiofiles
        import httpx
        import qdrant_client
        import tqdm
    except ImportError as e:
        logger.error(f"Required package not found: {e}")
        logger.error("Please install required packages: pip install aiofiles httpx qdrant-client tqdm")
        return
    
    # Run the async main function
    asyncio.run(main_async())

if __name__ == "__main__":
    main()