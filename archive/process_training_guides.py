from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter, FieldCondition, MatchValue
from qdrant_client.http.models import Distance, VectorParams, PointStruct
import anthropic
import asyncio
import aiohttp
from typing import List, Dict, Any
from tqdm.asyncio import tqdm_asyncio

from config.settings import QDRANT_URL, QDRANT_API_KEY, ANTHROPIC_API_KEY

class TextCleaner:
    def __init__(self, claude_api_key: str):
        self.client = anthropic.Anthropic(api_key=claude_api_key)
        
    async def clean_text(self, text: str) -> str:
        system_prompt = """Get relevant details from the userguides attached, make them less monotonous and return the result in the form of an ordered list of steps. Do not add any other text."""

        try:
            response = await asyncio.to_thread(
                self.client.messages.create,
                model="claude-3-5-sonnet-latest",
                max_tokens=1024,
                temperature=0,
                system=system_prompt,
                messages=[
                    {"role": "user", "content": text}
                ]
            )
            cleaned_text = response.content[0].text
            return cleaned_text.strip()
        except Exception as e:
            print(f"Error cleaning text with Claude: {e}")
            return text

class UserGuideProcessor:
    def __init__(self, qdrant_url: str, qdrant_api_key: str, claude_api_key: str):
        self.qdrant_client = QdrantClient(
            url=qdrant_url,
            api_key=qdrant_api_key,
            timeout=60
        )
        self.text_cleaner = TextCleaner(claude_api_key)
        
    async def process_batch(self, points: List[PointStruct], batch_size: int = 5):
        cleaned_points = []
        
        # Process points in small batches to avoid overwhelming the API
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            tasks = []
            
            for point in batch:
                if "orderedStepsList" in point.payload:
                    task = self.text_cleaner.clean_text(point.payload["orderedStepsList"])
                    tasks.append((point, task))
            
            # Wait for all cleaning tasks in batch to complete
            results = await asyncio.gather(*[task for _, task in tasks])
            
            # Create new points with cleaned text
            for (point, _), cleaned_text in zip(tasks, results):
                if cleaned_text:
                    new_payload = point.payload.copy()
                    new_payload["orderedStepsList"] = cleaned_text
                    cleaned_points.append(PointStruct(
                        id=point.id,
                        vector=point.vector,
                        payload=new_payload
                    ))
        
        return cleaned_points

    async def setup_collection(self, target_collection: str):
        collections = self.qdrant_client.get_collections()
        if target_collection not in [c.name for c in collections.collections]:
            self.qdrant_client.create_collection(
                collection_name=target_collection,
                vectors_config=VectorParams(size=768, distance=Distance.COSINE)
            )
            print(f"Created new collection: {target_collection}")

async def main():
    # Configuration from environment
    qdrant_url = QDRANT_URL
    qdrant_api_key = QDRANT_API_KEY
    claude_api_key = ANTHROPIC_API_KEY

    source_collection = "userguidesFinal_v2"
    target_collection = "userguidesFinal_v3"

    # Initialize processor
    processor = UserGuideProcessor(qdrant_url, qdrant_api_key, claude_api_key)
    
    try:
        # Setup new collection
        await processor.setup_collection(target_collection)
        
        # Fetch all points from source collection
        points = processor.qdrant_client.scroll(
            collection_name=source_collection,
            limit=1000,  # Adjust based on your needs
            with_payload=True,
            with_vectors=True
        )[0]
        
        print(f"Found {len(points)} points to process")
        
        # Process points in batches
        cleaned_points = await processor.process_batch(points)
        
        # Batch upsert to new collection
        if cleaned_points:
            batch_size = 100
            for i in range(0, len(cleaned_points), batch_size):
                batch = cleaned_points[i:i + batch_size]
                processor.qdrant_client.upsert(
                    collection_name=target_collection,
                    points=batch
                )
                print(f"Upserted batch {i//batch_size + 1}/{(len(cleaned_points) + batch_size - 1)//batch_size}")
        
        print(f"Successfully processed and upserted {len(cleaned_points)} points")
        
    except Exception as e:
        print(f"Error processing points: {e}")

if __name__ == "__main__":
    asyncio.run(main())