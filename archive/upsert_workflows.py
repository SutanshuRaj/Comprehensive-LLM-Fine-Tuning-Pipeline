import argparse
import httpx
import asyncio
from typing import List, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct, Distance, VectorParams
import json
import uuid

from config.settings import QDRANT_URL, QDRANT_API_KEY, OLLAMA_URL

class PurposeStepsIngestion:
    def __init__(
        self,
        qdrant_url: str,
        ollama_url: str,
        collection_name: str,
        model_name: str = "nomic-embed-text"
    ):
        """Initialize connections and settings"""
        self.qdrant_client = QdrantClient(url=qdrant_url, api_key=QDRANT_API_KEY)
        self.ollama_url = ollama_url
        self.collection_name = collection_name
        self.model_name = model_name

    async def setup_collection(self):
        """Ensure collection exists with proper configuration"""
        try:
            collections = self.qdrant_client.get_collections()
            if self.collection_name not in [c.name for c in collections.collections]:
                self.qdrant_client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=768,  # nomic-embed-text dimension
                        distance=Distance.COSINE
                    )
                )
                print(f"Created new collection: {self.collection_name}")
            else:
                print(f"Using existing collection: {self.collection_name}")
        except Exception as e:
            print(f"Error setting up collection: {str(e)}")
            raise

    async def get_embedding(self, text: str, retries: int = 3) -> List[float]:
        """Get embeddings from Ollama with retry logic"""
        last_error = None
        
        for attempt in range(retries):
            try:
                async with httpx.AsyncClient(timeout=60.0) as client:
                    response = await client.post(
                        f"{self.ollama_url}/api/embeddings",
                        json={
                            "model": self.model_name,
                            "prompt": text,
                            "options": {"embedding_only": True}
                        }
                    )
                    
                    if response.status_code == 200:
                        return response.json()["embedding"]
                    else:
                        last_error = f"HTTP {response.status_code}: {response.text}"
                        
            except Exception as e:
                last_error = str(e)
                if attempt < retries - 1:
                    await asyncio.sleep(2 ** attempt)  # Exponential backoff
                    continue
                    
        raise Exception(f"Failed to get embeddings after {retries} attempts: {last_error}")

    def format_text(self, purpose: str, steps: List[str]) -> str:
        """Format purpose and steps into a single coherent text"""
        formatted_steps = "\n".join(f"{i+1}. {step}" for i, step in enumerate(steps))
        return f"Purpose: {purpose}\n\nSteps:\n{formatted_steps}"

    async def process_purpose_steps(self, purpose: str, steps: List[str]) -> Dict:
        """Process a single purpose-steps pair"""
        # Format the text
        formatted_text = self.format_text(purpose, steps)
        
        # Generate embedding
        embedding = await self.get_embedding(formatted_text)
        
        # Create point
        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload={
                "purpose": purpose,
                "steps": steps,
                "formatted_text": formatted_text
            }
        )
        
        return point

    async def ingest_data(self, data: List[List[Dict]]):
        """Process and ingest all purpose-steps pairs"""
        # Setup collection
        await self.setup_collection()
        
        # Process all items
        total_points = 0
        for section in data:
            points_batch = []
            
            for item in section:
                try:
                    point = await self.process_purpose_steps(
                        item["purpose"],
                        item["steps"]
                    )
                    points_batch.append(point)
                    total_points += 1
                    print(f"\rProcessed {total_points} points", end="")
                    
                except Exception as e:
                    print(f"\nError processing purpose: {item['purpose'][:50]}...")
                    print(f"Error: {str(e)}")
                    continue
            
            # Upsert batch
            if points_batch:
                try:
                    self.qdrant_client.upsert(
                        collection_name=self.collection_name,
                        points=points_batch
                    )
                except Exception as e:
                    print(f"\nError upserting batch: {str(e)}")
        
        print(f"\n\nTotal points ingested: {total_points}")

async def main():
    parser = argparse.ArgumentParser(description='Ingest purpose-steps data to Qdrant')
    parser.add_argument('--qdrant-url', default=QDRANT_URL, help='Qdrant server URL')
    parser.add_argument('--ollama-url', default=OLLAMA_URL, help='Ollama server URL')
    parser.add_argument('--collection', default='purpose_steps', help='Collection name')
    parser.add_argument('--input', required=True, help='Input JSON file path')
    
    args = parser.parse_args()
    
    try:
        # Read input file
        with open(args.input, 'r') as f:
            data = json.load(f)
        
        # Initialize ingestion
        ingestion = PurposeStepsIngestion(
            qdrant_url=args.qdrant_url,
            ollama_url=args.ollama_url,
            collection_name=args.collection
        )
        
        # Process data
        await ingestion.ingest_data(data)
        
    except Exception as e:
        print(f"Fatal error: {str(e)}")
        exit(1)

if __name__ == "__main__":
    asyncio.run(main())