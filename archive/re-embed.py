import argparse
import httpx
import asyncio
from typing import List, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct, Distance, VectorParams, VectorParams, CreateCollection
import traceback
import json

from config.settings import QDRANT_URL, QDRANT_API_KEY, OLLAMA_URL

class QdrantMigration:
    def __init__(
        self,
        source_collection: str,
        target_collection: str,
        qdrant_url: str,
        ollama_url: str,
        model_name: str = "nomic-embed-text",
        batch_size: int = 5
    ):
        self.qdrant_client = QdrantClient(url=qdrant_url, api_key=QDRANT_API_KEY)
        self.ollama_url = ollama_url
        self.model_name = model_name
        self.source_collection = source_collection
        self.target_collection = target_collection
        self.batch_size = batch_size
        self.failed_points = []

    def setup_collections(self):
        """Ensure source exists and create target collection"""
        try:
            # First check if source collection exists
            collections = self.qdrant_client.get_collections().collections
            collection_names = [c.name for c in collections]
            
            if self.source_collection not in collection_names:
                raise Exception(f"Source collection '{self.source_collection}' does not exist!")
            
            # Get source collection info to match configuration
            source_info = self.qdrant_client.get_collection(self.source_collection)
            
            # Create target collection if it doesn't exist
            if self.target_collection not in collection_names:
                print(f"Creating target collection '{self.target_collection}'...")
                
                # Create with same configuration as source
                vectors_config = VectorParams(
                    size=768,  # nomic-embed-text dimension
                    distance=Distance.COSINE
                )
                
                self.qdrant_client.create_collection(
                    collection_name=self.target_collection,
                    vectors_config=vectors_config
                )
                print(f"Created collection '{self.target_collection}'")
            else:
                print(f"Target collection '{self.target_collection}' already exists")
                
        except Exception as e:
            raise Exception(f"Failed to setup collections: {str(e)}")

    async def get_embedding(self, text: str, retries: int = 3) -> List[float]:
        """Get embeddings from Ollama server with retries"""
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
                    await asyncio.sleep(2 ** attempt)
                    continue
                
        raise Exception(f"Failed to get embeddings after {retries} attempts: {last_error}")

    async def process_point(self, point_id: str) -> bool:
        """Process a single point from source to target collection"""
        try:
            # Fetch point from source
            points = self.qdrant_client.retrieve(
                collection_name=self.source_collection,
                ids=[point_id]
            )
            
            if not points:
                raise Exception(f"Point {point_id} not found in source collection")
                
            point = points[0]
            
            # Get text from payload
            if not isinstance(point.payload, dict):
                raise Exception(f"Invalid payload format for point {point_id}")
                
            text = point.payload.get("metadata").get("text")
            if not text:
                raise Exception(f"No text field in payload for point {point_id}")
            
            if not isinstance(text, str):
                raise Exception(f"Text field is not a string for point {point_id}")
                
            # Get new embedding
            new_embedding = await self.get_embedding(text)
            
            if not new_embedding or len(new_embedding) != 768:
                raise Exception(f"Invalid embedding generated for point {point_id}")
            
            # Create point for target collection
            new_point = PointStruct(
                id=point_id,
                vector=new_embedding,
                payload=point.payload
            )
            
            # Upsert to target collection
            self.qdrant_client.upsert(
                collection_name=self.target_collection,
                points=[new_point]
            )
            
            return True
            
        except Exception as e:
            error_details = {
                "point_id": point_id,
                "error": str(e),
                "traceback": traceback.format_exc()
            }
            self.failed_points.append(error_details)
            print(f"\nDetailed error for point {point_id}:\n{json.dumps(error_details, indent=2)}")
            return False

    async def migrate_all(self):
        """Migrate all points from source to target collection"""
        # Setup collections first
        self.setup_collections()
        
        # Get all point IDs from source collection
        scroll_result = self.qdrant_client.scroll(
            collection_name=self.source_collection,
            limit=10000
        )
        points = scroll_result[0]
        point_ids = [str(point.id) for point in points]
        
        print(f"Found {len(point_ids)} points to migrate")
        
        # Process points in batches
        successful = 0
        failed = 0
        
        for i in range(0, len(point_ids), self.batch_size):
            batch = point_ids[i:i + self.batch_size]
            results = await asyncio.gather(
                *[self.process_point(pid) for pid in batch],
                return_exceptions=False
            )
            
            successful += sum(1 for r in results if r)
            failed += sum(1 for r in results if not r)
            
            print(f"\rProgress: {i + len(batch)}/{len(point_ids)} | "
                  f"Successful: {successful} | Failed: {failed}", end="")
            
        print("\n\nMigration Summary:")
        print(f"Total points: {len(point_ids)}")
        print(f"Successfully migrated: {successful}")
        print(f"Failed: {failed}")
        
        if self.failed_points:
            print("\nFailed points have been logged. Writing to failed_points.json...")
            with open("failed_points.json", "w") as f:
                json.dump(self.failed_points, f, indent=2)

async def main():
    parser = argparse.ArgumentParser(description='Qdrant collection migration')
    parser.add_argument('--qdrant-url', default=QDRANT_URL, help='Qdrant server URL')
    parser.add_argument('--ollama-url', default=OLLAMA_URL, help='Ollama server URL')
    parser.add_argument('--source', default="source_collection", help='Source collection name')
    parser.add_argument('--target', default="target_collection", help='Target collection name')
    parser.add_argument('--model', default="nomic-embed-text", help='Ollama model name')
    parser.add_argument('--batch-size', type=int, default=5, help='Batch size for parallel processing')
    
    args = parser.parse_args()
    
    try:
        migration = QdrantMigration(
            source_collection=args.source,
            target_collection=args.target,
            qdrant_url=args.qdrant_url,
            ollama_url=args.ollama_url,
            model_name=args.model,
            batch_size=args.batch_size
        )
        
        await migration.migrate_all()
        
    except Exception as e:
        print(f"Fatal error: {str(e)}")
        traceback.print_exc()
        exit(1)

if __name__ == "__main__":
    asyncio.run(main())