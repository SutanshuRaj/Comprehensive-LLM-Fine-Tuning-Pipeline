from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct
import anthropic
import asyncio
import random
from typing import List, Dict, Any
import json
from tqdm.asyncio import tqdm_asyncio

from config.settings import QDRANT_URL, QDRANT_API_KEY, ANTHROPIC_API_KEY

class ConversationGenerator:
    def __init__(self, qdrant_url: str, qdrant_api_key: str, claude_api_key: str):
        self.qdrant_client = QdrantClient(
            url=qdrant_url,
            api_key=qdrant_api_key,
            timeout=60
        )
        self.claude_client = anthropic.Anthropic(api_key=claude_api_key)
        
    async def generate_qa_pair(self, userguide: Dict[str, Any], max_retries: int = 3) -> Dict[str, Any]:
        """Generate a question and formatted answer for a userguide using Claude"""
        
        for attempt in range(max_retries):
            try:
                result = await self._try_generate_qa_pair(userguide)
                if result:
                    return result
                print(f"Retrying generation ({attempt + 1}/{max_retries})...")
            except Exception as e:
                print(f"Error on attempt {attempt + 1}: {e}")
                if attempt == max_retries - 1:
                    raise
                await asyncio.sleep(1)  # Brief pause between retries
        return None
        
    async def _try_generate_qa_pair(self, userguide: Dict[str, Any]) -> Dict[str, Any]:
        """Generate a question and formatted answer for a userguide using Claude"""
        
        system_prompt = """You are an expert at creating training data for conversational AI. You must return ONLY a single valid JSON object with no additional formatting or newlines.

Example of EXACT format required:
{"question":"How do I create a credit memo?","answer":"I'll help you create a credit memo. Here are the steps:\\n\\n1. Log into your account\\n2. Click 'Create Invoice'\\n3. Enter the details"}

Rules:
1. The output must be a single line of valid JSON
2. Use ONLY double quotes for strings
3. Use \\n for newlines
4. No pretty printing or formatting
5. No extra spaces or newlines
6. No trailing commas
7. Keep question concise and task-focused
8. Format answer steps clearly with numbers

Based on the userguide provided, generate a natural question and clear answer following these exact formatting requirements."""

        context = f"""
UserGuide Name: {userguide.get('userGuideName', '')}
Module: {userguide.get('moduleName', '')}
Process: {userguide.get('processName', '')}
Activity: {userguide.get('activityName', '')}
Steps:
{userguide.get('orderedStepsList', '')}
"""

        try:
            response = await asyncio.to_thread(
                self.claude_client.messages.create,
                model="claude-3-haiku-20240307",
                max_tokens=2000,
                temperature=0.7,
                system=system_prompt,
                messages=[
                    {"role": "user", "content": context}
                ]
            )
            
            # Clean and validate the response
            response_text = response.content[0].text.strip()
            
            # Extract JSON object
            start_idx = response_text.find("{")
            end_idx = response_text.rfind("}") + 1
            if start_idx == -1 or end_idx == 0:
                print(f"Invalid response format: {response_text[:100]}...")
                return None
                
            json_str = response_text[start_idx:end_idx]
            
            # Remove literal newlines and normalize escapes
            json_str = json_str.replace('\n', '')
            json_str = json_str.replace('\r', '')
            json_str = json_str.replace('\\n', '\\\\n')
            
            try:
                qa_pair = json.loads(json_str)
                
                # Validate required fields
                if not qa_pair.get("question") or not qa_pair.get("answer"):
                    print("Missing required fields in response")
                    return None
                    
                # Clean up the answer formatting
                answer = qa_pair["answer"]
                answer = answer.replace('\\\\n', '\n')  # Convert escaped newlines back
                
                return {
                    "question": qa_pair["question"].strip(),
                    "answer": answer.strip(),
                    "source_guide": userguide
                }
                
            except json.JSONDecodeError as e:
                print(f"JSON parsing error: {e}")
                print(f"Problematic JSON: {json_str}")
                return None
                
        except Exception as e:
            print(f"Error generating QA pair: {e}")
            return None
        except Exception as e:
            print(f"Error generating QA pair: {e}")
            return None

    def generate_conversation(self, qa_pairs: List[Dict[str, Any]], min_turns: int = 2, max_turns: int = 4) -> List[Dict[str, str]]:
        """Generate a multi-turn conversation from QA pairs"""
        
        # Randomly select number of turns
        num_turns = random.randint(min_turns, min(max_turns, len(qa_pairs)))
        
        # Randomly select QA pairs
        selected_pairs = random.sample(qa_pairs, num_turns)
        
        # Format as conversation
        conversation = []
        for pair in selected_pairs:
            conversation.extend([
                {"role": "user", "content": pair["question"]},
                {"role": "assistant", "content": pair["answer"]}
            ])
            
        return conversation

    async def setup_collection(self, collection_name: str, vector_size: int = 768):
        """Initialize Qdrant collection"""
        collections = self.qdrant_client.get_collections()
        if collection_name not in [c.name for c in collections.collections]:
            self.qdrant_client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
            )
            print(f"Created new collection: {collection_name}")

async def main():
    # Configuration from environment
    qdrant_url = QDRANT_URL
    qdrant_api_key = QDRANT_API_KEY
    claude_api_key = ANTHROPIC_API_KEY

    import os
    source_collection = os.getenv("GUIDES_COLLECTION", "userguides")
    target_collection = os.getenv("SFT_COLLECTION", "sft_conversations")

    # Initialize generator
    generator = ConversationGenerator(qdrant_url, qdrant_api_key, claude_api_key)
    
    try:
        # Setup new collection
        await generator.setup_collection(target_collection)
        
        # Fetch all userguides
        userguides = generator.qdrant_client.scroll(
            collection_name=source_collection,
            limit=1000,
            with_payload=True,
            with_vectors=True
        )[0]
        
        print(f"Found {len(userguides)} userguides to process")
        
        # Generate QA pairs for all userguides
        qa_pairs = []
        for userguide in tqdm_asyncio(userguides):
            qa_pair = await generator.generate_qa_pair(userguide.payload)
            if qa_pair:
                qa_pairs.append(qa_pair)
        
        print(f"Generated {len(qa_pairs)} QA pairs")
        
        # Generate conversations (let's create 100 different conversations)
        num_conversations = 10000
        conversations = []
        
        for _ in range(num_conversations):
            conversation = generator.generate_conversation(qa_pairs)
            conversations.append({
                "messages": conversation,
                "metadata": {
                    "num_turns": len(conversation) // 2,
                    "source_guides": [turn["source_guide"]["journeySessionId"] 
                                    for turn in qa_pairs if turn["question"] in [msg["content"] for msg in conversation if msg["role"] == "user"]]
                }
            })
        
        # Store conversations in Qdrant
        for i, conv in enumerate(conversations):
            generator.qdrant_client.upsert(
                collection_name=target_collection,
                points=[
                    PointStruct(
                        id=i,
                        vector=[0] * 768,  # Placeholder vector since we don't need embedding
                        payload=conv
                    )
                ]
            )
        
        print(f"Successfully generated and stored {len(conversations)} conversations")
        
    except Exception as e:
        print(f"Error in main process: {e}")

if __name__ == "__main__":
    asyncio.run(main())