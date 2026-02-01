"""
Unified vLLM client for inference and generation.

Supports both chat completions and standard completions endpoints.
"""

import os
import json
import time
import asyncio
import aiohttp
from typing import List, Dict, Optional, Iterator
from dataclasses import dataclass
from tqdm import tqdm

from config.settings import VLLM_URL


@dataclass
class Conversation:
    """Represents a conversation for evaluation."""
    messages: List[Dict[str, str]]
    reference_response: str
    model_response: str = ""


def batch_iterator(items: List, batch_size: int) -> Iterator[List]:
    """Yield successive batches from items."""
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]


class VLLMClient:
    """
    Async client for vLLM inference servers.

    Supports:
    - Chat completions (/chat/completions)
    - Text completions (/v1/completions)
    - Checkpointing for long-running jobs
    """

    def __init__(
        self,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        checkpoint_prefix: str = "vllm"
    ):
        self.api_url = (api_url or VLLM_URL or "http://localhost:8000").rstrip('/')
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.model = model
        self.session: Optional[aiohttp.ClientSession] = None

        # Checkpoint configuration
        self.checkpoint_dir = f"vllm_checkpoints_{checkpoint_prefix}"
        self.checkpoint_interval = 10
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    async def init_session(self) -> aiohttp.ClientSession:
        """Initialize or return existing session."""
        if self.session is None:
            self.session = aiohttp.ClientSession(headers=self.headers)
        return self.session

    async def close(self):
        """Close the HTTP session."""
        if self.session:
            await self.session.close()
            self.session = None

    async def generate(
        self,
        prompt: str,
        max_tokens: int = 1024,
        temperature: float = 0.3,
        stop: Optional[List[str]] = None
    ) -> str:
        """Generate text using completions endpoint."""
        session = await self.init_session()

        payload = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if stop:
            payload["stop"] = stop
        if self.model:
            payload["model"] = self.model

        try:
            async with session.post(
                f"{self.api_url}/v1/completions",
                json=payload,
                timeout=60
            ) as response:
                if response.status != 200:
                    error = await response.text()
                    return f"Error: HTTP {response.status}: {error}"

                result = await response.json()
                return result.get('choices', [{}])[0].get('text', '').strip()

        except Exception as e:
            return f"Error: {str(e)}"

    async def chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 8192,
        temperature: float = 0.1,
        top_p: float = 0.9,
        stop: Optional[List[str]] = None
    ) -> str:
        """Generate response using chat completions endpoint."""
        session = await self.init_session()

        payload = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        if stop:
            payload["stop"] = stop
        if self.model:
            payload["model"] = self.model

        try:
            async with session.post(
                f"{self.api_url}/chat/completions",
                json=payload,
                timeout=60
            ) as response:
                if response.status != 200:
                    error = await response.text()
                    return f"Error: HTTP {response.status}: {error}"

                result = await response.json()
                return result['choices'][0]['message']['content'].strip()

        except Exception as e:
            return f"Error: {str(e)}"

    def format_prompt(self, messages: List[Dict[str, str]]) -> str:
        """Format conversation history for text completion."""
        formatted = []
        for msg in messages:
            role = "Human" if msg["role"] == "user" else "Assistant"
            formatted.append(f"{role}: {msg['content']}")
        formatted.append("Assistant:")
        return "\n\n".join(formatted)

    async def generate_response(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 8192,
        temperature: float = 0.1,
        use_chat: bool = True
    ) -> str:
        """Generate response from conversation messages."""
        if use_chat:
            return await self.chat(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=["\nHuman:", "\n\nHuman:"]
            )
        else:
            prompt = self.format_prompt(messages)
            return await self.generate(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=["\nHuman:", "\n\nHuman:"]
            )

    # Checkpoint methods
    def save_checkpoint(
        self,
        completed_responses: List[str],
        completed_indices: List[int],
        total: int,
        prefix: str
    ):
        """Save checkpoint of generated responses."""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        checkpoint_file = os.path.join(
            self.checkpoint_dir,
            f"{prefix}_responses_{len(completed_responses)}of{total}_{timestamp}.json"
        )

        try:
            checkpoint_data = {
                "completed_responses": completed_responses,
                "completed_indices": completed_indices,
                "total_conversations": total,
                "timestamp": timestamp
            }
            with open(checkpoint_file, 'w') as f:
                json.dump(checkpoint_data, f, indent=2)
            print(f"\nCheckpoint saved: {checkpoint_file}")
        except Exception as e:
            print(f"Error saving checkpoint: {e}")

    def load_latest_checkpoint(self, prefix: str) -> Optional[Dict]:
        """Load the latest checkpoint for a given prefix."""
        try:
            checkpoints = [
                f for f in os.listdir(self.checkpoint_dir)
                if f.startswith(prefix)
            ]
            if not checkpoints:
                return None

            latest = max(checkpoints, key=lambda x: os.path.getctime(
                os.path.join(self.checkpoint_dir, x)
            ))

            with open(os.path.join(self.checkpoint_dir, latest), 'r') as f:
                data = json.load(f)
                required = ["completed_responses", "completed_indices", "total_conversations"]
                if not all(k in data for k in required):
                    print("Invalid checkpoint format")
                    return None
                return data
        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            return None

    async def generate_batch_with_checkpoint(
        self,
        conversations: List[Conversation],
        batch_size: int = 4,
        prefix: str = "vllm_generation",
        resume: bool = True,
        use_chat: bool = True
    ) -> List[str]:
        """Generate responses with checkpointing and resume capability."""
        all_responses = []
        completed_indices = []

        # Try to resume from checkpoint
        if resume:
            checkpoint = self.load_latest_checkpoint(prefix)
            if checkpoint:
                all_responses = checkpoint["completed_responses"]
                completed_indices = checkpoint["completed_indices"]
                print(f"\nResuming from checkpoint: {len(all_responses)} responses completed")

        # Filter remaining conversations
        remaining = []
        remaining_indices = []
        for idx, conv in enumerate(conversations):
            if idx not in completed_indices:
                remaining.append(conv)
                remaining_indices.append(idx)

        pbar = tqdm(
            total=len(remaining),
            desc="Processing conversations",
            initial=len(completed_indices)
        )

        try:
            for batch_start in range(0, len(remaining), batch_size):
                batch = remaining[batch_start:batch_start + batch_size]
                batch_indices = remaining_indices[batch_start:batch_start + batch_size]

                batch_responses = []
                for conv in batch:
                    response = await self.generate_response(
                        conv.messages,
                        use_chat=use_chat
                    )
                    batch_responses.append(response)
                    pbar.update(1)

                    # Save checkpoint at intervals
                    current_total = len(all_responses) + len(batch_responses)
                    if current_total % self.checkpoint_interval == 0:
                        temp_responses = all_responses + batch_responses
                        temp_indices = completed_indices + batch_indices[:len(batch_responses)]
                        self.save_checkpoint(temp_responses, temp_indices, len(conversations), prefix)

                all_responses.extend(batch_responses)
                completed_indices.extend(batch_indices)

        finally:
            pbar.close()
            self.save_checkpoint(all_responses, completed_indices, len(conversations), prefix)

        return all_responses

    async def generate_batch_concurrent(
        self,
        conversations: List[Conversation],
        batch_size: int = 4,
        use_chat: bool = True
    ) -> List[str]:
        """Generate responses concurrently without checkpointing."""
        all_responses = []
        pbar = tqdm(total=len(conversations), desc="Generating responses")

        try:
            for batch in batch_iterator(conversations, batch_size):
                tasks = [
                    self.generate_response(conv.messages, use_chat=use_chat)
                    for conv in batch
                ]
                batch_responses = await asyncio.gather(*tasks)
                all_responses.extend(batch_responses)
                pbar.update(len(batch))
        finally:
            pbar.close()

        return all_responses
