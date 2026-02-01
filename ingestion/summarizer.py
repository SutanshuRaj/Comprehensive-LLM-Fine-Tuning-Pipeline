"""
Unified conversation summarizer supporting multiple LLM backends.

Supports:
- Anthropic Claude API
- vLLM (local or remote)
- Ollama
"""

import json
import asyncio
import aiohttp
import argparse
import logging
import os
from typing import Dict, List, Any, Optional
from datetime import datetime
from dataclasses import dataclass
from enum import Enum

try:
    import aiofiles
    HAS_AIOFILES = True
except ImportError:
    HAS_AIOFILES = False

from config.settings import ANTHROPIC_API_KEY, VLLM_URL, OLLAMA_URL

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class Provider(Enum):
    ANTHROPIC = "anthropic"
    VLLM = "vllm"
    OLLAMA = "ollama"


@dataclass
class SummarizerConfig:
    """Configuration for the summarizer."""
    provider: Provider = Provider.ANTHROPIC
    model: str = "claude-3-5-sonnet-latest"
    api_key: Optional[str] = None
    api_url: Optional[str] = None
    max_tokens: int = 8192
    temperature: float = 0.1
    concurrency: int = 5
    batch_size: int = 10
    save_batches: bool = True


SUMMARY_PROMPT = """Summarize the following conversation in a way that preserves all important information.
Focus on preserving definitions, stepwise instructions, and technical terms.

CONVERSATION:
{conversation_text}

Please structure your summary to include:
1. TOPIC - what is being discussed
2. DEFINITIONS - any terms that are defined
3. INSTRUCTIONS - any step by step processes
4. KEY POINTS - the main information exchanged"""


class ConversationSummarizer:
    """Unified summarizer supporting multiple LLM backends."""

    def __init__(
        self,
        input_file: str,
        output_dir: Optional[str] = None,
        output_file: Optional[str] = None,
        config: Optional[SummarizerConfig] = None
    ):
        self.input_file = input_file
        self.config = config or SummarizerConfig()

        # Set up API configuration based on provider
        self._setup_provider()

        # Set up output paths
        if output_dir:
            self.output_dir = output_dir
        else:
            self.output_dir = os.path.join(os.path.dirname(input_file), "summarized")
        os.makedirs(self.output_dir, exist_ok=True)

        if output_file:
            self.output_file = output_file
        else:
            base_name = os.path.splitext(os.path.basename(input_file))[0]
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            self.output_file = os.path.join(self.output_dir, f"{base_name}_summarized_{timestamp}.json")

        self.session: Optional[aiohttp.ClientSession] = None
        self.semaphore: Optional[asyncio.Semaphore] = None
        self.all_processed: List[Dict] = []

    def _setup_provider(self):
        """Configure API settings based on provider."""
        if self.config.provider == Provider.ANTHROPIC:
            self.api_key = self.config.api_key or ANTHROPIC_API_KEY
            self.api_url = self.config.api_url or "https://api.anthropic.com/v1/messages"
            if not self.api_key:
                raise ValueError("Anthropic API key required. Set ANTHROPIC_API_KEY or provide api_key.")
        elif self.config.provider == Provider.VLLM:
            self.api_url = self.config.api_url or VLLM_URL
            if not self.api_url:
                self.api_url = "http://localhost:8000"
            if not self.api_url.endswith("/v1/completions"):
                self.api_url = f"{self.api_url.rstrip('/')}/v1/completions"
        elif self.config.provider == Provider.OLLAMA:
            self.api_url = self.config.api_url or OLLAMA_URL
            if not self.api_url:
                self.api_url = "http://localhost:11434"

    async def load_data(self) -> List[Dict[str, Any]]:
        """Load conversations from JSON file."""
        if HAS_AIOFILES:
            try:
                async with aiofiles.open(self.input_file, 'r', encoding='utf-8') as f:
                    content = await f.read()
                    return json.loads(content)
            except Exception as e:
                logger.warning(f"Async read failed: {e}. Falling back to sync.")

        with open(self.input_file, 'r', encoding='utf-8') as f:
            return json.load(f)

    async def save_data(self, data: List[Dict], filepath: str):
        """Save data to JSON file."""
        if HAS_AIOFILES:
            try:
                async with aiofiles.open(filepath, 'w', encoding='utf-8') as f:
                    await f.write(json.dumps(data, indent=2, ensure_ascii=False))
                return
            except Exception as e:
                logger.warning(f"Async write failed: {e}. Falling back to sync.")

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def format_conversation(self, conversation: Dict[str, Any]) -> str:
        """Format conversation messages for the prompt."""
        messages = conversation.get("messages", [])
        formatted = []

        for msg in messages:
            # Handle different message formats
            role = msg.get("Role") or msg.get("role", "")
            response = msg.get("Response") or msg.get("content", "")

            if role and response:
                formatted.append(f"{role}: {response}")
            elif response:
                formatted.append(f"[Unknown]: {response}")

        return "\n".join(formatted)

    async def get_summary_anthropic(self, conversation_text: str) -> str:
        """Get summary using Anthropic Claude API."""
        prompt = SUMMARY_PROMPT.format(conversation_text=conversation_text)

        payload = {
            "model": self.config.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature
        }

        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json"
        }

        async with self.semaphore:
            async with self.session.post(self.api_url, json=payload, headers=headers, timeout=60) as response:
                if response.status != 200:
                    error = await response.text()
                    raise Exception(f"Anthropic API error: {error}")

                data = await response.json()
                return data.get("content", [{}])[0].get("text", "").strip()

    async def get_summary_vllm(self, conversation_text: str) -> str:
        """Get summary using vLLM server."""
        prompt = SUMMARY_PROMPT.format(conversation_text=conversation_text)

        payload = {
            "prompt": prompt,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "stop": None
        }

        async with self.semaphore:
            async with self.session.post(self.api_url, json=payload, timeout=60) as response:
                if response.status != 200:
                    error = await response.text()
                    raise Exception(f"vLLM API error: {error}")

                data = await response.json()
                return data.get("choices", [{}])[0].get("text", "").strip()

    async def get_summary_ollama(self, conversation_text: str) -> str:
        """Get summary using Ollama."""
        prompt = SUMMARY_PROMPT.format(conversation_text=conversation_text)

        payload = {
            "model": self.config.model,
            "prompt": prompt,
            "stream": False
        }

        async with self.semaphore:
            url = f"{self.api_url}/api/generate"
            async with self.session.post(url, json=payload, timeout=120) as response:
                if response.status != 200:
                    error = await response.text()
                    raise Exception(f"Ollama API error: {error}")

                data = await response.json()
                return data.get("response", "").strip()

    async def get_summary(self, conversation: Dict[str, Any]) -> str:
        """Get summary using configured provider."""
        conversation_text = self.format_conversation(conversation)

        max_retries = 3
        for attempt in range(max_retries):
            try:
                if self.config.provider == Provider.ANTHROPIC:
                    return await self.get_summary_anthropic(conversation_text)
                elif self.config.provider == Provider.VLLM:
                    return await self.get_summary_vllm(conversation_text)
                elif self.config.provider == Provider.OLLAMA:
                    return await self.get_summary_ollama(conversation_text)
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1}/{max_retries} failed: {e}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 * (attempt + 1))
                else:
                    return f"Error generating summary: {e}"

        return "Error generating summary."

    async def process_conversation(self, conversation_data: Dict[str, Any]) -> Dict[str, Any]:
        """Process a single conversation."""
        try:
            # Handle nested conversation structure
            conversation = conversation_data.get("conversation", conversation_data)
            summary = await self.get_summary(conversation)
            conversation_data["summary"] = summary
            return conversation_data
        except Exception as e:
            logger.error(f"Error processing conversation: {e}")
            conversation_data["summary"] = "Error generating summary."
            return conversation_data

    async def process_batch(self, batch: List[Dict]) -> List[Dict]:
        """Process a batch of conversations concurrently."""
        tasks = [self.process_conversation(item) for item in batch]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        valid_results = []
        for result in results:
            if isinstance(result, Exception):
                logger.error(f"Batch error: {result}")
            else:
                valid_results.append(result)

        return valid_results

    async def run(self) -> List[Dict]:
        """Run the summarization process."""
        self.session = aiohttp.ClientSession()
        self.semaphore = asyncio.Semaphore(self.config.concurrency)

        try:
            logger.info(f"Loading data from {self.input_file}")
            data = await self.load_data()

            batches = [
                data[i:i + self.config.batch_size]
                for i in range(0, len(data), self.config.batch_size)
            ]

            logger.info(f"Processing {len(data)} conversations in {len(batches)} batches")

            for batch_idx, batch in enumerate(batches):
                batch_results = await self.process_batch(batch)
                self.all_processed.extend(batch_results)

                if self.config.save_batches:
                    batch_file = os.path.join(
                        self.output_dir,
                        f"batch_{batch_idx + 1:04d}.json"
                    )
                    await self.save_data(batch_results, batch_file)

                progress = min((batch_idx + 1) * self.config.batch_size, len(data))
                logger.info(f"Processed {progress}/{len(data)} conversations")

                await asyncio.sleep(0.1)

            await self.save_data(self.all_processed, self.output_file)
            logger.info(f"Saved {len(self.all_processed)} summaries to {self.output_file}")

            return self.all_processed

        finally:
            if self.session:
                await self.session.close()


async def main_async():
    """Async main function."""
    parser = argparse.ArgumentParser(description="Summarize conversations using LLM")
    parser.add_argument("--input", "-i", type=str, required=True, help="Input JSON file")
    parser.add_argument("--output", "-o", type=str, help="Output JSON file")
    parser.add_argument("--output-dir", "-d", type=str, help="Output directory for batch files")
    parser.add_argument("--provider", "-p", type=str, default="anthropic",
                        choices=["anthropic", "vllm", "ollama"],
                        help="LLM provider to use")
    parser.add_argument("--model", "-m", type=str, default="claude-3-5-sonnet-latest",
                        help="Model to use")
    parser.add_argument("--api-key", "-k", type=str, help="API key (for Anthropic)")
    parser.add_argument("--api-url", type=str, help="API URL override")
    parser.add_argument("--concurrency", type=int, default=5, help="Max concurrent requests")
    parser.add_argument("--batch-size", type=int, default=10, help="Batch size")
    parser.add_argument("--no-save-batch", action="store_true", help="Don't save batch files")

    args = parser.parse_args()

    config = SummarizerConfig(
        provider=Provider(args.provider),
        model=args.model,
        api_key=args.api_key,
        api_url=args.api_url,
        concurrency=args.concurrency,
        batch_size=args.batch_size,
        save_batches=not args.no_save_batch
    )

    summarizer = ConversationSummarizer(
        input_file=args.input,
        output_dir=args.output_dir,
        output_file=args.output,
        config=config
    )

    await summarizer.run()


def main():
    """Main entry point."""
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
