"""
Generic Test Case Augmentor

A flexible augmentation system for generating varied training data
from test cases stored in a vector database. Works with any domain.
"""

import asyncio
import json
import os
import random
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Set
import uuid

import anthropic
from qdrant_client import QdrantClient
from tqdm.asyncio import tqdm_asyncio

from config.settings import QDRANT_URL, QDRANT_API_KEY, ANTHROPIC_API_KEY
from utils.checkpoint import CheckpointManager
from augmentation.variations import (
    LANGUAGE_VARIATIONS,
    SENIORITY_VARIATIONS,
    DOMAIN_VARIATIONS,
    UNIVERSITY_VARIATIONS,
    Variation,
)


@dataclass
class ModuleConfig:
    """Configuration for a specific module or domain."""
    name: str  # Module/domain name (e.g., "Support", "Documentation", "API")
    collection: str  # Qdrant collection name
    output_dir: str  # Output directory for results
    domain_context: str = ""  # Optional domain-specific context for prompts


@dataclass
class TestScenario:
    """Represents a generated test scenario."""
    scenario: str
    steps: str
    expected_results: str
    metadata: Dict[str, Any]
    id: str = None

    def __post_init__(self):
        if self.id is None:
            self.id = str(uuid.uuid4())

    def to_conversation_format(self) -> Dict:
        """Convert to conversation format for SFT training."""
        return {
            "messages": [
                {"role": "user", "content": self.scenario},
                {"role": "assistant", "content": f"I'll help you with that. Here are the steps:\n\n{self.steps}\n\nExpected Results:\n{self.expected_results}"}
            ],
            "metadata": self.metadata
        }


class TestCaseAugmentor:
    """
    Generic augmentor for test case data.

    Generates varied training data from test cases using LLM-based augmentation.
    Works with any domain by configuring the module name and domain context.
    """

    def __init__(
        self,
        config: ModuleConfig,
        qdrant_url: str = None,
        qdrant_api_key: str = None,
        claude_api_key: str = None
    ):
        """
        Initialize the augmentor.

        Args:
            config: Module-specific configuration
            qdrant_url: Qdrant server URL (defaults to settings)
            qdrant_api_key: Qdrant API key (defaults to settings)
            claude_api_key: Claude API key (defaults to settings)
        """
        self.config = config
        self.qdrant_client = QdrantClient(
            url=qdrant_url or QDRANT_URL,
            api_key=qdrant_api_key or QDRANT_API_KEY,
            timeout=60
        )
        self.claude_client = anthropic.Anthropic(
            api_key=claude_api_key or ANTHROPIC_API_KEY
        )
        self.checkpoint = CheckpointManager(config.output_dir)
        self.processed_testcases: Set[str] = self.checkpoint.load_pickle(
            'processed_testcases.pkl', default=set()
        )

    def save_checkpoint(self) -> None:
        """Save current progress to checkpoint."""
        self.checkpoint.save_pickle(
            self.processed_testcases,
            'processed_testcases.pkl'
        )

    async def generate_test_scenarios(
        self,
        testcases: List[Dict[str, Any]],
        variations: List[Variation]
    ) -> Dict:
        """
        Generate varied test scenarios based on the original test cases.

        Args:
            testcases: List of source test case dictionaries
            variations: List of Variation objects to apply

        Returns:
            Generated conversation data with messages and metadata
        """
        # Use domain context from config if available
        domain_desc = self.config.domain_context or f"{self.config.name} module"

        system_prompt = f"""Generate a natural 4-turn conversation about {domain_desc} test cases and processes.
        Each turn should include a user query about testing specific functionality and a detailed response
        about test steps, prerequisites, and validations.

        The conversation should:
        1. Flow naturally between related test scenarios
        2. Reflect the provided variations in speaking style, expertise level, and background
        3. Maintain technical accuracy while matching the conversation style
        4. Include specific test steps, prerequisites, and validation checks

        Return a JSON object with:
        1. A 'messages' array with alternating user and assistant messages
        2. A 'metadata' object containing variation and source information

        Each message should maintain proper escape sequences for newlines (\\n)"""

        # Create context with test cases
        testcase_context = "\n\n".join([
            f"""Test Case {i+1}:
            ID: {case.get('test_case_id')}
            Name: {case.get('test_case_name')}
            Sheet: {case.get('sheet_name')}
            Role: {case.get('role')}
            Prerequisites: {case.get('prerequisites')}
            Steps: {case.get('detailed_steps')}
            Validation: {case.get('validation_checks')}"""
            for i, case in enumerate(random.sample(testcases, min(3, len(testcases))))
        ])

        variation_desc = "\n".join([
            f"{v.type}: {v.value} - {v.description}"
            for v in variations
        ])

        context = f"""
        Test Cases Information:
        {testcase_context}

        Apply these variations to generate conversations:
        {variation_desc}

        Generate a natural conversation that covers the test cases described above.
        The conversation should flow logically between related test scenarios while incorporating
        the specified variations in language, seniority, domain, and educational background.
        """

        try:
            response = await asyncio.to_thread(
                self.claude_client.messages.create,
                model="claude-3-5-sonnet-latest",
                max_tokens=4000,
                temperature=0.7,
                system=system_prompt,
                messages=[{"role": "user", "content": context}]
            )

            conversation_data = json.loads(response.content[0].text)

            # Add metadata
            metadata = {
                "variations": [asdict(v) for v in variations],
                "source_testcases": [{
                    "id": case.get('test_case_id'),
                    "name": case.get('test_case_name'),
                    "sheet_name": case.get('sheet_name')
                } for case in testcases]
            }

            return {
                "messages": conversation_data["messages"],
                "metadata": metadata
            }

        except Exception as e:
            print(f"Error generating conversation: {e}")
            return None

    async def process_testcases(
        self,
        all_testcases: List[Dict],
        cases_per_conversation: int = 3,
        num_variations: int = 50,
        dump_frequency: int = 10
    ) -> None:
        """
        Process test cases with checkpointing and periodic saves.

        Args:
            all_testcases: List of all test cases to process
            cases_per_conversation: Number of test cases to combine per conversation
            num_variations: Number of variations to generate
            dump_frequency: How often to save results
        """
        print(f"Generating {num_variations} variations for test cases")

        for i in range(0, len(all_testcases), dump_frequency):
            chunk = all_testcases[i:i + dump_frequency]
            tasks = []

            for testcase in chunk:
                # Find related test cases using vector search
                try:
                    related_cases = self.qdrant_client.search(
                        collection_name=self.config.collection,
                        query_vector=testcase.vector,
                        limit=cases_per_conversation,
                        with_payload=True
                    )

                    related_payloads = [record.payload for record in related_cases]

                    for _ in range(num_variations // len(chunk)):
                        selected_variations = [
                            random.choice(LANGUAGE_VARIATIONS),
                            random.choice(SENIORITY_VARIATIONS),
                            random.choice(DOMAIN_VARIATIONS),
                            random.choice(UNIVERSITY_VARIATIONS)
                        ]

                        tasks.append(self.generate_test_scenarios(
                            related_payloads,
                            selected_variations
                        ))
                except Exception as e:
                    print(f"Error processing testcase: {e}")
                    continue

            print(f"\nProcessing test cases {i+1} to {min(i+dump_frequency, len(all_testcases))}")
            results = await tqdm_asyncio.gather(*tasks)
            conversations = [result for result in results if result is not None]

            if conversations:
                self._save_results(conversations)
                print(f"Saved {len(conversations)} test case variations")

    def _save_results(self, conversations: List[Dict]) -> None:
        """Save generated conversations with append mode."""
        results_file = 'augmented_testcases.json'

        existing_data = self.checkpoint.load_json(results_file, default=[])
        all_data = existing_data + conversations

        # Save with backup
        backup_file = f"{results_file}.bak"
        if self.checkpoint.exists(results_file):
            import shutil
            src = os.path.join(self.checkpoint.checkpoint_dir, results_file)
            dst = os.path.join(self.checkpoint.checkpoint_dir, backup_file)
            if os.path.exists(src):
                shutil.copy(src, dst)

        self.checkpoint.save_json(all_data, results_file)

    def fetch_all_testcases(self) -> List:
        """Fetch all test cases from the configured Qdrant collection."""
        testcases_batch, _ = self.qdrant_client.scroll(
            collection_name=self.config.collection,
            limit=100000,
            with_payload=True,
            with_vectors=True
        )
        return testcases_batch


async def run_augmentation(
    module: str,
    collection: str,
    output_dir: str,
    num_variations: int = 100
) -> None:
    """
    Convenience function to run augmentation for a module.

    Args:
        module: Module name (e.g., Support, Documentation, API)
        collection: Qdrant collection name
        output_dir: Output directory
        num_variations: Number of variations to generate
    """
    config = ModuleConfig(
        name=module,
        collection=collection,
        output_dir=output_dir
    )

    augmentor = TestCaseAugmentor(config)

    try:
        testcases = augmentor.fetch_all_testcases()
        print(f"Starting augmentation for {len(testcases)} test cases")

        await augmentor.process_testcases(
            testcases,
            cases_per_conversation=3,
            num_variations=num_variations,
            dump_frequency=10
        )

    except Exception as e:
        print(f"Error in augmentation: {e}")
        augmentor.save_checkpoint()
