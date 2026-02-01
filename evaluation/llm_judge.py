"""
LLM-based evaluation judge for conversation quality assessment.

Uses vLLM or other inference servers to evaluate model responses
against reference responses using multiple quality metrics.
"""

import os
import json
import time
import asyncio
import aiohttp
import numpy as np
from typing import List, Dict, Optional
from dataclasses import dataclass
from scipy import stats
from tqdm import tqdm

from clients.vllm_client import VLLMClient, Conversation, batch_iterator
from config.settings import VLLM_URL


@dataclass
class EvaluationMetrics:
    """Evaluation metrics for a single response."""
    factual_accuracy_score: float = 0.0
    query_satisfaction_score: float = 0.0
    completeness_score: float = 0.0
    language_quality_score: float = 0.0
    conciseness_score: float = 0.0
    reasoning_logic_score: float = 0.0
    missing_key_points: List[str] = None
    factual_errors: List[str] = None
    hallucinations: List[str] = None

    def __post_init__(self):
        self.missing_key_points = self.missing_key_points or []
        self.factual_errors = self.factual_errors or []
        self.hallucinations = self.hallucinations or []


EVALUATION_PROMPT = """You are an expert QnA evaluation oracle. Analyze the following conversation and responses, then output a JSON evaluation object with detailed scoring metrics.

Context:
{history}

Reference Response:
{reference}

Model Response:
{model_response}

Output a JSON object with exactly this structure:
{{
    "factual_accuracy_score": <number 0-10>,
    "factual_accuracy_explanation": "<detailed explanation of factual correctness, errors, and citations>",

    "query_satisfaction_score": <number 0-10>,
    "query_satisfaction_explanation": "<explanation of how well the response addresses the original query>",

    "completeness_score": <number 0-10>,
    "completeness_explanation": "<explanation of whether all aspects of the query were addressed>",

    "language_quality_score": <number 0-10>,
    "language_quality_explanation": "<evaluation of grammar, clarity, coherence, and style>",

    "conciseness_score": <number 0-10>,
    "conciseness_explanation": "<assessment of response length and information density>",

    "reasoning_logic_score": <number 0-10>,
    "reasoning_logic_explanation": "<evaluation of logical flow and reasoning quality>",

    "missing_key_points": [],
    "factual_errors": [],
    "hallucinations": []
}}

Scoring Guidelines:
- Factual Accuracy (0-10): Assess correctness of facts, presence of verifiable information
- Query Satisfaction (0-10): How directly and effectively the response answers the query
- Completeness (0-10): Whether all aspects of the query are addressed
- Language Quality (0-10): Grammar, clarity, coherence, and professional tone
- Conciseness (0-10): Appropriate length and information density
- Reasoning & Logic (0-10): Quality of explanations and logical flow

Rules:
1. Output ONLY the JSON object
2. All scores must be numbers between 0 and 10
3. All fields are required
4. Explanations must be detailed and specific
5. missing_key_points, factual_errors, and hallucinations must be arrays
6. Be extremely strict with factual accuracy scoring
7. Identify any potential hallucinations or unsupported claims"""


class LLMJudge:
    """
    Async LLM-based judge for evaluating conversation responses.

    Uses a separate LLM (typically a reasoning model) to evaluate
    the quality of responses against reference answers.
    """

    def __init__(
        self,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: str = "Qwen/QwQ-32B",
        batch_size: int = 30,
        max_retries: int = 3,
        retry_delay: int = 5
    ):
        self.api_url = (api_url or VLLM_URL or "http://localhost:8000").rstrip('/')
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.model = model
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.session: Optional[aiohttp.ClientSession] = None
        self.semaphore = asyncio.Semaphore(batch_size)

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

    def format_history(self, conversation: Conversation) -> str:
        """Format conversation history for the evaluation prompt."""
        formatted = ""
        for msg in conversation.messages:
            role = "Human" if msg["role"] == "user" else "Assistant"
            formatted += f"{role}: {msg['content']}\n\n"
        return formatted.strip()

    def _get_error_evaluation(self, error_msg: str) -> Dict:
        """Return a standardized error evaluation structure."""
        print(f"Evaluation error: {error_msg}")
        return {
            "factual_accuracy_score": 0,
            "factual_accuracy_explanation": f"Error: {error_msg}",
            "query_satisfaction_score": 0,
            "query_satisfaction_explanation": f"Error: {error_msg}",
            "completeness_score": 0,
            "completeness_explanation": f"Error: {error_msg}",
            "language_quality_score": 0,
            "language_quality_explanation": f"Error: {error_msg}",
            "conciseness_score": 0,
            "conciseness_explanation": f"Error: {error_msg}",
            "reasoning_logic_score": 0,
            "reasoning_logic_explanation": f"Error: {error_msg}",
            "missing_key_points": [],
            "factual_errors": [],
            "hallucinations": [],
            "error": error_msg
        }

    def _parse_json_response(self, response_text: str) -> Dict:
        """Extract and parse JSON from LLM response."""
        # Handle reasoning model outputs with </think> tags
        if "</think>" in response_text:
            response_text = response_text.split("</think>")[1]

        # Extract JSON from code blocks
        if "```json" in response_text:
            json_text = response_text.split("```json")[1].split("```")[0]
        elif "```" in response_text:
            json_text = response_text.split("```")[1].split("```")[0]
        else:
            json_text = response_text

        return json.loads(json_text.strip())

    async def evaluate_single(self, prompt: str) -> Dict:
        """Evaluate a single conversation using the LLM judge."""
        for attempt in range(self.max_retries):
            try:
                session = await self.init_session()
                async with session.post(
                    f"{self.api_url}/chat/completions",
                    json={
                        "messages": [
                            {
                                "role": "system",
                                "content": "You are a direct evaluator. Only output JSON objects without any additional tokens or thinking process."
                            },
                            {"role": "user", "content": prompt}
                        ],
                        "model": self.model,
                        "temperature": 0.01,
                        "max_tokens": 8192,
                    },
                    timeout=60
                ) as response:
                    if response.status != 200:
                        error = await response.text()
                        print(f"Attempt {attempt + 1}/{self.max_retries}: API error")
                        if attempt < self.max_retries - 1:
                            await asyncio.sleep(self.retry_delay)
                            continue
                        return self._get_error_evaluation(f"HTTP {response.status}: {error}")

                    result = await response.json()
                    response_text = result['choices'][0]['message']['content'].strip()

                    try:
                        evaluation = self._parse_json_response(response_text)

                        # Convert scores to float
                        score_fields = [
                            'factual_accuracy_score',
                            'query_satisfaction_score',
                            'completeness_score',
                            'language_quality_score',
                            'conciseness_score',
                            'reasoning_logic_score'
                        ]

                        for field in score_fields:
                            try:
                                evaluation[field] = float(evaluation.get(field, 0))
                            except (ValueError, TypeError):
                                evaluation[field] = 0.0

                        return evaluation

                    except json.JSONDecodeError as e:
                        print(f"JSON parsing error: {e}")
                        if attempt < self.max_retries - 1:
                            await asyncio.sleep(self.retry_delay)
                            continue
                        return self._get_error_evaluation(f"JSON parsing error: {e}")

            except Exception as e:
                print(f"Attempt {attempt + 1}/{self.max_retries}: {e}")
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay)
                    continue
                return self._get_error_evaluation(str(e))

        return self._get_error_evaluation("Max retries exceeded")

    async def evaluate_batch(self, batch: List[Conversation]) -> List[Dict]:
        """Evaluate a batch of conversations concurrently."""
        async with self.semaphore:
            tasks = []
            for conv in batch:
                history = self.format_history(conv)
                prompt = EVALUATION_PROMPT.format(
                    history=history,
                    reference=conv.reference_response,
                    model_response=conv.model_response
                )
                tasks.append(self.evaluate_single(prompt))

            results = await asyncio.gather(*tasks)

            # Add context to results
            for i, conv in enumerate(batch):
                results[i]["history"] = self.format_history(conv)
                results[i]["reference"] = conv.reference_response
                results[i]["model"] = conv.model_response

            return results


class DatasetEvaluator:
    """
    Evaluator for complete datasets with checkpointing and statistics.
    """

    # Metric weights for weighted harmonic mean
    METRIC_WEIGHTS = {
        'factual_accuracy_score': 0.25,
        'query_satisfaction_score': 0.20,
        'completeness_score': 0.15,
        'language_quality_score': 0.15,
        'conciseness_score': 0.10,
        'reasoning_logic_score': 0.15
    }

    def __init__(
        self,
        judge: LLMJudge,
        vllm_client: VLLMClient,
        batch_size: int = 4,
        checkpoint_dir: str = "checkpoints"
    ):
        self.judge = judge
        self.vllm_client = vllm_client
        self.batch_size = batch_size
        self.checkpoint_interval = 10
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

    def save_checkpoint(self, results: Dict, iteration: int, total: int, prefix: str):
        """Save evaluation checkpoint."""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(
            self.checkpoint_dir,
            f"{prefix}_checkpoint_{iteration}of{total}_{timestamp}.json"
        )
        try:
            with open(filepath, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\nCheckpoint saved: {filepath}")
        except Exception as e:
            print(f"Error saving checkpoint: {e}")

    def load_data(self, file_path: str) -> List[Conversation]:
        """Load conversation data from JSON file."""
        conversations = []
        with open(file_path, 'r') as f:
            data = json.load(f)

        for item in data:
            messages = item['messages']
            reference = messages[-1]['content']
            messages = messages[:-1]

            conversations.append(Conversation(
                messages=messages,
                reference_response=reference,
                model_response=""
            ))

        return conversations

    def calculate_weighted_harmonic_mean(self, scores: Dict[str, float]) -> float:
        """Calculate weighted harmonic mean of scores."""
        valid_scores = []
        valid_weights = []

        for metric, score in scores.items():
            if metric in self.METRIC_WEIGHTS and score > 0:
                valid_scores.append(score)
                valid_weights.append(self.METRIC_WEIGHTS[metric])

        if not valid_scores:
            return 0

        weights = np.array(valid_weights)
        scores_arr = np.array(valid_scores)

        return len(scores_arr) / np.sum(weights / scores_arr)

    async def evaluate_dataset(
        self,
        conversations: List[Conversation],
        sample_fraction: float = 1.0,
        seed: int = 42,
        prefix: str = "evaluation"
    ) -> Dict:
        """Evaluate dataset with sampling and checkpointing."""
        np.random.seed(seed)
        sample_size = max(1, int(len(conversations) * sample_fraction))

        sampled_indices = np.random.choice(
            len(conversations),
            size=sample_size,
            replace=False
        )
        sampled = [conversations[i] for i in sampled_indices]

        print(f"Sampling {sample_size} of {len(conversations)} conversations")

        # Generate model responses
        responses = await self.vllm_client.generate_batch_with_checkpoint(
            sampled,
            batch_size=self.batch_size,
            prefix=f"{prefix}_generation"
        )

        for conv, response in zip(sampled, responses):
            conv.model_response = response

        # Evaluate
        results = []
        batches = list(batch_iterator(sampled, self.batch_size))

        for batch_idx, batch in enumerate(tqdm(batches, desc="Evaluating")):
            batch_results = await self.judge.evaluate_batch(batch)
            results.extend(batch_results)

            # Checkpoint at intervals
            processed = (batch_idx + 1) * self.batch_size
            if processed % self.checkpoint_interval == 0 or processed >= len(sampled):
                summary = self._compute_summary(results, len(conversations), sampled_indices, seed)
                self.save_checkpoint(summary, processed, len(sampled), prefix)

        return self._compute_summary(results, len(conversations), sampled_indices, seed)

    def _compute_summary(
        self,
        results: List[Dict],
        total_conversations: int,
        sampled_indices: np.ndarray,
        seed: int
    ) -> Dict:
        """Compute summary statistics from results."""
        metrics = {
            'factual_accuracy': [],
            'query_satisfaction': [],
            'completeness': [],
            'language_quality': [],
            'conciseness': [],
            'reasoning_logic': []
        }

        total_errors = 0
        total_hallucinations = 0
        total_missing = 0
        weighted_scores = []

        for result in results:
            for metric in metrics:
                try:
                    score = float(result.get(f'{metric}_score', 0))
                    metrics[metric].append(score)
                except (ValueError, TypeError):
                    metrics[metric].append(0)

            total_errors += len(result.get('factual_errors', []))
            total_hallucinations += len(result.get('hallucinations', []))
            total_missing += len(result.get('missing_key_points', []))

            try:
                scores = {f'{m}_score': result.get(f'{m}_score', 0) for m in metrics}
                weighted_scores.append(self.calculate_weighted_harmonic_mean(scores))
            except Exception:
                weighted_scores.append(0)

        return {
            "total_conversations": total_conversations,
            "sampled_conversations": len(results),
            "sampled_indices": sampled_indices.tolist(),
            "random_seed": seed,

            # Averages
            "avg_factual_accuracy": float(np.mean([x for x in metrics['factual_accuracy'] if x])),
            "avg_query_satisfaction": float(np.mean([x for x in metrics['query_satisfaction'] if x])),
            "avg_completeness": float(np.mean([x for x in metrics['completeness'] if x])),
            "avg_language_quality": float(np.mean([x for x in metrics['language_quality'] if x])),
            "avg_conciseness": float(np.mean([x for x in metrics['conciseness'] if x])),
            "avg_reasoning_logic": float(np.mean([x for x in metrics['reasoning_logic'] if x])),

            # Standard deviations
            "std_factual_accuracy": float(np.std([x for x in metrics['factual_accuracy'] if x])),
            "std_query_satisfaction": float(np.std([x for x in metrics['query_satisfaction'] if x])),
            "std_completeness": float(np.std([x for x in metrics['completeness'] if x])),
            "std_language_quality": float(np.std([x for x in metrics['language_quality'] if x])),
            "std_conciseness": float(np.std([x for x in metrics['conciseness'] if x])),
            "std_reasoning_logic": float(np.std([x for x in metrics['reasoning_logic'] if x])),

            # Error counts
            "total_factual_errors": total_errors,
            "total_hallucinations": total_hallucinations,
            "total_missing_points": total_missing,

            # Aggregate
            "weighted_scores": weighted_scores,
            "final_weighted_harmonic_mean": float(np.mean(weighted_scores)),

            "individual_evaluations": results
        }


async def main():
    """Example usage of the LLM judge."""
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate model responses with LLM judge")
    parser.add_argument("--input", "-i", required=True, help="Input JSON file")
    parser.add_argument("--output", "-o", help="Output file prefix")
    parser.add_argument("--vllm-url", default=os.getenv("VLLM_URL", "http://localhost:8000"))
    parser.add_argument("--judge-url", default=os.getenv("VLLM_JUDGE_URL", "http://localhost:8001"))
    parser.add_argument("--sample", type=float, default=1.0, help="Sample fraction")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)

    args = parser.parse_args()

    # Initialize clients
    vllm_client = VLLMClient(
        api_url=args.vllm_url,
        checkpoint_prefix="eval_generation"
    )

    judge = LLMJudge(
        api_url=args.judge_url,
        batch_size=args.batch_size
    )

    evaluator = DatasetEvaluator(judge, vllm_client, batch_size=args.batch_size)

    try:
        conversations = evaluator.load_data(args.input)

        results = await evaluator.evaluate_dataset(
            conversations,
            sample_fraction=args.sample,
            seed=args.seed,
            prefix=args.output or "evaluation"
        )

        # Save final results
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_file = f"{args.output or 'evaluation'}_results_{timestamp}.json"
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)

        print("\n" + "=" * 50)
        print("Evaluation Summary")
        print("=" * 50)
        print(f"\nFactual Accuracy:    {results['avg_factual_accuracy']:.2f} +/- {results['std_factual_accuracy']:.2f}")
        print(f"Query Satisfaction:  {results['avg_query_satisfaction']:.2f} +/- {results['std_query_satisfaction']:.2f}")
        print(f"Completeness:        {results['avg_completeness']:.2f} +/- {results['std_completeness']:.2f}")
        print(f"Language Quality:    {results['avg_language_quality']:.2f} +/- {results['std_language_quality']:.2f}")
        print(f"Conciseness:         {results['avg_conciseness']:.2f} +/- {results['std_conciseness']:.2f}")
        print(f"Reasoning & Logic:   {results['avg_reasoning_logic']:.2f} +/- {results['std_reasoning_logic']:.2f}")
        print(f"\nFinal Score:         {results['final_weighted_harmonic_mean']:.2f}")
        print(f"\nResults saved to:    {output_file}")

    finally:
        await judge.close()
        await vllm_client.close()


if __name__ == "__main__":
    asyncio.run(main())
