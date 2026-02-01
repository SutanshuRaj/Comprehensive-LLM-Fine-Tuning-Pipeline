"""
Evaluation module for model quality assessment.

Includes:
- LLM-based evaluation (llm_judge)
- Retriever metrics: BLEU, ROUGE, Recall@k (retriever_metrics)
- Reranker metrics: LLM-based relevance (reranker_metrics)
- ColBERT evaluation: MaxSim scoring (colbert_metrics)
"""

from evaluation.llm_judge import LLMJudge, DatasetEvaluator, EvaluationMetrics

__all__ = [
    "LLMJudge",
    "DatasetEvaluator",
    "EvaluationMetrics",
    # Note: retriever_metrics, reranker_metrics, and colbert_metrics
    # are standalone scripts with their own main() functions.
    # Run them directly: python -m evaluation.retriever_metrics
]
