from qdrant_client import AsyncQdrantClient
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from nltk.translate.bleu_score import sentence_bleu
from rouge_score import rouge_scorer
import json
import logging
import requests
import asyncio
from typing import Dict, List
import numpy as np
from anthropic import Anthropic
from nltk.corpus import stopwords
import nltk
import re

from config.settings import QDRANT_URL as _QDRANT_URL, QDRANT_API_KEY as _QDRANT_API_KEY, OLLAMA_URL, ANTHROPIC_API_KEY as _ANTHROPIC_API_KEY

# Global Configuration
import os
QDRANT_URL = _QDRANT_URL.rsplit(':', 1)[0] if ':' in _QDRANT_URL.rsplit('/', 1)[-1] else _QDRANT_URL
QDRANT_API_KEY = _QDRANT_API_KEY
QDRANT_PORT = int(_QDRANT_URL.rsplit(':', 1)[-1]) if ':' in _QDRANT_URL.rsplit('/', 1)[-1] else 80
# Configure collection names via environment or use defaults
COLLECTION_NAMES = os.getenv("COLLECTION_NAMES", "books_collection,forum_collection").split(",")
OLLAMA_BASE_URL = OLLAMA_URL
OLLAMA_EMBED_MODEL = "nomic-embed-text"

# Claude configuration
ANTHROPIC_API_KEY = _ANTHROPIC_API_KEY
ANTHROPIC_MODEL_ID = "claude-3-5-sonnet-latest"
TOP_K = 3  # Number of chunks to retrieve from each collection
INPUT_FILE = "./filtered_slm_tracker/fin.json"
OUTPUT_FILE = "fin_evaluation_results_top3.json"

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Define retry decorators
def qdrant_retry_decorator():
    return retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception_type((requests.exceptions.RequestException, TimeoutError)),
        before_sleep=lambda retry_state: logger.warning(
            f"Retrying Qdrant operation: attempt {retry_state.attempt_number}"
        )
    )

def ollama_retry_decorator():
    return retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=6),
        retry=retry_if_exception_type(requests.exceptions.RequestException),
        before_sleep=lambda retry_state: logger.warning(
            f"Retrying Ollama operation: attempt {retry_state.attempt_number}"
        )
    )

class NomicSearchEvaluator:
    def __init__(self):
        self.client = AsyncQdrantClient(
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
            port=QDRANT_PORT,
            timeout=30
        )
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        self.anthropic_client = Anthropic(api_key=ANTHROPIC_API_KEY)
        
        # Try to load stopwords
        try:
            self.stopwords = set(stopwords.words('english'))
        except LookupError:
            nltk.download('stopwords')
            self.stopwords = set(stopwords.words('english'))
        
    @ollama_retry_decorator()
    def get_embedding(self, text: str) -> List[float]:
        """Get embeddings using Ollama's Nomic embed model"""
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/embeddings",
            json={
                "model": OLLAMA_EMBED_MODEL,
                "prompt": text
            },
            timeout=30
        )
        response.raise_for_status()
        
        embedding = response.json().get('embedding', [])
        logger.info(f"Generated embedding with size: {len(embedding)}")
        return embedding

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=6),
        retry=retry_if_exception_type(Exception),
        before_sleep=lambda retry_state: logger.warning(
            f"Retrying Claude API call: attempt {retry_state.attempt_number}"
        )
    )
    def get_llm_judge_score(self, chunk: str, ground_truth: str) -> float:
        """Get LLM judge score comparing chunk with ground truth using Claude"""
        prompt = f"""
        You are a judge evaluating the quality of information retrieval.
        
        TASK: Rate how well the retrieved chunk can be used to generate the ground truth response.
        
        RETRIEVED CHUNK:
        {chunk}
        
        GROUND TRUTH:
        {ground_truth}
        
        RATING SCALE:
        - 0.0: The chunk is not relevant to the ground truth at all
        - 0.25: The chunk has minimal relevance but lacks key information
        - 0.5: The chunk is moderately relevant with some useful information
        - 0.75: The chunk is highly relevant with most of the necessary information
        - 1.0: The chunk contains all information needed to generate the ground truth
        
        Return only a single number (the score) without any explanation.
        """
        
        try:
            response = self.anthropic_client.messages.create(
                model=ANTHROPIC_MODEL_ID,
                max_tokens=10,
                temperature=0,
                system="You are an expert judge evaluating information retrieval quality. Return only a score number without explanation.",
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            
            result = response.content[0].text.strip()
            
            # Extract numeric score from response
            score_text = ''.join([char for char in result if char.isdigit() or char == '.'])
            score = float(score_text)
            # Ensure score is in valid range
            score = max(0.0, min(1.0, score))
            return score
        except Exception as e:
            logger.warning(f"Failed to get Claude judge score: {e}. Defaulting to 0.")
            return 0.0

    @qdrant_retry_decorator()
    async def _execute_qdrant_query(self, **kwargs):
        """Wrapper for Qdrant query operations with retry logic"""
        return await self.client.query_points(**kwargs)
        
    @qdrant_retry_decorator()
    async def search_collection(self, collection_name: str, query_vector: List[float]) -> List[Dict]:
        """Search for similar chunks in a collection"""
        results = await self._execute_qdrant_query(
            collection_name=collection_name,
            query=query_vector,
            limit=TOP_K,
            with_payload=True,
            using="nomic-embed-text"
        )
        
        # Extract relevant information from results
        processed_results = []
        for point in results.points:
            # Handle different payload structures in different collections
            if collection_name.endswith("_bm25"):
                text = point.payload.get("page_content", "")
            else:
                text = point.payload.get("metadata", {}).get("text", "")
            
            processed_results.append({
                "text": text,
                "score": point.score,
                "collection": collection_name
            })
            
        return processed_results

    def calculate_metrics(self, chunks: List[Dict], ground_truth: str) -> Dict:
        """Calculate metrics for chunks with stopwords removed"""
        # Process ground truth - remove stopwords
        ground_truth_words = [word.lower() for word in re.findall(r'\b\w+\b', ground_truth) 
                             if word.lower() not in self.stopwords]
        ground_truth_filtered = ' '.join(ground_truth_words)
        
        # Track all scores for calculating min, max, avg
        bleu_scores = []
        rouge1_scores = []
        rouge2_scores = []
        rougeL_scores = []
        llm_scores = []
        
        # Process each chunk
        chunk_results = []
        for chunk in chunks:
            chunk_text = chunk["text"]
            if not chunk_text:
                continue
                
            # Process chunk - remove stopwords
            chunk_words = [word.lower() for word in re.findall(r'\b\w+\b', chunk_text) 
                          if word.lower() not in self.stopwords]
            chunk_filtered = ' '.join(chunk_words)
            
            # Calculate BLEU with stopwords removed
            reference = [ground_truth_words]
            candidate = chunk_words
            try:
                bleu_score = sentence_bleu(reference, candidate)
            except Exception as e:
                logger.warning(f"Error calculating BLEU score: {e}")
                bleu_score = 0.0
            
            # Calculate ROUGE scores with stopwords removed
            try:
                rouge_scores = self.rouge_scorer.score(ground_truth_filtered, chunk_filtered)
                rouge1_f = rouge_scores['rouge1'].fmeasure
                rouge2_f = rouge_scores['rouge2'].fmeasure
                rougeL_f = rouge_scores['rougeL'].fmeasure
            except Exception as e:
                logger.warning(f"Error calculating ROUGE scores: {e}")
                rouge1_f = rouge2_f = rougeL_f = 0.0
            
            # Get LLM judge score
            llm_score = self.get_llm_judge_score(chunk_text, ground_truth)
            
            # Track scores
            bleu_scores.append(bleu_score)
            rouge1_scores.append(rouge1_f)
            rouge2_scores.append(rouge2_f)
            rougeL_scores.append(rougeL_f)
            llm_scores.append(llm_score)
            
            # Add result for this chunk
            chunk_results.append({
                "text": chunk_text[:200] + "..." if len(chunk_text) > 200 else chunk_text,
                "collection": chunk["collection"],
                "retrieval_score": chunk["score"],
                "bleu": bleu_score,
                "rouge1": rouge1_f,
                "rouge2": rouge2_f,
                "rougeL": rougeL_f,
                "llm_judge": llm_score
            })
        
        # Calculate aggregate metrics
        metrics = {
            "bleu": {
                "avg": np.mean(bleu_scores) if bleu_scores else 0.0,
                "min": min(bleu_scores) if bleu_scores else 0.0,
                "max": max(bleu_scores) if bleu_scores else 0.0
            },
            "rouge1": {
                "avg": np.mean(rouge1_scores) if rouge1_scores else 0.0,
                "min": min(rouge1_scores) if rouge1_scores else 0.0,
                "max": max(rouge1_scores) if rouge1_scores else 0.0
            },
            "rouge2": {
                "avg": np.mean(rouge2_scores) if rouge2_scores else 0.0,
                "min": min(rouge2_scores) if rouge2_scores else 0.0,
                "max": max(rouge2_scores) if rouge2_scores else 0.0
            },
            "rougeL": {
                "avg": np.mean(rougeL_scores) if rougeL_scores else 0.0,
                "min": min(rougeL_scores) if rougeL_scores else 0.0,
                "max": max(rougeL_scores) if rougeL_scores else 0.0
            },
            "llm_judge": {
                "avg": np.mean(llm_scores) if llm_scores else 0.0,
                "min": min(llm_scores) if llm_scores else 0.0,
                "max": max(llm_scores) if llm_scores else 0.0
            },
            "chunks": chunk_results
        }
        
        # Log results
        logger.info("Evaluation Results (Without Stopwords):")
        logger.info(f"BLEU - Avg: {metrics['bleu']['avg']:.4f}, Min: {metrics['bleu']['min']:.4f}, Max: {metrics['bleu']['max']:.4f}")
        logger.info(f"ROUGE-1 - Avg: {metrics['rouge1']['avg']:.4f}, Min: {metrics['rouge1']['min']:.4f}, Max: {metrics['rouge1']['max']:.4f}")
        logger.info(f"ROUGE-2 - Avg: {metrics['rouge2']['avg']:.4f}, Min: {metrics['rouge2']['min']:.4f}, Max: {metrics['rouge2']['max']:.4f}")
        logger.info(f"ROUGE-L - Avg: {metrics['rougeL']['avg']:.4f}, Min: {metrics['rougeL']['min']:.4f}, Max: {metrics['rougeL']['max']:.4f}")
        logger.info(f"LLM Judge - Avg: {metrics['llm_judge']['avg']:.4f}, Min: {metrics['llm_judge']['min']:.4f}, Max: {metrics['llm_judge']['max']:.4f}")
        
        return metrics

    async def evaluate_query(self, query: str, ground_truth: str) -> Dict:
        """Evaluate a single query against ground truth"""
        logger.info(f"Evaluating query: {query}")
        
        # Get query embedding
        query_vector = self.get_embedding(query)
        
        # Get chunks from both collections
        all_chunks = []
        for collection_name in COLLECTION_NAMES:
            collection_chunks = await self.search_collection(collection_name, query_vector)
            all_chunks.extend(collection_chunks)
            logger.info(f"Retrieved {len(collection_chunks)} chunks from {collection_name}")
        
        # Calculate metrics for all chunks
        metrics = self.calculate_metrics(all_chunks, ground_truth)
        
        return {
            "query": query,
            "ground_truth": ground_truth,
            "metrics": metrics
        }

    async def evaluate_all_queries(self, queries_data: List[Dict]) -> Dict:
        """Evaluate all queries and calculate final aggregate scores"""
        results = []
        
        # Track metrics across all queries
        all_bleu_avgs = []
        all_rouge1_avgs = []
        all_rouge2_avgs = []
        all_rougeL_avgs = []
        all_llm_judge_avgs = []
        
        for item in queries_data:
            query = item.get("query", "")
            response = item.get("response", "")
            
            if not query or not response:
                logger.warning(f"Skipping item with missing query or response: {item}")
                continue
            
            result = await self.evaluate_query(query, response)
            results.append(result)
            
            # Collect average metrics for final aggregation
            metrics = result.get("metrics", {})
            all_bleu_avgs.append(metrics.get("bleu", {}).get("avg", 0.0))
            all_rouge1_avgs.append(metrics.get("rouge1", {}).get("avg", 0.0))
            all_rouge2_avgs.append(metrics.get("rouge2", {}).get("avg", 0.0))
            all_rougeL_avgs.append(metrics.get("rougeL", {}).get("avg", 0.0))
            all_llm_judge_avgs.append(metrics.get("llm_judge", {}).get("avg", 0.0))
        
        # Calculate final aggregate scores
        final_aggregate = {
            "bleu": {
                "avg": np.mean(all_bleu_avgs) if all_bleu_avgs else 0.0,
                "min": min(all_bleu_avgs) if all_bleu_avgs else 0.0,
                "max": max(all_bleu_avgs) if all_bleu_avgs else 0.0
            },
            "rouge1": {
                "avg": np.mean(all_rouge1_avgs) if all_rouge1_avgs else 0.0,
                "min": min(all_rouge1_avgs) if all_rouge1_avgs else 0.0,
                "max": max(all_rouge1_avgs) if all_rouge1_avgs else 0.0
            },
            "rouge2": {
                "avg": np.mean(all_rouge2_avgs) if all_rouge2_avgs else 0.0,
                "min": min(all_rouge2_avgs) if all_rouge2_avgs else 0.0,
                "max": max(all_rouge2_avgs) if all_rouge2_avgs else 0.0
            },
            "rougeL": {
                "avg": np.mean(all_rougeL_avgs) if all_rougeL_avgs else 0.0,
                "min": min(all_rougeL_avgs) if all_rougeL_avgs else 0.0,
                "max": max(all_rougeL_avgs) if all_rougeL_avgs else 0.0
            },
            "llm_judge": {
                "avg": np.mean(all_llm_judge_avgs) if all_llm_judge_avgs else 0.0,
                "min": min(all_llm_judge_avgs) if all_llm_judge_avgs else 0.0,
                "max": max(all_llm_judge_avgs) if all_llm_judge_avgs else 0.0
            }
        }
        
        # Log final aggregate scores
        logger.info("\n=========== FINAL EVALUATION RESULTS ===========")
        logger.info(f"Total queries evaluated: {len(results)}")
        logger.info(f"BLEU Avg: {final_aggregate['bleu']['max']:.4f}")
        logger.info(f"ROUGE-1 Avg: {final_aggregate['rouge1']['max']:.4f}")
        logger.info(f"ROUGE-2 Avg: {final_aggregate['rouge2']['max']:.4f}")
        logger.info(f"ROUGE-L Avg: {final_aggregate['rougeL']['max']:.4f}")
        logger.info(f"LLM Judge Avg: {final_aggregate['llm_judge']['max']:.4f}")
        logger.info("================================================")
        
        # Return final results
        return {
            "query_results": results,
            "final_aggregate": final_aggregate
        }

async def main():
    # Load input data
    try:
        with open(INPUT_FILE, 'r') as f:
            queries_data = json.load(f)
        logger.info(f"Loaded {len(queries_data)} queries from {INPUT_FILE}")
    except Exception as e:
        logger.error(f"Failed to load input file: {e}")
        return
    
    # Initialize evaluator
    evaluator = NomicSearchEvaluator()
    
    # Evaluate all queries and get aggregate results
    evaluation_results = await evaluator.evaluate_all_queries(queries_data)
    
    # Extract individual query results and final aggregates
    query_results = evaluation_results.get("query_results", [])
    final_aggregate = evaluation_results.get("final_aggregate", {})
    
    # Prepare output structure
    output_data = {
        "query_results": query_results,
        "final_aggregate": final_aggregate
    }
    
    # Save results to output file
    try:
        with open(OUTPUT_FILE, 'w') as f:
            json.dump(output_data, f, indent=2)
        logger.info(f"Results saved to {OUTPUT_FILE}")
    except Exception as e:
        logger.error(f"Failed to save results: {e}")
        logger.info("Final Aggregate Results:")
        logger.info(json.dumps(final_aggregate, indent=2))

if __name__ == "__main__":
    asyncio.run(main())