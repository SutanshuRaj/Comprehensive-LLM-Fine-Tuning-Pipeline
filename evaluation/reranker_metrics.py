import asyncio
import json
import logging
import re
import os
import numpy as np
from typing import List, Dict, Any, Tuple, Optional, Set
from langchain_ollama import OllamaEmbeddings
from qdrant_client import AsyncQdrantClient
from langchain_core.messages import HumanMessage, SystemMessage
import hashlib
from langchain_openai import ChatOpenAI
import torch

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

from config.settings import QDRANT_URL as _QDRANT_URL, QDRANT_API_KEY as _QDRANT_API_KEY, OLLAMA_URL, ANTHROPIC_API_KEY as _ANTHROPIC_API_KEY, VLLM_URL

# Global environment variables - from config
PROD_QDRANT_URL = _QDRANT_URL.rsplit(':', 1)[0] if ':' in _QDRANT_URL.rsplit('/', 1)[-1] else _QDRANT_URL
PROD_QDRANT_API_KEY = _QDRANT_API_KEY
PROD_QDRANT_PORT = int(_QDRANT_URL.rsplit(':', 1)[-1]) if ':' in _QDRANT_URL.rsplit('/', 1)[-1] else 80
EMBEDDINGS_NAME = "nomic-embed-text"
# Configure collection names via environment or use defaults
BOOKS_COLLECTION_NAME = os.getenv("BOOKS_COLLECTION", "books_collection")
SUPPORT_FORUM_COLLECTION_NAME = os.getenv("FORUM_COLLECTION", "forum_collection")
ANTHROPIC_API_KEY = _ANTHROPIC_API_KEY
ANTHROPIC_MODEL_ID = "claude-3-5-sonnet-latest"
VLLM_CONFIG_SMALL: Dict = {
    "api_base": VLLM_URL or "http://localhost:8000/v1",
    "auth_token": os.getenv("VLLM_AUTH_TOKEN", ""),
    "model_id": os.getenv("VLLM_MODEL_ID", "Qwen/Qwen2.5-3B-Instruct-AWQ")
}

# Define different reranker models
COLBERT_MODEL = "colbert-ir/colbertv2.0"

# System prompt for categorical LLM reranker
LLM_RERANKER_SYSTEM_PROMPT = """You are an expert at evaluating search results for enterprise systems documentation.

I'll give you a user query and a search result. Rate the relevance of the result to the query with extreme precision.

For the query: "Tell me the steps to reverse the journal"

Relevance ratings:
- HIGH: Text contains explicit step-by-step instructions or specific UI navigation paths to perform journal reversal. Look for action verbs, UI element names (like buttons, menus, pages), and sequential procedures.
  Example: "To reverse a journal: 1) Go to Edit Journal page, 2) Select Reverse from the Journal Actions menu..."

- MEDIUM: Text provides general information about journal reversals but lacks complete step-by-step instructions. Contains some useful information but doesn't fully address how to perform the action.
  Example: "You can reverse journals manually by selecting a reversal action in the user interface..."

- LOW: Text only mentions journal reversals tangentially or discusses related concepts without providing any procedural information about how to perform a reversal.
  Example: "Journal reversals are subject to accounting period restrictions..."

Return only a single word: HIGH, MEDIUM, or LOW.
"""

class LLMReranker:
    """
    Reranker that uses an LLM to categorize and rank search results using 
    categorical ratings (HIGH, MEDIUM, LOW) with a retry mechanism.
    """
    
    def __init__(
        self, 
        llm_model,
        system_prompt: str = LLM_RERANKER_SYSTEM_PROMPT,
        max_retries: int = 3,
        retry_delay: float = 1.0
    ):
        self.llm = llm_model
        self.system_prompt = system_prompt
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        # Priority order for categories (highest first)
        self.categories = ["HIGH", "MEDIUM", "LOW"]
        logger.info(f"Initialized LLM reranker with {max_retries} max retries")
    
    async def _get_relevance_category(self, query: str, text: str, retry_count: int = 0) -> str:
        """Get relevance category from LLM with retry logic."""
        if retry_count >= self.max_retries:
            logger.warning(f"Maximum retries ({self.max_retries}) reached. Using default category MEDIUM.")
            return "MEDIUM"  # Default medium category
        
        try:
            messages = [
                SystemMessage(content=self.system_prompt),
                HumanMessage(content=f"Query: {query}\n\nResult: {text}")
            ]
            
            # Get relevance rating from LLM
            response = await self.llm.ainvoke(messages)
            content = response.content.strip().upper()
            
            # Check for expected rating values
            if "HIGH" in content:
                return "HIGH"
            elif "MEDIUM" in content:
                return "MEDIUM"
            elif "LOW" in content:
                return "LOW"
            else:
                # If response doesn't contain expected rating, retry
                logger.warning(f"LLM didn't return a valid rating. Response: {content}. Retrying ({retry_count+1}/{self.max_retries})")
                await asyncio.sleep(self.retry_delay * (retry_count + 1))  # Exponential backoff
                return await self._get_relevance_category(query, text, retry_count + 1)
                
        except Exception as e:
            logger.error(f"Error getting LLM relevance category (attempt {retry_count+1}): {str(e)}")
            if retry_count < self.max_retries - 1:
                await asyncio.sleep(self.retry_delay * (retry_count + 1))  # Exponential backoff
                return await self._get_relevance_category(query, text, retry_count + 1)
            else:
                return "MEDIUM"  # Default medium category
    
    async def rerank(
        self, 
        query: str, 
        results: List[Any],
        top_k: int
    ) -> List[Any]:
        """
        Rerank search results using the LLM to assign categories.
        Results are grouped by category (HIGH, MEDIUM, LOW) and returned in that order.
        """
        if not results:
            logger.warning("No results to rerank")
            return []
        
        try:
            # Dictionary to store results by category
            categorized_results = {category: [] for category in self.categories}
            logger.info(f"Categorizing {len(results)} results with LLM")
            
            # Process each result one by one
            for point in results:
                text = point.payload['metadata']['text']
                truncated_text = text[:2000] if len(text) > 2000 else text
                
                # Get relevance category with retry mechanism
                category = await self._get_relevance_category(query, truncated_text)
                
                # Store the result in the appropriate category group
                categorized_results[category].append(point)
                logger.debug(f"Result categorized as: {category}")
            
            # Log category counts
            for category in self.categories:
                logger.info(f"{category} results: {len(categorized_results[category])}")
            
            # Combine all results in priority order (HIGH, then MEDIUM, then LOW)
            reranked_results = []
            for category in self.categories:
                reranked_results.extend(categorized_results[category])
            
            # Return only the top_k results
            return reranked_results[:top_k]
            
        except Exception as e:
            logger.error(f"Error in LLM reranking: {str(e)}")
            logger.warning("Falling back to original ranking")
            return results[:top_k]


class QdrantRetriever:
    """Retriever that uses Qdrant for vector search."""
    
    def __init__(
        self,
        embeddings,
        books_collection_name: str = BOOKS_COLLECTION_NAME,
        forum_collection_name: str = SUPPORT_FORUM_COLLECTION_NAME,
    ):
        self.embeddings = embeddings
        self.books_collection_name = books_collection_name
        self.forum_collection_name = forum_collection_name
        
        self.qdrant_client = AsyncQdrantClient(
            url=PROD_QDRANT_URL,
            api_key=PROD_QDRANT_API_KEY,
            port=PROD_QDRANT_PORT
        )
        
        logger.info(f"Initialized QdrantRetriever with collections: {books_collection_name} and {forum_collection_name}")

    async def query_collection(self, query_embeddings: List[float], collection_name: str, topk: int):
        """Query a single collection and return results."""
        try:
            MAX_RETRIES = 3
            retry_count = 0
            
            while retry_count < MAX_RETRIES:
                try:
                    response = await self.qdrant_client.query_points(
                        collection_name=collection_name,
                        query=query_embeddings,
                        limit=topk,
                        with_payload=True,
                        using="nomic-embed-text"
                    )
                    
                    return response.points
                    
                except Exception as e:
                    retry_count += 1
                    logger.error(f"Collection query attempt {retry_count} failed: {str(e)}")
                    if retry_count >= MAX_RETRIES:
                        raise
                    await asyncio.sleep(1 * retry_count)
            
            return []
        
        except Exception as e:
            logger.error(f"Error querying collection {collection_name}: {str(e)}")
            return []

    def normalize_scores(self, results):
        """
        Normalize similarity scores within a collection to the range [0, 1].
        This makes scores comparable across different collections.
        """
        if not results:
            return results
            
        # Create a copy to avoid modifying the original objects
        normalized_results = []
        for point in results:
            # Create a copy of the point (this is a simplified approach - actual implementation would depend on point structure)
            normalized_point = point
            normalized_results.append(normalized_point)
            
        max_score = max(point.score for point in normalized_results)
        min_score = min(point.score for point in normalized_results)
        
        # Only normalize if there's a range of scores
        if max_score != min_score:
            for point in normalized_results:
                point.score = (point.score - min_score) / (max_score - min_score)
                
        # Add metadata about the collection for debugging
        for point in normalized_results:
            if 'metadata' in point.payload and 'source' not in point.payload['metadata']:
                point.payload['metadata']['collection_source'] = 'normalized'
                
        return normalized_results
    
    async def retrieve(self, query: str, topk: int = 10):
        """Retrieve documents from both collections with normalized scores."""
        try:
            logger.info(f"Processing query: {query}")
            
            # Get query embeddings
            query_embeddings = await self.embeddings.aembed_query(query)
            
            # Query both collections in parallel
            books_task = self.query_collection(query_embeddings, self.books_collection_name, topk)
            forum_task = self.query_collection(query_embeddings, self.forum_collection_name, topk)
            
            books_results, forum_results = await asyncio.gather(books_task, forum_task)
            
            # Add source information for debugging
            for point in books_results:
                if 'metadata' in point.payload:
                    point.payload['metadata']['source'] = 'books'
            
            for point in forum_results:
                if 'metadata' in point.payload:
                    point.payload['metadata']['source'] = 'forum'
            
            # Log the distribution of scores before normalization
            if books_results:
                books_scores = [point.score for point in books_results]
                logger.debug(f"Books scores before normalization - min: {min(books_scores):.4f}, max: {max(books_scores):.4f}, avg: {sum(books_scores)/len(books_scores):.4f}")
            
            if forum_results:
                forum_scores = [point.score for point in forum_results]
                logger.debug(f"Forum scores before normalization - min: {min(forum_scores):.4f}, max: {max(forum_scores):.4f}, avg: {sum(forum_scores)/len(forum_results):.4f}")
            
            # Normalize scores within each collection
            normalized_books = self.normalize_scores(books_results)
            normalized_forum = self.normalize_scores(forum_results)
            
            # Method 1: Combine with normalized scores and sort
            combined_results = normalized_books + normalized_forum
            combined_results.sort(key=lambda x: x.score, reverse=True)
            
            # Log the top results after combining
            logger.debug(f"Top {min(5, len(combined_results))} results after normalization and combining:")
            for i, point in enumerate(combined_results[:5]):
                source = point.payload.get('metadata', {}).get('source', 'unknown')
                logger.debug(f"Rank {i+1}: Score {point.score:.4f}, Source: {source}")
            
            return combined_results
            
        except Exception as e:
            logger.error(f"Error in retrieve: {str(e)}")
            raise


class RerankerEvaluator:
    """Evaluator for comparing different reranking approaches."""
    
    def __init__(
        self,
        embeddings,
        llm_model=None,
    ):
        self.embeddings = embeddings
        self.llm = llm_model
        self.retriever = QdrantRetriever(embeddings)
        
        # Initialize rerankers
        self.rerankers = {}
        
        # Add LLM reranker if LLM is provided
        if self.llm:
            self.rerankers["llm"] = LLMReranker(
                llm_model=self.llm,
                system_prompt=LLM_RERANKER_SYSTEM_PROMPT,
                max_retries=3,
                retry_delay=1.0
            )
    
    def _filter_and_sort_ground_truth(self, ground_truth_chunks: List[Dict], threshold: float = 0.5):
        """
        Filter ground truth chunks by llm_judge score and sort them by score.
        """
        # Filter chunks by llm_judge score
        filtered_chunks = [chunk for chunk in ground_truth_chunks if chunk.get('llm_judge', 0) >= threshold]
        if not filtered_chunks:
            logger.warning(f"No ground truth chunks with llm_judge score >= {threshold}")
            return []
        
        # Sort by llm_judge score in descending order
        sorted_chunks = sorted(filtered_chunks, key=lambda x: x.get('llm_judge', 0), reverse=True)
        
        return sorted_chunks

    def _texts_match(self, text1, text2, chars_to_compare=100):
        """
        Compare two text strings by their first N characters to handle truncation issues.
        """
        # Handle None or empty strings
        if not text1 or not text2:
            return False
        
        # Truncate both texts to the specified length for comparison
        trunc1 = text1[:chars_to_compare].strip()
        trunc2 = text2[:chars_to_compare].strip()
        
        # Check if one is a substring of the other (to handle slight truncation differences)
        if len(trunc1) > len(trunc2):
            return trunc2 in trunc1
        else:
            return trunc1 in trunc2

    def _compute_precision_recall(self, 
                                reranked_results: List[Any], 
                                ground_truth_chunks: List[Dict], 
                                top_k: int = 3,
                                chars_to_compare: int = 50):
        """Compute precision and recall for reranked results compared to ground truth."""
        # First filter and sort ground truth chunks by llm_judge score
        filtered_ground_truth = self._filter_and_sort_ground_truth(ground_truth_chunks)
        
        # If no chunks pass the filter, return zeros
        if not filtered_ground_truth:
            return {"precision": 0, "recall": 0, "f1": 0}
        
        # Extract text from reranked results
        reranked_texts = [result.payload['metadata']['text'] for result in reranked_results[:top_k]]
        
        # Extract text from filtered ground truth chunks
        ground_truth_texts = [chunk['text'] for chunk in filtered_ground_truth[:top_k]]
        
        # Calculate matches using partial text comparison
        matched_gt = set()
        matched_reranked = set()
        
        for i, gt_text in enumerate(ground_truth_texts):
            for j, reranked_text in enumerate(reranked_texts):
                if self._texts_match(gt_text, reranked_text, chars_to_compare):
                    matched_gt.add(i)
                    matched_reranked.add(j)
                    logger.debug(f"Match found between ground truth #{i+1} and reranked #{j+1}")
        
        # Calculate precision and recall
        precision = len(matched_reranked) / len(reranked_texts) if reranked_texts else 0
        recall = len(matched_gt) / len(ground_truth_texts) if ground_truth_texts else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1
        }

    def _compute_hit_rate(self, 
                        reranked_results: List[Any], 
                        ground_truth_chunks: List[Dict],
                        chars_to_compare: int = 50):
        """
        Compute hit rate - what percentage of ground truth results appear in reranked results.
        Ground truth chunks should already be filtered for quality (llm_judge >= threshold).
        """
        # If no filtered chunks, return zero
        if not ground_truth_chunks:
            return 0
        
        # Extract text from all reranked results
        reranked_texts = [result.payload['metadata']['text'] for result in reranked_results]
        
        # Extract text from all ground truth chunks (already filtered by the caller)
        ground_truth_texts = [chunk['text'] for chunk in ground_truth_chunks]
        
        # Calculate matches using partial text comparison
        hits = 0
        for i, gt_text in enumerate(ground_truth_texts):
            for j, reranked_text in enumerate(reranked_texts):
                if self._texts_match(gt_text, reranked_text, chars_to_compare):
                    hits += 1
                    logger.debug(f"Hit: Ground truth #{i+1} found in reranked results at position {j+1}")
                    break  # Count each ground truth text only once
        
        # Return the percentage of ground truth chunks that were found
        return hits / len(ground_truth_texts)

    def _compute_ndcg(self, 
                    reranked_results: List[Any], 
                    ground_truth_chunks: List[Dict],
                    top_k: int = 3,
                    chars_to_compare: int = 50):
        """Compute Normalized Discounted Cumulative Gain (NDCG) for reranked results."""
        # First filter and sort ground truth chunks by llm_judge score
        filtered_ground_truth = self._filter_and_sort_ground_truth(ground_truth_chunks)
        
        # If no chunks pass the filter, return zero
        if not filtered_ground_truth:
            return 0
        
        # Extract text from reranked results
        reranked_texts = [result.payload['metadata']['text'] for result in reranked_results[:top_k]]
        
        # Create a relevance dictionary from ground truth chunks
        relevance_dict = {}
        
        # Map each reranked text to its most relevant ground truth match
        for i, reranked_text in enumerate(reranked_texts):
            max_relevance = 0
            
            for chunk in filtered_ground_truth:
                gt_text = chunk['text']
                if self._texts_match(gt_text, reranked_text, chars_to_compare):
                    # Use llm_judge score as relevance value
                    relevance = chunk.get('llm_judge', 0)
                    max_relevance = max(max_relevance, relevance)
            
            # Assign the highest matching relevance to this reranked text
            relevance_dict[i] = max_relevance
        
        # Calculate DCG
        dcg = 0
        for i in range(len(reranked_texts)):
            if i in relevance_dict and relevance_dict[i] > 0:
                # Use relevance score and log2(i+2) for position discount
                dcg += relevance_dict[i] / np.log2(i + 2)
        
        # Calculate ideal DCG
        idcg = 0
        # Sort relevance values in descending order for ideal ordering
        sorted_relevance = sorted(relevance_dict.values(), reverse=True)
        for i, relevance in enumerate(sorted_relevance):
            if relevance > 0:
                idcg += relevance / np.log2(i + 2)
        
        # If there's no ideal DCG (no relevant documents), return 0
        if idcg == 0:
            return 0
        
        # Calculate NDCG
        ndcg = dcg / idcg
        
        return ndcg

    def _check_ground_truth_quality(self, ground_truth_chunks: List[Dict]):
        """Check the quality of ground truth data and log warnings if issues are found."""
        if not ground_truth_chunks:
            logger.warning("Ground truth chunks list is empty")
            return
        
        # Check if llm_judge scores exist
        has_llm_judge = all('llm_judge' in chunk for chunk in ground_truth_chunks)
        if not has_llm_judge:
            logger.warning("Some or all ground truth chunks do not have llm_judge scores")
            
        # Check score distribution
        if has_llm_judge:
            scores = [chunk.get('llm_judge', 0) for chunk in ground_truth_chunks]
            avg_score = sum(scores) / len(scores) if scores else 0
            min_score = min(scores) if scores else 0
            max_score = max(scores) if scores else 0
            above_threshold = sum(1 for s in scores if s >= 0.5)
            
            logger.info(f"Ground truth stats: avg_score={avg_score:.2f}, min={min_score:.2f}, max={max_score:.2f}")
            logger.info(f"Chunks with llm_judge >= 0.5: {above_threshold}/{len(scores)}")
            
            if above_threshold == 0:
                logger.warning("No ground truth chunks have llm_judge score >= 0.5")
    
    async def evaluate_rerankers(self, 
                            ground_truth_data: Dict, 
                            retrieve_k: int = 20, 
                            rerank_k: int = 3,
                            threshold: float = 0.5):
        """Evaluate different reranking approaches on ground truth data."""
        query = ground_truth_data["query"]
        ground_truth_chunks = ground_truth_data["metrics"]["chunks"]
        
        # Filter ground truth chunks by threshold
        filtered_gt_chunks = [
            chunk for chunk in ground_truth_chunks 
            if chunk.get('llm_judge', 0) >= threshold
        ]
        
        # Sort filtered chunks by llm_judge score (descending)
        filtered_gt_chunks = sorted(
            filtered_gt_chunks, 
            key=lambda x: x.get('llm_judge', 0), 
            reverse=True
        )
        
        # Check ground truth quality
        self._check_ground_truth_quality(filtered_gt_chunks)
        
        try:
            # Retrieve initial set of documents
            retrieved_results = await self.retriever.retrieve(query, retrieve_k)
            logger.info(f"Retrieved {len(retrieved_results)} documents for query: '{query}'")
            
            # Check if any ground truth chunks appear in retrieved results
            logger.debug(f"===== CHECKING FOR GROUND TRUTH IN RETRIEVED RESULTS =====")
            ground_truth_texts = [chunk.get('text', '') for chunk in filtered_gt_chunks]
            ground_truth_hashes = [hashlib.md5(text.encode()).hexdigest()[:8] for text in ground_truth_texts]
            
            retrieved_texts = [result.payload.get('metadata', {}).get('text', '') for result in retrieved_results]
            retrieved_hashes = [hashlib.md5(text.encode()).hexdigest()[:8] for text in retrieved_texts]
            
            matches = 0
            for i, gt_hash in enumerate(ground_truth_hashes):
                if gt_hash in retrieved_hashes:
                    matches += 1
                    position = retrieved_hashes.index(gt_hash)
                    logger.debug(f"Ground truth #{i+1} found at position {position+1} in retrieved results")
                else:
                    logger.debug(f"Ground truth #{i+1} NOT FOUND in retrieved results")
            
            logger.debug(f"Found {matches}/{len(filtered_gt_chunks)} ground truth chunks in retrieved results")
            
            results = {}
            
            # Evaluate each reranker
            for reranker_name, reranker in self.rerankers.items():
                try:
                    if reranker_name == "no_rerank":
                        # Just take top-k from vector search results
                        reranked = retrieved_results[:rerank_k]
                    else:
                        # Apply reranking
                        reranked = await reranker.rerank(query, retrieved_results, rerank_k)

                    # Calculate metrics using filtered ground truth chunks
                    precision_recall = self._compute_precision_recall(
                        reranked, filtered_gt_chunks, rerank_k)
                    hit_rate = self._compute_hit_rate(reranked, filtered_gt_chunks)
                    ndcg = self._compute_ndcg(reranked, filtered_gt_chunks, rerank_k)
                    
                    # Store results
                    results[reranker_name] = {
                        "precision": precision_recall["precision"],
                        "recall": precision_recall["recall"],
                        "f1": precision_recall["f1"],
                        "hit_rate": hit_rate,
                        "ndcg": ndcg,
                        "reranked_texts": [
                            {
                                "text": result.payload['metadata']['text'],
                                "score": result.score,
                                "rank": i+1
                            } for i, result in enumerate(reranked)
                        ]
                    }
                    
                    logger.info(f"Results for {reranker_name}: F1={precision_recall['f1']:.4f}, NDCG={ndcg:.4f}")
                
                except Exception as e:
                    logger.error(f"Error evaluating reranker {reranker_name}: {str(e)}")
                    results[reranker_name] = {"error": str(e)}
            
            # Create a modified ground truth data object with only filtered chunks
            filtered_ground_truth_data = {
                "query": ground_truth_data["query"],
                "metrics": {
                    "chunks": filtered_gt_chunks,
                    # Copy any other metrics if present
                    **{k: v for k, v in ground_truth_data["metrics"].items() if k != "chunks"}
                }
            }
            
            return {
                "query": query,
                "filtered_chunks_count": len(filtered_gt_chunks),
                "original_chunks_count": len(ground_truth_chunks),
                "ground_truth": filtered_ground_truth_data,
                "results": results
            }
            
        except Exception as e:
            logger.error(f"Error in evaluate_rerankers: {str(e)}")
            raise

def parse_ground_truth_data(raw_content):
    """Parse the JSON-like data from raw content into a proper JSON structure."""
    try:
        # The content starts with "query_results": [ and doesn't have the enclosing object
        if raw_content.strip().startswith('"query_results"'):
            raw_content = '{' + raw_content.strip() + '}'
        
        # Fix issues with scientific notation
        pattern = r'(\d+\.\d+e-\d+)'
        def replace_sci_notation(match):
            return f'"{match.group(0)}"'
        
        cleaned_content = re.sub(pattern, replace_sci_notation, raw_content)
        
        # Parse the JSON
        data = json.loads(cleaned_content)
        return data
    except json.JSONDecodeError as e:
        logger.error(f"Error parsing ground truth data: {str(e)}")
        return {"query_results": []}
    except Exception as e:
        logger.error(f"Unexpected error parsing ground truth data: {str(e)}")
        return {"query_results": []}

async def load_ground_truth_data(file_path=None):
    """Load ground truth data from a file or use sample data."""
    if file_path and os.path.exists(file_path):
        with open(file_path, 'r') as f:
            if file_path.endswith('.json'):
                # Direct JSON loading for proper JSON files
                return json.load(f)
            else:
                content = f.read()
                return parse_ground_truth_data(content)
    else:
        # Look for default ground truth file
        default_path = "fin_evaluation_results.json"
        if os.path.exists(default_path):
            logger.info(f"Loading ground truth data from {default_path}")
            with open(default_path, 'r') as f:
                # Since it's a .json file, use json.load directly
                return json.load(f)
        else:
            logger.info("No ground truth file found, using sample data")
            # Return minimal sample data
            return {"query_results": [{"query": "sample query", "metrics": {"chunks": []}}]}

async def main():
    """Main function to run evaluations."""
    import argparse
    import traceback
    
    # Set up command line arguments
    parser = argparse.ArgumentParser(description='Evaluate different reranking models')
    parser.add_argument('--ground-truth', type=str, help='Path to ground truth data file')
    parser.add_argument('--retrieve-k', type=int, default=10, help='Number of documents to retrieve initially')
    parser.add_argument('--rerank-k', type=int, default=3, help='Number of documents to rerank to')
    parser.add_argument('--ollama-url', type=str, default="http://localhost:11434", help='Ollama API URL')
    parser.add_argument('--output', type=str, default="reranker_evaluation_results.json", help='Output file path')
    parser.add_argument('--use-llm-reranker', action='store_true', help='Enable LLM reranker evaluation')
    
    args = parser.parse_args()
    
    try:
        logger.info("Starting reranker evaluation...")
        
        # Initialize embeddings
        embeddings = OllamaEmbeddings(
            model=EMBEDDINGS_NAME,
            base_url=args.ollama_url
        )
        
        # Load ground truth data
        ground_truth_data = await load_ground_truth_data(args.ground_truth)
        logger.info(f"Loaded {len(ground_truth_data.get('query_results', []))} queries for evaluation")
        
        # Initialize LLM if requested
        llm = None
        if args.use_llm_reranker:
            try:
                llm = ChatOpenAI(
                    model=VLLM_CONFIG_SMALL['model_id'],
                    openai_api_key=VLLM_CONFIG_SMALL['auth_token'],
                    openai_api_base=VLLM_CONFIG_SMALL['api_base'],
                    temperature=0,
                )
                logger.info(f"Initialized LLM model {VLLM_CONFIG_SMALL['model_id']} for reranking")
            except Exception as e:
                logger.error(f"Failed to initialize LLM: {str(e)}")
        
        # Initialize evaluator
        evaluator = RerankerEvaluator(embeddings, llm)
        
        results = []
        
        # Evaluate each query in the ground truth data
        for query_result in ground_truth_data.get("query_results", []):
            logger.info(f"Evaluating query: {query_result['query']}")
            
            evaluation = await evaluator.evaluate_rerankers(
                query_result,
                retrieve_k=args.retrieve_k,
                rerank_k=args.rerank_k
            )
            
            results.append(evaluation)
        
        # Save results to file
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Evaluation completed. Results saved to {args.output}")
        
        # Compute average scores across all queries
        if results:
            print("\n" + "="*50)
            print("AVERAGE RESULTS ACROSS ALL QUERIES:")
            print("="*50)
            
            reranker_names = list(results[0]["results"].keys())
            avg_results = {name: {"precision": 0, "recall": 0, "f1": 0, "hit_rate": 0, "ndcg": 0} 
                          for name in reranker_names}
            
            for result in results:
                for name in reranker_names:
                    if name in result["results"] and "error" not in result["results"][name]:
                        for metric in ["precision", "recall", "f1", "hit_rate", "ndcg"]:
                            avg_results[name][metric] += result["results"][name][metric]
            
            # Divide by number of queries to get average
            num_queries = len(results)
            for name in reranker_names:
                for metric in ["precision", "recall", "f1", "hit_rate", "ndcg"]:
                    avg_results[name][metric] /= num_queries
            
            # Print table header
            print(f"{'Reranker':<15} {'Precision':<10} {'Recall':<10} {'F1':<10} {'Hit Rate':<10} {'NDCG':<10}")
            print("-" * 65)
            
            # Print results for each reranker
            for name in reranker_names:
                print(f"{name:<15} "
                      f"{avg_results[name]['precision']:<10.4f} "
                      f"{avg_results[name]['recall']:<10.4f} "
                      f"{avg_results[name]['f1']:<10.4f} "
                      f"{avg_results[name]['hit_rate']:<10.4f} "
                      f"{avg_results[name]['ndcg']:<10.4f}")
            
            # Find and display best rerankers
            best_rerankers = {}
            for metric in ["precision", "recall", "f1", "hit_rate", "ndcg"]:
                best_score = -1
                best_name = ""
                for name in reranker_names:
                    if avg_results[name][metric] > best_score:
                        best_score = avg_results[name][metric]
                        best_name = name
                best_rerankers[metric] = (best_name, best_score)
            
            print("-" * 65)
            print("BEST RERANKERS:")
            for metric, (name, score) in best_rerankers.items():
                print(f"{metric.capitalize():<15}: {name:<15} ({score:.4f})")
        
    except Exception as e:
        logger.error(f"Error in main: {str(e)}")
        logger.error(traceback.format_exc())


if __name__ == "__main__":
    asyncio.run(main())