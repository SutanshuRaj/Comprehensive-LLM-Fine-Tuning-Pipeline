import os
import torch
import numpy as np
import logging
import json
import argparse
import time
from tqdm import tqdm
from transformers import AutoTokenizer, LongformerModel
from qdrant_client import QdrantClient
from qdrant_client.http import models
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from nltk.translate.bleu_score import sentence_bleu
from rouge_score import rouge_scorer
import nltk
from nltk.corpus import stopwords
from typing import Dict, List, Any, Tuple, Set
from anthropic import Anthropic
import re
import asyncio

# Configure logging
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(message)s',
                   datefmt='%m/%d/%Y %H:%M:%S',
                   level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
DEFAULT_BATCH_SIZE = 16
TOP_K_DEFAULT = 15

from config.settings import QDRANT_URL as _QDRANT_URL, QDRANT_API_KEY as _QDRANT_API_KEY, OLLAMA_URL as _OLLAMA_URL, ANTHROPIC_API_KEY as _ANTHROPIC_API_KEY


class ColbertQdrantEvaluator:
    """
    A class for evaluating retrieval performance using ColBERT-style MaxSim scoring
    on chunks retrieved from a Qdrant collection. The ColBERT embeddings are generated
    on-the-fly using a Longformer model.
    """
    def __init__(self, model_path, tokenizer_name, max_length=128, use_gpu=True,
                 qdrant_url=None, qdrant_api_key=None, ollama_url=None,
                 anthropic_api_key=None, anthropic_model_id="claude-3-5-sonnet-latest"):
        # Use config defaults if not provided
        qdrant_url = qdrant_url or _QDRANT_URL
        qdrant_api_key = qdrant_api_key or _QDRANT_API_KEY
        ollama_url = ollama_url or _OLLAMA_URL
        anthropic_api_key = anthropic_api_key or _ANTHROPIC_API_KEY
        # Set device based on availability and preference
        self.device = torch.device("cuda" if torch.cuda.is_available() and use_gpu else "cpu")
        logger.info(f"Using device: {self.device}")
        
        # Load model components
        logger.info(f"Loading model from {model_path}")
        self.model = LongformerModel.from_pretrained(model_path).to(self.device)
        self.model.eval()  # Set to evaluation mode
        
        # Use the provided tokenizer
        logger.info(f"Loading tokenizer from {tokenizer_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
        
        # Check if the tokenizer and model vocab sizes match
        model_vocab_size = self.model.config.vocab_size
        tokenizer_vocab_size = len(self.tokenizer)
        logger.info(f"Model vocab size: {model_vocab_size}, Tokenizer vocab size: {tokenizer_vocab_size}")
        
        # Connect to Qdrant
        self.qdrant_client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        
        # Initialize NLP evaluation components if API key is provided
        self.use_llm_judge = anthropic_api_key is not None
        if self.use_llm_judge:
            self.init_nlp_evaluation(anthropic_api_key, anthropic_model_id)

        # Store Ollama URL
        self.ollama_url = ollama_url
    
    def init_nlp_evaluation(self, anthropic_api_key, anthropic_model_id):
        """Initialize components for NLP-based evaluation"""
        self.anthropic_client = Anthropic(api_key=anthropic_api_key)
        self.anthropic_model_id = anthropic_model_id
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        
        # Try to load stopwords
        try:
            self.stopwords = set(stopwords.words('english'))
        except LookupError:
            nltk.download('stopwords')
            self.stopwords = set(stopwords.words('english'))
    
    def encode_with_colbert(self, texts):
        """
        Encode texts using the ColBERT method.
        
        Args:
            texts: List of text strings to encode
            
        Returns:
            List of token embedding tensors for each text
        """
        # Tokenize
        inputs = self.tokenizer(
            texts,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        ).to(self.device)
        
        # Get embeddings
        with torch.no_grad():
            outputs = self.model(**inputs)
            embeddings = outputs.last_hidden_state  # Shape: [batch_size, seq_len, hidden_size]
            
            # Normalize embeddings for cosine similarity
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=-1)
            
            # Convert to list of tensors (one per text)
            result = [embeddings[i].cpu() for i in range(embeddings.shape[0])]
        
        # Clear memory
        del inputs, outputs, embeddings
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            
        return result
    
    def compute_maxsim(self, query_emb, doc_emb):
        """
        Compute MaxSim score between a query and document embedding
        
        Args:
            query_emb: torch.Tensor of shape [query_len, hidden_size]
            doc_emb: torch.Tensor of shape [doc_len, hidden_size]
            
        Returns:
            float: MaxSim score
        """
        # Calculate similarity matrix [query_len, doc_len]
        sim_matrix = torch.matmul(query_emb, doc_emb.transpose(0, 1))
        
        # MaxSim: For each query token, find max similarity with any doc token
        max_sim = torch.max(sim_matrix, dim=1).values  # [query_len]
        
        # Sum over query tokens
        score = torch.sum(max_sim).item()
        
        return score
    
    async def get_nomic_embedding(self, text):
        """
        Get embeddings using Ollama's Nomic embed model.
        
        Args:
            text: Text to embed
            
        Returns:
            List of floats representing the embedding
        """
        try:
            import requests
            import aiohttp
            import asyncio
            
            # Asynchronous version using aiohttp
            async with aiohttp.ClientSession() as session:
                # Ollama API endpoint for embeddings
                url = f"{self.ollama_url}/api/embeddings"
                
                # Request payload
                payload = {
                    "model": "nomic-embed-text",
                    "prompt": text
                }
                
                # Make request to Ollama
                async with session.post(url, json=payload, timeout=30) as response:
                    if response.status != 200:
                        error_text = await response.text()
                        logger.error(f"Ollama API error: {response.status} - {error_text}")
                        raise Exception(f"Ollama API error: {response.status}")
                    
                    response_data = await response.json()
                    
                    # Extract embedding from response
                    embedding = response_data.get('embedding', [])

                    logger.info(f"Generated Nomic embedding with size: {len(embedding)}")
                    return embedding
            
        except Exception as e:
            logger.error(f"Error getting Nomic embedding: {e}")
            raise
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=6),
        retry=retry_if_exception_type(Exception)
    )
    async def query_qdrant_collection(self, collection_name, query_text, top_k=TOP_K_DEFAULT, vector_name="nomic-embed-text"):
        """
        Query Qdrant collection to retrieve chunks.
        
        Args:
            collection_name: Name of the Qdrant collection
            query_text: Query text
            top_k: Number of chunks to retrieve
            vector_name: Name of the vector field to use for search (default: "nomic-embed-text")
            
        Returns:
            List of chunks with their scores
        """
        try:
            # Generate Nomic embedding for the query
            logger.info(f"Generating Nomic embedding for query: {query_text[:50]}...")
            query_embedding = await self.get_nomic_embedding(query_text)
            
            # Get response from Qdrant using vector search with named vectors
            logger.info(f"Searching Qdrant collection {collection_name} with vector name {vector_name}")
            
            # The correct way to specify named vectors in Qdrant
            results = self.qdrant_client.search(
                collection_name=collection_name,
                query_vector=(vector_name, query_embedding),  # Tuple format for named vectors
                limit=top_k,
                with_payload=True  # Make sure we get the text payload
            )
            
            # Format results
            chunks = []
            for point in results:
                # Extract text from payload, handling different possible structures
                if "text" in point.payload:
                    text = point.payload["text"]
                elif "metadata" in point.payload and "text" in point.payload["metadata"]:
                    text = point.payload["metadata"]["text"]
                elif "page_content" in point.payload:
                    text = point.payload["page_content"]
                else:
                    # If no text field is found, convert entire payload to string
                    text = str(point.payload)
                
                chunks.append({
                    "id": point.id,
                    "text": text,
                    "score": point.score,
                    "metadata": point.payload
                })
            
            logger.info(f"Retrieved {len(chunks)} chunks from Qdrant")
            return chunks
            
        except Exception as e:
            logger.error(f"Error querying Qdrant: {e}")
            logger.error(f"Raw error details: {str(e)}")
            return []
           
    async def rerank_with_colbert(self, query_text, chunks):
        """
        Rerank retrieved chunks using ColBERT's MaxSim scoring.
        
        Args:
            query_text: Query text
            chunks: List of chunks retrieved from Qdrant
            
        Returns:
            List of chunks with updated scores based on MaxSim
        """
        if not chunks:
            return []
        
        # Get chunk texts
        chunk_texts = [chunk["text"] for chunk in chunks]
        
        # Encode query and chunks with ColBERT
        query_embeddings = self.encode_with_colbert([query_text])[0]  # First (and only) query
        chunk_embeddings = self.encode_with_colbert(chunk_texts)
        
        # Calculate MaxSim scores
        scores = []
        for chunk_embedding in chunk_embeddings:
            score = self.compute_maxsim(query_embeddings, chunk_embedding)
            scores.append(score)
        
        # Update scores in chunks
        for i, chunk in enumerate(chunks):
            chunk["original_score"] = chunk["score"]
            chunk["score"] = scores[i]
        
        # Sort by new scores
        chunks.sort(key=lambda x: x["score"], reverse=True)
        
        return chunks[:10]
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=6),
        retry=retry_if_exception_type(Exception)
    )
    async def get_llm_judge_score(self, chunk: str, ground_truth: str) -> float:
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
                model=self.anthropic_model_id,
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
    
    async def calculate_nlp_metrics(self, chunks: List[Dict], ground_truth: str) -> Dict:
        """Calculate NLP metrics for chunks with stopwords removed"""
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
            
            # Get LLM judge score if enabled
            if self.use_llm_judge:
                llm_score = await self.get_llm_judge_score(chunk_text, ground_truth)
            else:
                llm_score = 0.0
            
            # Track scores
            bleu_scores.append(bleu_score)
            rouge1_scores.append(rouge1_f)
            rouge2_scores.append(rouge2_f)
            rougeL_scores.append(rougeL_f)
            llm_scores.append(llm_score)
            
            # Add result for this chunk
            chunk_results.append({
                "text": chunk_text[:200] + "..." if len(chunk_text) > 200 else chunk_text,
                "score": chunk["score"],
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
        
        return metrics
    
    async def evaluate_query(self, collection_names, query_text, ground_truth, top_k=TOP_K_DEFAULT):
        """
        Evaluate a single query against ground truth.
        
        Args:
            collection_name: Name of the Qdrant collection
            query_text: Query text
            ground_truth: Ground truth text
            top_k: Number of chunks to retrieve
            
        Returns:
            Dict with evaluation results
        """
        logger.info(f"Evaluating query: {query_text[:50]}...")
        total_chunks = []
        # Step 1: Retrieve initial chunks from Qdrant
        for collection_name in collection_names:
            chunks = await self.query_qdrant_collection(collection_name, query_text, top_k)
            total_chunks.extend(chunks)
            logger.info(f"Retrieved {len(chunks)} chunks from Qdrant")
        
        # Step 2: Rerank chunks using ColBERT's MaxSim scoring
        reranked_chunks = await self.rerank_with_colbert(query_text, total_chunks)
        logger.info(f"Reranked {len(reranked_chunks)} chunks with ColBERT")
        
        # Step 3: Calculate NLP metrics for evaluation
        metrics = await self.calculate_nlp_metrics(reranked_chunks, ground_truth)
        
        # Log results
        logger.info("Evaluation Results:")
        logger.info(f"BLEU - Avg: {metrics['bleu']['avg']:.4f}, Max: {metrics['bleu']['max']:.4f}")
        logger.info(f"ROUGE-1 - Avg: {metrics['rouge1']['avg']:.4f}, Max: {metrics['rouge1']['max']:.4f}")
        logger.info(f"ROUGE-2 - Avg: {metrics['rouge2']['avg']:.4f}, Max: {metrics['rouge2']['max']:.4f}")
        logger.info(f"ROUGE-L - Avg: {metrics['rougeL']['avg']:.4f}, Max: {metrics['rougeL']['max']:.4f}")
        if self.use_llm_judge:
            logger.info(f"LLM Judge - Avg: {metrics['llm_judge']['avg']:.4f}, Max: {metrics['llm_judge']['max']:.4f}")
        
        return {
            "query": query_text,
            "ground_truth": ground_truth,
            "metrics": metrics
        }
    
    async def evaluate_all_queries(self, collection_names, queries_data, top_k=TOP_K_DEFAULT):
        """
        Evaluate all queries and calculate final aggregate scores.
        
        Args:
            collection_name: Name of the Qdrant collection
            queries_data: List of dicts with query and response fields
            top_k: Number of chunks to retrieve per query
            
        Returns:
            Dict with evaluation results
        """
        results = []
        
        # Track metrics across all queries
        all_bleu_avgs = []
        all_rouge1_avgs = []
        all_rouge2_avgs = []
        all_rougeL_avgs = []
        all_llm_judge_avgs = []
        
        for item in tqdm(queries_data, desc="Evaluating queries"):
            query = item.get("query", "")
            response = item.get("response", "")
            
            if not query or not response:
                logger.warning(f"Skipping item with missing query or response")
                continue
            
            result = await self.evaluate_query(collection_names, query, response, top_k)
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
        logger.info(f"BLEU Avg: {final_aggregate['bleu']['avg']:.4f}")
        logger.info(f"ROUGE-1 Avg: {final_aggregate['rouge1']['avg']:.4f}")
        logger.info(f"ROUGE-2 Avg: {final_aggregate['rouge2']['avg']:.4f}")
        logger.info(f"ROUGE-L Avg: {final_aggregate['rougeL']['avg']:.4f}")
        if self.use_llm_judge:
            logger.info(f"LLM Judge Avg: {final_aggregate['llm_judge']['avg']:.4f}")
        logger.info("================================================")
        
        # Return final results
        return {
            "query_results": results,
            "final_aggregate": final_aggregate
        }

async def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(description="ColBERT Qdrant Evaluator")
    parser.add_argument("--model", default="/Users/mandarbhurchandi/Desktop/Embedding_model_files/final_model", help="Path to the model directory")
    parser.add_argument("--tokenizer", default="allenai/longformer-base-4096", help="Tokenizer to use")
    parser.add_argument("--max-length", type=int, default=4096, help="Maximum sequence length")
    parser.add_argument("--input", default="/Users/mandarbhurchandi/Desktop/filtered_slm_tracker/scm.json", help="Input JSON file with queries and responses")
    parser.add_argument("--output", default="colbert_evaluation_results.json", help="Output file for results")
    parser.add_argument("--collections", default=os.getenv("COLLECTION_NAMES", "books_collection,forum_collection"), help="Qdrant collection name")
    parser.add_argument("--qdrant-url", default=_QDRANT_URL, help="Qdrant server URL")
    parser.add_argument("--qdrant-api-key", default=_QDRANT_API_KEY, help="Qdrant API key")
    parser.add_argument("--top-k", type=int, default=TOP_K_DEFAULT, help="Number of chunks to retrieve")
    parser.add_argument("--use-gpu", action="store_false", help="Use GPU for computation")
    parser.add_argument("--anthropic-api-key", help="Anthropic API key for LLM judge")
    parser.add_argument("--anthropic-model", default="claude-3-5-sonnet-latest", help="Anthropic model for LLM judge")
    args = parser.parse_args()
    
    # Load input data
    try:
        with open(args.input, 'r') as f:
            queries_data = json.load(f)
        logger.info(f"Loaded {len(queries_data)} queries from {args.input}")
    except Exception as e:
        logger.error(f"Failed to load input file: {e}")
        return
    
    # Initialize evaluator
    evaluator = ColbertQdrantEvaluator(
        model_path=args.model,
        tokenizer_name=args.tokenizer,
        max_length=args.max_length,
        use_gpu=args.use_gpu,
        qdrant_api_key=args.qdrant_api_key,
        anthropic_model_id=args.anthropic_model
    )
    
    # Run evaluation
    start_time = time.time()
    evaluation_results = await evaluator.evaluate_all_queries(
        collection_names=args.collections.split(","),
        queries_data=queries_data,
        top_k=args.top_k
    )
    end_time = time.time()
    
    # Add runtime information
    evaluation_results["runtime_seconds"] = end_time - start_time
    logger.info(f"Total evaluation time: {evaluation_results['runtime_seconds']:.2f} seconds")
    
    # Save results
    try:
        with open(args.output, 'w') as f:
            json.dump(evaluation_results, f, indent=2)
        logger.info(f"Results saved to {args.output}")
    except Exception as e:
        logger.error(f"Failed to save results: {e}")

if __name__ == "__main__":
    asyncio.run(main())