#!/usr/bin/env python3
"""
SFT Training Data Generator with Perplexity API

This script:
1. Connects to a Qdrant collection to fetch questions and reference answers
2. Uses Perplexity API to generate reasoning responses with </think> tags
3. Validates responses against reference answers using Qwen model
4. Formats validated responses into SFT training format
5. Outputs results to JSON and Excel for review
"""

import os
import json
import asyncio
import aiohttp
import pandas as pd
from datetime import datetime
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from tqdm.asyncio import tqdm_asyncio

import sys
sys.path.insert(0, '..')
from config.settings import QDRANT_URL, QDRANT_API_KEY, PERPLEXITY_API_KEY, QWEN_API_KEY, QWEN_API_URL

# Configuration parameters - loaded from environment
CONFIG = {
    "qdrant": {
        "url": QDRANT_URL,
        "collection_name": os.getenv("FORUM_COLLECTION", "forum_collection"),
        "api_key": QDRANT_API_KEY
    },
    "perplexity": {
        "api_url": "https://api.perplexity.ai/chat/completions",
        "api_key": PERPLEXITY_API_KEY,
        "model": "sonar-reasoning-pro",
        "max_tokens": 8192,
        "temperature": 0.1,
        "batch_size": 5,
        "timeout": 180,
        "max_retries": 3
    },
    "judge": {
        "api_url": QWEN_API_URL or "http://localhost:8000/v1/chat/completions",
        "api_key": QWEN_API_KEY,
        "timeout": 90,
        "max_retries": 3
    },
    "output": {
        "checkpoint_interval": 10,
        "excel_file": "sft_results.xlsx",
        "json_file": "sft_conversations.json",
        "checkpoint_file": "checkpoint.json"
    }
}

class CheckpointManager:
    """Manages checkpointing to resume processing after interruptions"""
    
    def __init__(self, checkpoint_file: str):
        self.checkpoint_file = checkpoint_file
        self.processed_ids = set()
        self.load_checkpoint()
    
    def load_checkpoint(self) -> None:
        """Load processed IDs from checkpoint file if it exists"""
        if os.path.exists(self.checkpoint_file):
            try:
                with open(self.checkpoint_file, 'r') as f:
                    data = json.load(f)
                    self.processed_ids = set(data.get('processed_ids', []))
                print(f"Loaded checkpoint with {len(self.processed_ids)} processed items")
            except Exception as e:
                print(f"Error loading checkpoint: {e}")
                self.processed_ids = set()
    
    def save_checkpoint(self, results: List[Dict[str, Any]]) -> None:
        """Save processed IDs to checkpoint file"""
        for result in results:
            if 'id' in result:
                self.processed_ids.add(result['id'])
        
        try:
            with open(self.checkpoint_file, 'w') as f:
                json.dump({
                    'processed_ids': list(self.processed_ids),
                    'timestamp': datetime.now().isoformat()
                }, f)
            print(f"Checkpoint saved with {len(self.processed_ids)} processed items")
        except Exception as e:
            print(f"Error saving checkpoint: {e}")
    
    def is_processed(self, item_id: str) -> bool:
        """Check if an item has already been processed"""
        return item_id in self.processed_ids

class QdrantClient:
    """Handles retrieving data from Qdrant"""
    
    def __init__(self, url: str, collection_name: str, api_key: str):
        from qdrant_client import QdrantClient as QClient
        self.client = QClient(url=url, api_key=api_key)
        self.collection_name = collection_name
    
    def fetch_questions(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Fetch questions and reference answers from Qdrant"""
        try:
            # Get collection info to determine total points
            collection_info = self.client.get_collection(self.collection_name)
            total_points = collection_info.points_count
            print(f"Found {total_points} points in collection {self.collection_name}")
            
            # Limit if specified
            if limit:
                total_points = min(total_points, limit)
            
            # Fetch points
            points = self.client.scroll(
                collection_name=self.collection_name,
                limit=total_points,
                with_payload=True
            )[0]
            
            # Extract questions and answers
            results = []
            for point in points:
                try:
                    payload = point.payload
                    metadata = payload.get("metadata", {})
                    
                    # Extract query from page_content if available
                    query = ""
                    page_content = payload.get("page_content", "")
                    
                    if "Question:" in page_content:
                        # Extract the question from page_content
                        query_parts = page_content.split("Question:")[1].split("Context:")
                        query = query_parts[0].strip() if len(query_parts) > 0 else ""
                    
                    # If not found in page_content, try metadata
                    if not query and "query_description" in metadata:
                        query = metadata["query_description"]
                    
                    if not query:
                        continue
                    
                    # Extract reference answer
                    reference_answer = ""
                    if "answer" in metadata:
                        reference_answer = metadata["answer"]
                    elif "comments" in metadata and metadata["comments"] and len(metadata["comments"]) > 0:
                        reference_answer = metadata["comments"][0]
                    
                    results.append({
                        "id": str(point.id),
                        "query": query,
                        "reference_answer": reference_answer
                    })
                except Exception as e:
                    print(f"Error parsing point {point.id}: {e}")
                    continue
            
            print(f"Successfully extracted {len(results)} questions with answers")
            return results
        
        except Exception as e:
            print(f"Error fetching data from Qdrant: {e}")
            return []

class PerplexityGenerator:
    """Generates reasoning answers using Perplexity API"""
    
    def __init__(self, api_url: str, api_key: str, model: str, max_tokens: int, 
                 temperature: float, timeout: int = 180, max_retries: int = 3):
        self.api_url = api_url
        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
    
    async def generate_batch(self, queries: List[Dict[str, Any]], session: aiohttp.ClientSession) -> List[Dict[str, Any]]:
        """Generate reasoning answers for a batch of queries"""
        tasks = [
            self._generate_with_retry(query, session) 
            for query in queries
        ]
        return await asyncio.gather(*tasks)
    
    async def _generate_with_retry(self, query_item: Dict[str, Any], session: aiohttp.ClientSession) -> Dict[str, Any]:
        """Generate reasoning with retry logic for a single query"""
        query = query_item["query"]
        query_id = query_item["id"]
        reference_answer = query_item.get("reference_answer", "")
        
        # Create prompt template for reasoning
        # Get domain name from environment or use default
        domain_name = os.getenv("DOMAIN_NAME", "enterprise software")
        domain_categories = os.getenv("DOMAIN_EXPERTISE_AREAS", "Technical Support,Implementation,Configuration,Other")

        prompt = f"""You are a {domain_name} expert. Please provide a detailed reasoning process for this question, and then end your reasoning with the tag </think> followed by your final answer.

First think through the problem step by step, then end your reasoning with the tag </think> and provide your final answer.

At the end of your answer, please include which domain this query belongs to by adding @@@Domain: XXX, where XXX is one of: {domain_categories}.

Question: {query}"""

        result = {
            "id": query_id,
            "query": query,
            "reference_answer": reference_answer,
            "generated_reasoning": "",
            "generated_answer": "",
            "domain": "Other",
            "error": None
        }
        
        for attempt in range(self.max_retries + 1):
            try:
                payload = {
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": self.max_tokens,
                    "temperature": self.temperature
                }
                
                async with session.post(
                    self.api_url,
                    headers=self.headers,
                    json=payload,
                    timeout=self.timeout
                ) as response:
                    if response.status == 200:
                        response_data = await response.json()
                        full_response = response_data["choices"][0]["message"]["content"]
                        
                        # Parse response
                        try:
                            if "</think>" in full_response:
                                parts = full_response.split("</think>")
                                reasoning_part = parts[0].strip()
                                answer_text = parts[1].strip() if len(parts) > 1 else ""
                                
                                # Extract domain if present
                                if "@@@Domain:" in answer_text:
                                    domain_parts = answer_text.split("@@@Domain:")
                                    answer = domain_parts[0].strip()
                                    domain = domain_parts[1].strip() if len(domain_parts) > 1 else "Other"
                                else:
                                    answer = answer_text
                                    domain = self._infer_domain(full_response)
                                
                                result["generated_reasoning"] = reasoning_part
                                result["generated_answer"] = answer
                                result["domain"] = domain
                                return result
                            
                            # If no </think> tag, try to detect reasoning vs answer
                            else:
                                # Look for section markers
                                reasoning_markers = ["Reasoning:", "Analysis:", "Thinking:", "Let me think:"]
                                answer_markers = ["Answer:", "Response:", "Therefore:", "In conclusion:", "To conclude:"]
                                
                                for r_marker in reasoning_markers:
                                    if r_marker in full_response:
                                        parts = full_response.split(r_marker, 1)
                                        prefix = parts[0].strip()
                                        rest = parts[1].strip()
                                        
                                        # Look for answer markers
                                        answer_text = ""
                                        reasoning_text = rest
                                        
                                        for a_marker in answer_markers:
                                            if a_marker in rest:
                                                parts = rest.split(a_marker, 1)
                                                reasoning_text = r_marker + " " + parts[0].strip()
                                                answer_text = parts[1].strip()
                                                break
                                        
                                        # Extract domain
                                        domain = "Other"
                                        if "@@@Domain:" in answer_text:
                                            domain_parts = answer_text.split("@@@Domain:")
                                            answer = domain_parts[0].strip()
                                            domain = domain_parts[1].strip()
                                        else:
                                            answer = answer_text
                                            domain = self._infer_domain(full_response)
                                        
                                        result["generated_reasoning"] = reasoning_text
                                        result["generated_answer"] = answer
                                        result["domain"] = domain
                                        return result
                                
                                # If we couldn't find markers, split at 70%
                                lines = full_response.split("\n")
                                split_point = int(len(lines) * 0.7)
                                reasoning_part = "\n".join(lines[:split_point]).strip()
                                answer_part = "\n".join(lines[split_point:]).strip()
                                
                                # Extract domain
                                domain = "Other"
                                if "@@@Domain:" in answer_part:
                                    domain_parts = answer_part.split("@@@Domain:")
                                    answer = domain_parts[0].strip()
                                    domain = domain_parts[1].strip()
                                else:
                                    answer = answer_part
                                    domain = self._infer_domain(full_response)
                                
                                result["generated_reasoning"] = reasoning_part
                                result["generated_answer"] = answer
                                result["domain"] = domain
                                return result
                        
                        except Exception as e:
                            result["error"] = f"Parsing error: {str(e)}"
                            result["generated_reasoning"] = "Error parsing response"
                            result["generated_answer"] = full_response
                            return result
                    else:
                        error_text = await response.text()
                        if attempt < self.max_retries:
                            await asyncio.sleep(2 ** attempt)  # Exponential backoff
                            continue
                        result["error"] = f"API error: {response.status} - {error_text}"
            
            except asyncio.TimeoutError:
                if attempt < self.max_retries:
                    await asyncio.sleep(2 ** attempt)
                    continue
                result["error"] = "Request timed out"
            
            except Exception as e:
                if attempt < self.max_retries:
                    await asyncio.sleep(2 ** attempt)
                    continue
                result["error"] = f"Error: {str(e)}"
        
        return result
    
    def _infer_domain(self, text: str) -> str:
        """
        Infer domain from text content using keyword matching.

        NOTE: Customize the domains dictionary below for your specific use case.
        The default keywords are examples and should be replaced with
        domain-specific terms for your application.
        """
        text = text.lower()
        # Customize these domains and keywords for your use case
        domains = {
            "Technical Support": ["error", "issue", "problem", "fix", "troubleshoot", "debug", "help", "support"],
            "Implementation": ["setup", "install", "configure", "deploy", "integrate", "migrate"],
            "Configuration": ["setting", "option", "parameter", "customize", "preference"],
        }

        scores = {domain: 0 for domain in domains}

        for domain, keywords in domains.items():
            for keyword in keywords:
                if keyword in text:
                    scores[domain] += text.count(keyword)

        max_score = 0
        max_domain = "Other"

        for domain, score in scores.items():
            if score > max_score:
                max_score = score
                max_domain = domain

        return max_domain

class ResponseValidator:
    """Validates generated responses against reference answers"""
    
    def __init__(self, api_url: str, api_key: str, timeout: int = 60, max_retries: int = 3):
        self.api_url = api_url
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
    
    async def validate_batch(self, results: List[Dict[str, Any]], session: aiohttp.ClientSession) -> List[Dict[str, Any]]:
        """Validate a batch of generated answers against reference answers"""
        tasks = [
            self._validate_with_retry(result, session) 
            for result in results
        ]
        return await asyncio.gather(*tasks)
    
    async def _validate_with_retry(self, result: Dict[str, Any], session: aiohttp.ClientSession) -> Dict[str, Any]:
        """Validate a single result with retry logic"""
        # Skip validation if there was an error or missing reference answer
        if result.get("error") or not result.get("reference_answer"):
            result["validation"] = {
                "is_valid": False,
                "score": 0,
                "feedback": "Missing reference answer or generation error"
            }
            return result
        
        query = result["query"]
        generated_answer = result["generated_answer"]
        reference_answer = result["reference_answer"]
        
        prompt = f"""You are a judge evaluating the quality of an AI assistant's answer to a technical question.

Question: {query}

Reference Answer: {reference_answer}

Generated Answer: {generated_answer}

Evaluate the generated answer compared to the reference answer on a scale from 0 to 10, where:
0 = Completely incorrect or harmful
5 = Partially correct with some errors or omissions
10 = Perfect, complete and accurate answer

Provide:
1. Score (0-10): [Your numerical score]
2. Verdict: VALID or INVALID (Valid if score is 6 or higher)
3. Brief explanation of your evaluation"""

        for attempt in range(self.max_retries + 1):
            try:
                payload = {
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 1024,
                    "temperature": 0.1
                }
                
                async with session.post(
                    self.api_url,
                    headers=self.headers,
                    json=payload,
                    timeout=self.timeout
                ) as response:
                    if response.status == 200:
                        response_data = await response.json()
                        validation_text = response_data["choices"][0]["message"]["content"]
                        
                        # Extract score and verdict
                        try:
                            # Extract score
                            score_match = None
                            for line in validation_text.split('\n'):
                                if 'score' in line.lower():
                                    import re
                                    score_match = re.search(r'(\d+(?:\.\d+)?)', line)
                                    if score_match:
                                        break
                            
                            score = float(score_match.group(1)) if score_match else 0
                            
                            # Extract verdict
                            verdict = "INVALID"
                            if "VALID" in validation_text.upper():
                                verdict = "VALID"
                            elif score >= 6:  # Default to VALID if score is 6 or higher
                                verdict = "VALID"
                            
                            result["validation"] = {
                                "is_valid": verdict == "VALID",
                                "score": score,
                                "feedback": validation_text
                            }
                            return result
                        
                        except Exception as e:
                            result["validation"] = {
                                "is_valid": False,
                                "score": 0,
                                "feedback": f"Error parsing validation: {str(e)}"
                            }
                            return result
                    else:
                        if attempt < self.max_retries:
                            await asyncio.sleep(2 ** attempt)
                            continue
                        result["validation"] = {
                            "is_valid": False,
                            "score": 0,
                            "feedback": f"API error: {response.status}"
                        }
                        return result
            
            except (asyncio.TimeoutError, Exception) as e:
                if attempt < self.max_retries:
                    await asyncio.sleep(2 ** attempt)
                    continue
                result["validation"] = {
                    "is_valid": False,
                    "score": 0,
                    "feedback": f"Validation error: {str(e)}"
                }
        
        return result

class ResultsManager:
    """Manages and saves results to various formats"""
    
    def __init__(self, excel_file: str, json_file: str):
        self.excel_file = excel_file
        self.json_file = json_file
        self.results = []
    
    def add_results(self, batch_results: List[Dict[str, Any]]):
        """Add batch results to the results list"""
        self.results.extend(batch_results)
    
    def save_to_excel(self):
        """Save detailed results to Excel for review"""
        df = pd.DataFrame([
            {
                "ID": r["id"],
                "Query": r["query"],
                "Generated Reasoning": r["generated_reasoning"],
                "Generated Answer": r["generated_answer"],
                "Reference Answer": r["reference_answer"],
                "Domain": r["domain"],
                "Valid": r.get("validation", {}).get("is_valid", False),
                "Score": r.get("validation", {}).get("score", 0),
                "Feedback": r.get("validation", {}).get("feedback", ""),
                "Error": r.get("error", "")
            }
            for r in self.results
        ])
        
        try:
            df.to_excel(self.excel_file, index=False)
            print(f"Results saved to Excel: {self.excel_file}")
        except Exception as e:
            print(f"Error saving to Excel: {e}")
    
    def save_to_json(self):
        """Save results to JSON file in the requested format"""
        valid_results = [r for r in self.results if r.get("validation", {}).get("is_valid", True)]
        
        conversations = []
        for result in valid_results:
            if result.get("error"):
                continue
                
            try:
                # Format as conversation with reasoning and answer
                conversation = {
                    "id": result["id"],
                    "messages": [
                        {
                            "role": "user",
                            "content": f"Question: {result['query']}"
                        },
                        {
                            "role": "assistant",
                            "content": f"{result['generated_reasoning']}</think>{result['generated_answer']}\n@@@Domain: {result['domain']}"
                        }
                    ]
                }
                conversations.append(conversation)
            except Exception as e:
                print(f"Error formatting result {result.get('id')}: {e}")
        
        try:
            with open(self.json_file, 'w', encoding='utf-8') as f:
                json.dump({
                    "conversations": conversations,
                    "metadata": {
                        "timestamp": datetime.now().isoformat(),
                        "count": len(conversations)
                    }
                }, f, indent=2, ensure_ascii=False)
            
            print(f"Saved {len(conversations)} conversations to {self.json_file}")
        except Exception as e:
            print(f"Error saving to JSON: {e}")

async def main():
    """Main execution function"""
    # Initialize components
    checkpoint_manager = CheckpointManager(CONFIG["output"]["checkpoint_file"])
    
    qdrant_client = QdrantClient(
        url=CONFIG["qdrant"]["url"],
        collection_name=CONFIG["qdrant"]["collection_name"],
        api_key=CONFIG["qdrant"]["api_key"]
    )
    
    perplexity_generator = PerplexityGenerator(
        api_url=CONFIG["perplexity"]["api_url"],
        api_key=CONFIG["perplexity"]["api_key"],
        model=CONFIG["perplexity"]["model"],
        max_tokens=CONFIG["perplexity"]["max_tokens"],
        temperature=CONFIG["perplexity"]["temperature"],
        timeout=CONFIG["perplexity"]["timeout"],
        max_retries=CONFIG["perplexity"]["max_retries"]
    )
    
    validator = ResponseValidator(
        api_url=CONFIG["judge"]["api_url"],
        api_key=CONFIG["judge"]["api_key"],
        timeout=CONFIG["judge"]["timeout"],
        max_retries=CONFIG["judge"]["max_retries"]
    )
    
    results_manager = ResultsManager(
        excel_file=CONFIG["output"]["excel_file"],
        json_file=CONFIG["output"]["json_file"]
    )
    
    # Fetch questions from Qdrant
    all_queries = qdrant_client.fetch_questions()
    print(f"Fetched {len(all_queries)} questions from Qdrant")
    
    # Filter out already processed items
    unprocessed_queries = [
        q for q in all_queries 
        if not checkpoint_manager.is_processed(q["id"])
    ]
    print(f"Found {len(unprocessed_queries)} unprocessed questions")
    
    # Process in batches
    batch_size = CONFIG["perplexity"]["batch_size"]
    checkpoint_interval = CONFIG["output"]["checkpoint_interval"]
    
    batches = [
        unprocessed_queries[i:i + batch_size]
        for i in range(0, len(unprocessed_queries), batch_size)
    ]
    
    async with aiohttp.ClientSession() as session:
        processed_count = 0
        batch_results = []
        
        for batch_idx, batch in enumerate(tqdm_asyncio(batches, desc="Processing")):
            try:
                # Generate responses using Perplexity
                print(f"Generating responses for batch {batch_idx+1}/{len(batches)}")
                generation_results = await perplexity_generator.generate_batch(batch, session)
                
                # Validate responses
                print(f"Validating responses for batch {batch_idx+1}/{len(batches)}")
                validated_results = await validator.validate_batch(generation_results, session)
                
                # Add to results
                results_manager.add_results(validated_results)
                batch_results.extend(validated_results)
                processed_count += len(validated_results)
                
                # Save checkpoint at intervals
                if processed_count >= checkpoint_interval or batch_idx == len(batches) - 1:
                    print(f"Saving checkpoint after processing {processed_count} items")
                    checkpoint_manager.save_checkpoint(batch_results)
                    results_manager.save_to_excel()
                    results_manager.save_to_json()
                    batch_results = []
                    processed_count = 0
            
            except Exception as e:
                print(f"Error processing batch {batch_idx+1}: {e}")
                continue
    
    # Final save
    print("Processing complete. Saving final results...")
    results_manager.save_to_excel()
    results_manager.save_to_json()
    print("Done!")

if __name__ == "__main__":
    print("Starting SFT Training Data Generator with Perplexity API")
    print("=" * 80)
    
    # Make sure you set your Perplexity API key in the CONFIG dictionary above
    if CONFIG["perplexity"]["api_key"] == "YOUR_PERPLEXITY_API_KEY":
        print("ERROR: Please set your Perplexity API key in the CONFIG dictionary")
        exit(1)
    
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nProcess interrupted by user. Exiting...")
    except Exception as e:
        print(f"Unhandled error: {e}")