
import random 
import os 
import json 
import shutil
import logging

# Configure logging
logging.basicConfig(format='%(asctime)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger(__name__)


def generate_data_files(json_file, output_dir, eval_percentage=0.1, random_seed=42):
    """
    Generate TSV files for ColBERT training from a JSON dataset.
    
    Args:
        json_file: Path to the JSON dataset
        output_dir: Directory to save the generated files
        eval_percentage: Percentage of data to use for evaluation
        random_seed: Random seed for reproducibility
        
    Returns:
        Dictionary with paths to the generated files
    """
    random.seed(random_seed)
    
    # Create output directory
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    train_dir = os.path.join(output_dir, 'train')
    eval_dir = os.path.join(output_dir, 'eval')
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)
    
    # Load data
    logger.info(f"Loading data from {json_file}")
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    # Extract components
    queries = data.get('queries', {})
    corpus = data.get('corpus', {})
    qrels = data.get('qrels', {})
    
    logger.info(f"Loaded dataset with {len(queries)} queries, {len(corpus)} documents, and {len(qrels)} query-document relations")
    
    # Get all query IDs and shuffle them
    query_ids = list(queries.keys())
    random.shuffle(query_ids)
    
    # Split into train and eval sets
    split_idx = int(len(query_ids) * (1 - eval_percentage))
    train_query_ids = query_ids[:split_idx]
    eval_query_ids = query_ids[split_idx:]
    
    logger.info(f"Split data into {len(train_query_ids)} training queries and {len(eval_query_ids)} evaluation queries")
    
    # Write corpus TSV (shared between train and eval)
    corpus_path = os.path.join(output_dir, 'corpus.tsv')
    with open(corpus_path, 'w', encoding='utf-8') as f:
        for doc_id, doc_text in corpus.items():
            f.write(f"{doc_id}\t{doc_text}\n")
    
    # Create symbolic links to corpus for train and eval
    os.symlink(os.path.abspath(corpus_path), os.path.join(train_dir, 'collection.tsv'))
    os.symlink(os.path.abspath(corpus_path), os.path.join(eval_dir, 'collection.tsv'))
    
    # Write train queries and qrels
    train_queries_path = os.path.join(train_dir, 'queries.tsv')
    with open(train_queries_path, 'w', encoding='utf-8') as f:
        for qid in train_query_ids:
            if qid in queries:
                f.write(f"{qid}\t{queries[qid]}\n")
    
    train_qrels_path = os.path.join(train_dir, 'qrels.tsv')
    with open(train_qrels_path, 'w', encoding='utf-8') as f:
        for qid in train_query_ids:
            if qid in qrels:
                for doc_id in qrels[qid]:
                    f.write(f"{qid}\t0\t{doc_id}\t1\n")
    
    # Write eval queries and qrels
    eval_queries_path = os.path.join(eval_dir, 'queries.tsv')
    with open(eval_queries_path, 'w', encoding='utf-8') as f:
        for qid in eval_query_ids:
            if qid in queries:
                f.write(f"{qid}\t{queries[qid]}\n")
    
    eval_qrels_path = os.path.join(eval_dir, 'qrels.tsv')
    with open(eval_qrels_path, 'w', encoding='utf-8') as f:
        for qid in eval_query_ids:
            if qid in qrels:
                for doc_id in qrels[qid]:
                    f.write(f"{qid}\t0\t{doc_id}\t1\n")
    
    # Create triples file for evaluation
    eval_triples_path = os.path.join(eval_dir, 'triples.tsv')
    with open(eval_triples_path, 'w', encoding='utf-8') as f:
        for qid in eval_query_ids:
            if qid in qrels:
                pos_doc_ids = qrels[qid]
                for pos_id in pos_doc_ids:
                    # Sample negative docs (not in positives)
                    negative_candidates = [doc_id for doc_id in corpus.keys() if doc_id not in pos_doc_ids]
                    neg_samples = min(3, len(negative_candidates))
                    
                    if negative_candidates:
                        for neg_id in random.sample(negative_candidates, neg_samples):
                            f.write(f"{qid}\t{pos_id}\t{neg_id}\n")
    
    return {
        'train': {
            'queries': train_queries_path,
            'corpus': os.path.join(train_dir, 'collection.tsv'),
            'qrels': train_qrels_path
        },
        'eval': {
            'queries': eval_queries_path,
            'corpus': os.path.join(eval_dir, 'collection.tsv'),
            'qrels': eval_qrels_path,
            'triples': eval_triples_path
        },
        'corpus': corpus_path
    }