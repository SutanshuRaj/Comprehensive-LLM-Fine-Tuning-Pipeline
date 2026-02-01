#!/usr/bin/env python3
"""
Prepare Training Data

Converts augmented conversation JSON files to TSV format suitable for
reranker training (Longformer/ColBERT style triplet training).

Input formats supported:
1. Augmented conversations from augmentor.py
2. SFT conversations from training_guides_sft.py
3. Forum conversations from processing.py

Output format:
- queries.tsv: query_id \t query_text
- collection.tsv: doc_id \t doc_text
- qrels.tsv: query_id \t 0 \t doc_id \t relevance
- triplets.tsv: query \t positive_doc \t negative_doc (optional)

Usage:
    python scripts/prepare_training_data.py --input augmented_testcases.json --output data/training
    python scripts/prepare_training_data.py --input-dir ./conversations --output data/training --merge
"""

import argparse
import json
import os
import random
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path


@dataclass
class TrainingExample:
    """A single training example with query and response."""
    query_id: str
    query: str
    doc_id: str
    document: str
    relevance: int = 1
    metadata: Optional[Dict] = None


def load_json_file(filepath: str) -> List[Dict]:
    """Load a JSON file containing conversations."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def extract_from_augmented(data: List[Dict], source_name: str = "aug") -> List[TrainingExample]:
    """
    Extract training examples from augmented conversation format.

    Format expected:
    {
        "messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}],
        "metadata": {...}
    }
    """
    examples = []

    for idx, item in enumerate(data):
        messages = item.get("messages", [])
        metadata = item.get("metadata", {})

        # Extract user-assistant pairs
        for i in range(0, len(messages) - 1, 2):
            if i + 1 >= len(messages):
                break

            user_msg = messages[i]
            assistant_msg = messages[i + 1]

            if user_msg.get("role") != "user" or assistant_msg.get("role") != "assistant":
                continue

            query = user_msg.get("content", "").strip()
            document = assistant_msg.get("content", "").strip()

            if not query or not document:
                continue

            query_id = f"{source_name}_{idx}_{i//2}"
            doc_id = f"{source_name}_doc_{idx}_{i//2}"

            examples.append(TrainingExample(
                query_id=query_id,
                query=query,
                doc_id=doc_id,
                document=document,
                relevance=1,
                metadata=metadata
            ))

    return examples


def extract_from_sft(data: List[Dict], source_name: str = "sft") -> List[TrainingExample]:
    """
    Extract training examples from SFT conversation format.

    Format expected:
    {
        "messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
    }
    """
    return extract_from_augmented(data, source_name)


def extract_from_forum(data: List[Dict], source_name: str = "forum") -> List[TrainingExample]:
    """
    Extract training examples from forum conversation format.

    Format expected:
    {
        "messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
    }
    """
    return extract_from_augmented(data, source_name)


def generate_negatives(
    examples: List[TrainingExample],
    num_negatives: int = 3,
    seed: int = 42
) -> List[Tuple[str, str, str]]:
    """
    Generate triplets with hard negatives (random sampling).

    Returns list of (query, positive_doc, negative_doc) tuples.
    """
    random.seed(seed)
    triplets = []

    all_docs = [(ex.doc_id, ex.document) for ex in examples]

    for ex in examples:
        # Sample random negatives (excluding the positive)
        negative_candidates = [
            (doc_id, doc) for doc_id, doc in all_docs
            if doc_id != ex.doc_id
        ]

        if len(negative_candidates) < num_negatives:
            sampled_negatives = negative_candidates
        else:
            sampled_negatives = random.sample(negative_candidates, num_negatives)

        for neg_doc_id, neg_doc in sampled_negatives:
            triplets.append((ex.query, ex.document, neg_doc))

    return triplets


def split_data(
    examples: List[TrainingExample],
    eval_fraction: float = 0.1,
    seed: int = 42
) -> Tuple[List[TrainingExample], List[TrainingExample]]:
    """Split examples into train and eval sets."""
    random.seed(seed)
    shuffled = examples.copy()
    random.shuffle(shuffled)

    split_idx = int(len(shuffled) * (1 - eval_fraction))
    return shuffled[:split_idx], shuffled[split_idx:]


def write_queries_tsv(examples: List[TrainingExample], filepath: str):
    """Write queries.tsv file."""
    with open(filepath, 'w', encoding='utf-8') as f:
        for ex in examples:
            # Escape tabs and newlines in query
            query = ex.query.replace('\t', ' ').replace('\n', ' ')
            f.write(f"{ex.query_id}\t{query}\n")


def write_collection_tsv(examples: List[TrainingExample], filepath: str):
    """Write collection.tsv file."""
    seen_docs = set()
    with open(filepath, 'w', encoding='utf-8') as f:
        for ex in examples:
            if ex.doc_id in seen_docs:
                continue
            seen_docs.add(ex.doc_id)
            # Escape tabs and newlines in document
            doc = ex.document.replace('\t', ' ').replace('\n', ' ')
            f.write(f"{ex.doc_id}\t{doc}\n")


def write_qrels_tsv(examples: List[TrainingExample], filepath: str):
    """Write qrels.tsv file in TREC format."""
    with open(filepath, 'w', encoding='utf-8') as f:
        for ex in examples:
            f.write(f"{ex.query_id}\t0\t{ex.doc_id}\t{ex.relevance}\n")


def write_triplets_tsv(triplets: List[Tuple[str, str, str]], filepath: str):
    """Write triplets.tsv file."""
    with open(filepath, 'w', encoding='utf-8') as f:
        for query, pos_doc, neg_doc in triplets:
            # Escape tabs and newlines
            query = query.replace('\t', ' ').replace('\n', ' ')
            pos_doc = pos_doc.replace('\t', ' ').replace('\n', ' ')
            neg_doc = neg_doc.replace('\t', ' ').replace('\n', ' ')
            f.write(f"{query}\t{pos_doc}\t{neg_doc}\n")


def process_file(
    filepath: str,
    output_dir: str,
    eval_fraction: float = 0.1,
    num_negatives: int = 3,
    seed: int = 42
) -> Dict:
    """Process a single JSON file and generate training data."""

    print(f"Loading {filepath}...")
    data = load_json_file(filepath)
    print(f"  Loaded {len(data)} items")

    # Detect format and extract examples
    source_name = Path(filepath).stem

    # Try to detect the format based on content
    if data and isinstance(data[0], dict):
        if "metadata" in data[0] and "variations" in data[0].get("metadata", {}):
            print("  Detected: Augmented conversation format")
            examples = extract_from_augmented(data, source_name)
        elif "messages" in data[0]:
            print("  Detected: SFT/Forum conversation format")
            examples = extract_from_sft(data, source_name)
        else:
            print("  Warning: Unknown format, attempting generic extraction")
            examples = extract_from_augmented(data, source_name)
    else:
        raise ValueError(f"Invalid data format in {filepath}")

    print(f"  Extracted {len(examples)} training examples")

    if not examples:
        print("  Warning: No examples extracted!")
        return {"examples": 0, "train": 0, "eval": 0}

    # Split into train/eval
    train_examples, eval_examples = split_data(examples, eval_fraction, seed)
    print(f"  Train: {len(train_examples)}, Eval: {len(eval_examples)}")

    # Create output directories
    train_dir = os.path.join(output_dir, "train")
    eval_dir = os.path.join(output_dir, "eval")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)

    # Write train files
    write_queries_tsv(train_examples, os.path.join(train_dir, "queries.tsv"))
    write_collection_tsv(train_examples, os.path.join(train_dir, "collection.tsv"))
    write_qrels_tsv(train_examples, os.path.join(train_dir, "qrels.tsv"))

    # Write eval files
    write_queries_tsv(eval_examples, os.path.join(eval_dir, "queries.tsv"))
    write_collection_tsv(eval_examples, os.path.join(eval_dir, "collection.tsv"))
    write_qrels_tsv(eval_examples, os.path.join(eval_dir, "qrels.tsv"))

    # Generate and write triplets for training
    print("  Generating triplets with negatives...")
    train_triplets = generate_negatives(train_examples, num_negatives, seed)
    write_triplets_tsv(train_triplets, os.path.join(train_dir, "triplets.tsv"))
    print(f"  Generated {len(train_triplets)} triplets")

    # Write combined corpus
    all_examples = train_examples + eval_examples
    write_collection_tsv(all_examples, os.path.join(output_dir, "corpus.tsv"))

    print(f"  Output written to {output_dir}")

    return {
        "examples": len(examples),
        "train": len(train_examples),
        "eval": len(eval_examples),
        "triplets": len(train_triplets)
    }


def merge_files(input_dir: str, output_dir: str, eval_fraction: float = 0.1, seed: int = 42):
    """Merge multiple JSON files from a directory."""

    all_examples = []

    # Find all JSON files
    json_files = list(Path(input_dir).glob("*.json"))
    print(f"Found {len(json_files)} JSON files in {input_dir}")

    for filepath in json_files:
        print(f"\nProcessing {filepath.name}...")
        try:
            data = load_json_file(str(filepath))
            source_name = filepath.stem
            examples = extract_from_augmented(data, source_name)
            all_examples.extend(examples)
            print(f"  Extracted {len(examples)} examples")
        except Exception as e:
            print(f"  Error processing {filepath}: {e}")

    print(f"\nTotal examples: {len(all_examples)}")

    if not all_examples:
        print("No examples to process!")
        return

    # Split and write
    train_examples, eval_examples = split_data(all_examples, eval_fraction, seed)

    train_dir = os.path.join(output_dir, "train")
    eval_dir = os.path.join(output_dir, "eval")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)

    write_queries_tsv(train_examples, os.path.join(train_dir, "queries.tsv"))
    write_collection_tsv(train_examples, os.path.join(train_dir, "collection.tsv"))
    write_qrels_tsv(train_examples, os.path.join(train_dir, "qrels.tsv"))

    write_queries_tsv(eval_examples, os.path.join(eval_dir, "queries.tsv"))
    write_collection_tsv(eval_examples, os.path.join(eval_dir, "collection.tsv"))
    write_qrels_tsv(eval_examples, os.path.join(eval_dir, "qrels.tsv"))

    train_triplets = generate_negatives(train_examples, num_negatives=3, seed=seed)
    write_triplets_tsv(train_triplets, os.path.join(train_dir, "triplets.tsv"))

    write_collection_tsv(train_examples + eval_examples, os.path.join(output_dir, "corpus.tsv"))

    print(f"\nMerged output written to {output_dir}")
    print(f"  Train: {len(train_examples)}")
    print(f"  Eval: {len(eval_examples)}")
    print(f"  Triplets: {len(train_triplets)}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert augmented JSON conversations to training TSV format"
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        help="Input JSON file path"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        help="Input directory containing multiple JSON files (use with --merge)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        required=True,
        help="Output directory for TSV files"
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge all JSON files from input-dir into single training set"
    )
    parser.add_argument(
        "--eval-fraction",
        type=float,
        default=0.1,
        help="Fraction of data to use for evaluation (default: 0.1)"
    )
    parser.add_argument(
        "--num-negatives",
        type=int,
        default=3,
        help="Number of negative samples per query (default: 3)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )

    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    if args.merge and args.input_dir:
        merge_files(
            args.input_dir,
            args.output,
            args.eval_fraction,
            args.seed
        )
    elif args.input:
        process_file(
            args.input,
            args.output,
            args.eval_fraction,
            args.num_negatives,
            args.seed
        )
    else:
        parser.error("Either --input or --input-dir with --merge is required")


if __name__ == "__main__":
    main()
