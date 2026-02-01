#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Longformer Training with MaxSim Scoring and Checkpointing

This script implements training for a Longformer model using a MaxSim scoring approach,
with features including gradient accumulation, checkpointing, and best model tracking.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sentence_transformers import SentenceTransformer, InputExample
import logging
import random
import json
import pickle
import time
import shutil
from datetime import datetime
import argparse
import gc
from transformers import AutoTokenizer, LongformerModel, get_linear_schedule_with_warmup
from typing import Dict, List, Tuple, Optional, Any
from tqdm import tqdm

# Try to import wandb, but make it optional
try:
    import wandb
    has_wandb = True
except ImportError:
    has_wandb = False
    print("Warning: wandb not installed. Training will proceed without logging.")
    
    # Create a dummy wandb module
    class DummyWandb:
        run = None
        
        @staticmethod
        def init(*args, **kwargs):
            pass
            
        @staticmethod
        def log(*args, **kwargs):
            pass
    
    wandb = DummyWandb()

# Configure logging
logging.basicConfig(format='%(asctime)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger(__name__)

#######################
# Data Utilities
#######################

def split_data(data: List[Dict], eval_percentage: float, random_seed: int) -> tuple:
    """
    Split data into training and evaluation sets.
    
    Args:
        data: List of data examples
        eval_percentage: Percentage of data to use for evaluation (0.0 to 1.0)
        random_seed: Random seed for reproducibility
    
    Returns:
        Tuple of (train_data, eval_data)
    """
    # Set random seed for reproducibility
    random.seed(random_seed)
    
    # Shuffle data
    shuffled_data = data.copy()
    random.shuffle(shuffled_data)
    
    # Calculate split index
    eval_size = int(len(shuffled_data) * eval_percentage)
    
    # Split data
    eval_data = shuffled_data[:eval_size]
    train_data = shuffled_data[eval_size:]
    
    return train_data, eval_data

def write_queries_corpus_qrels(
    data: List[Dict], 
    output_dir: str, 
    split_name: str
) -> Dict[str, str]:
    """
    Write queries, corpus, and qrels files for a data split.
    
    Args:
        data: List of data examples
        output_dir: Directory to write files to
        split_name: Name of the split (e.g., 'train', 'eval')
    
    Returns:
        Dictionary with paths to created files
    """
    # Create output directory
    split_dir = os.path.join(output_dir, split_name)
    os.makedirs(split_dir, exist_ok=True)
    
    # Paths for output files
    queries_path = os.path.join(split_dir, 'queries.tsv')
    corpus_path = os.path.join(split_dir, 'collection.tsv')
    qrels_path = os.path.join(split_dir, 'qrels.tsv')
    
    # Collect unique queries and documents
    queries = {}
    documents = {}
    qrels = []
    
    # Process data entries
    for idx, entry in enumerate(data):
        # Extract fields (adjust as needed for your JSON structure)
        query_id = entry.get('query_id', f'q{idx}')
        query_text = entry.get('query', '')
        
        # Handle positive documents
        for doc_idx, doc in enumerate(entry.get('positive_docs', [])):
            doc_id = doc.get('id', f'{query_id}_pos_{doc_idx}')
            doc_text = doc.get('text', '')
            
            # Add to collections
            queries[query_id] = query_text
            documents[doc_id] = doc_text
            
            # Add to qrels
            qrels.append((query_id, doc_id, 1))  # 1 for positive relevance
        
        # Handle negative documents if available
        for doc_idx, doc in enumerate(entry.get('negative_docs', [])):
            doc_id = doc.get('id', f'{query_id}_neg_{doc_idx}')
            doc_text = doc.get('text', '')
            
            # Add to documents only (not relevant to query)
            documents[doc_id] = doc_text
            
            # Add to qrels with 0 relevance
            qrels.append((query_id, doc_id, 0))  # 0 for negative relevance
    
    # Write queries file
    with open(queries_path, 'w', encoding='utf-8') as f:
        for qid, text in queries.items():
            f.write(f"{qid}\t{text}\n")
    
    # Write corpus file
    with open(corpus_path, 'w', encoding='utf-8') as f:
        for doc_id, text in documents.items():
            f.write(f"{doc_id}\t{text}\n")
    
    # Write qrels file
    with open(qrels_path, 'w', encoding='utf-8') as f:
        for qid, doc_id, relevance in qrels:
            # Standard qrels format: qid 0 docid relevance
            f.write(f"{qid}\t0\t{doc_id}\t{relevance}\n")
    
    logger.info(f"Created {split_name} files with {len(queries)} queries and {len(documents)} documents")
    
    return {
        'queries': queries_path,
        'corpus': corpus_path,
        'qrels': qrels_path
    }

def generate_data_files(
    json_file: str,
    output_dir: str,
    eval_percentage: float = 0.1,
    random_seed: int = 42
) -> Dict[str, Any]:
    """
    Generate training and evaluation data files from a JSON file.
    
    Args:
        json_file: Path to JSON dataset file
        output_dir: Directory to write files to
        eval_percentage: Percentage of data to use for evaluation
        random_seed: Random seed for reproducibility
    
    Returns:
        Dictionary with paths to created files
    """
    logger.info(f"Generating data files from {json_file}")
    start_time = time.time()
    
    # Load JSON data
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    logger.info(f"Loaded {len(data)} entries from JSON file")
    
    # Split data into training and evaluation sets
    train_data, eval_data = split_data(data, eval_percentage, random_seed)
    logger.info(f"Split data into {len(train_data)} training and {len(eval_data)} evaluation examples")
    
    # Generate files for each split
    train_files = write_queries_corpus_qrels(train_data, output_dir, 'train')
    eval_files = write_queries_corpus_qrels(eval_data, output_dir, 'eval')
    
    # Create a merged corpus file for convenience
    corpus_all_path = os.path.join(output_dir, 'corpus.tsv')
    with open(train_files['corpus'], 'r', encoding='utf-8') as train_corpus:
        train_content = train_corpus.read()
    
    with open(eval_files['corpus'], 'r', encoding='utf-8') as eval_corpus:
        eval_content = eval_corpus.read()
    
    with open(corpus_all_path, 'w', encoding='utf-8') as all_corpus:
        all_corpus.write(train_content)
        all_corpus.write(eval_content)
    
    logger.info(f"Data files generated in {time.time() - start_time:.2f} seconds")
    
    # Return paths to all generated files
    return {
        'train': train_files,
        'eval': eval_files,
        'corpus': corpus_all_path
    }

#######################
# Training Components
#######################

class TripletDataset(Dataset):
    """Dataset for triplets (query, positive doc, negative doc)"""
    def __init__(self, triplets):
        self.triplets = triplets
    
    def __len__(self):
        return len(self.triplets)
        
    def __getitem__(self, idx):
        return self.triplets[idx]

def custom_collate_fn(batch):
    """
    Custom collate function for batching triplets.
    Returns a tuple of (features, labels) where features is a dictionary
    with the keys expected by the loss function.
    """
    # Extract query, positive and negative texts from each example
    query_texts = []
    pos_texts = []
    neg_texts = []
    
    for example in batch:
        query_texts.append(example.texts[0])
        pos_texts.append(example.texts[1])
        neg_texts.append(example.texts[2])
    
    # Batch into dictionary format
    features = {
        'query_texts': query_texts,
        'pos_texts': pos_texts,
        'neg_texts': neg_texts
    }
    
    return features, None

class LongformerMaxSimLoss(nn.Module):
    """
    A loss function that applies the MaxSim matching approach
    directly to a Longformer model while tracking gradient accumulated metrics.
    """
    def __init__(self, model, margin=0.2, gradient_accumulation_steps=8, max_length=256):
        super().__init__()
        self.model = model
        self.margin = margin
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_length = max_length
        
        # Tracking accumulated metrics
        self.accumulated_loss = 0.0
        self.accumulated_pos_scores = 0.0
        self.accumulated_neg_scores = 0.0
        self.accumulated_score_diff = 0.0
        self.current_step = 0
        
        # Get device
        self.device = next(model.parameters()).device
        logger.info(f"Using device: {self.device}")
        
        # Create a separate tokenizer for standalone operation
        model_name = "allenai/longformer-base-4096"
        logger.info(f"Creating standalone tokenizer from {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        logger.info(f"Using existing Longformer model, will apply MaxSim scoring")
    
    def encode_text(self, texts):
        """Process texts through the Longformer model to get token embeddings"""
        # Tokenize with limited length
        inputs = self.tokenizer(
            texts,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Process through model
        with torch.set_grad_enabled(self.model.training):
            outputs = self.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"]
            )
            
            # Get token embeddings (last hidden state)
            token_embeddings = outputs.last_hidden_state
            
            return token_embeddings
    
    def forward(self, features, labels=None):
        """Calculate MaxSim style loss between queries and documents"""
        # Extract text batches
        query_texts = features['query_texts']
        pos_texts = features['pos_texts']
        neg_texts = features['neg_texts']
        
        # Log sample on first step
        if self.current_step == 0:
            logger.info(f"Sample query: {query_texts[0][:100]}")
        
        # Get token embeddings
        query_embs = self.encode_text(query_texts)
        torch.cuda.empty_cache()
        
        pos_embs = self.encode_text(pos_texts)
        torch.cuda.empty_cache()
        
        neg_embs = self.encode_text(neg_texts)
        
        # Log shapes on first step
        if self.current_step == 0:
            logger.info(f"Embeddings shapes - Query: {query_embs.shape}, Pos: {pos_embs.shape}, Neg: {neg_embs.shape}")
        
        # Calculate MaxSim scores
        # For each query token, find the maximum similarity with any doc token
        pos_scores = torch.bmm(query_embs, pos_embs.transpose(1, 2))
        pos_scores = pos_scores.max(dim=2).values
        pos_scores = pos_scores.sum(dim=1)
        
        neg_scores = torch.bmm(query_embs, neg_embs.transpose(1, 2))
        neg_scores = neg_scores.max(dim=2).values
        neg_scores = neg_scores.sum(dim=1)
        
        # Compute loss with margin: max(0, margin - (pos_score - neg_score))
        loss = F.relu(self.margin - (pos_scores - neg_scores)).mean()
        
        # Accumulate metrics for WandB tracking
        self.current_step += 1
        self.accumulated_loss += loss.item()
        self.accumulated_pos_scores += pos_scores.mean().item()
        self.accumulated_neg_scores += neg_scores.mean().item()
        self.accumulated_score_diff += (pos_scores - neg_scores).mean().item()
        
        # Log accumulated metrics to wandb at the end of gradient accumulation cycle
        if self.current_step % self.gradient_accumulation_steps == 0 and wandb.run is not None:
            wandb.log({
                "batch_loss": self.accumulated_loss / self.gradient_accumulation_steps,
                "pos_scores_mean": self.accumulated_pos_scores / self.gradient_accumulation_steps,
                "neg_scores_mean": self.accumulated_neg_scores / self.gradient_accumulation_steps,
                "score_diff_mean": self.accumulated_score_diff / self.gradient_accumulation_steps,
                "gradient_update_step": self.current_step // self.gradient_accumulation_steps
            })
            
            # Reset accumulated values
            self.accumulated_loss = 0.0
            self.accumulated_pos_scores = 0.0
            self.accumulated_neg_scores = 0.0
            self.accumulated_score_diff = 0.0
        
        return loss

def evaluate_model(model, eval_dataloader, loss_fn):
    """
    Evaluate the model on a validation set and return metrics
    """
    model.eval()
    total_loss = 0
    total_pos_score = 0
    total_neg_score = 0
    total_score_diff = 0
    
    with torch.no_grad():
        for batch in eval_dataloader:
            features, _ = batch
            
            # Forward pass
            loss = loss_fn(features, None)
            
            # Accumulate metrics
            total_loss += loss.item()
            total_pos_score += loss_fn.accumulated_pos_scores
            total_neg_score += loss_fn.accumulated_neg_scores
            total_score_diff += loss_fn.accumulated_score_diff
            
            # Reset loss stats
            loss_fn.accumulated_pos_scores = 0.0
            loss_fn.accumulated_neg_scores = 0.0
            loss_fn.accumulated_score_diff = 0.0
    
    # Calculate averages
    n_batches = len(eval_dataloader)
    avg_metrics = {
        "eval_loss": total_loss / n_batches if n_batches > 0 else 0,
        "eval_pos_score": total_pos_score / n_batches if n_batches > 0 else 0,
        "eval_neg_score": total_neg_score / n_batches if n_batches > 0 else 0,
        "eval_score_diff": total_score_diff / n_batches if n_batches > 0 else 0,
    }
    
    # Switch back to training mode
    model.train()
    
    return avg_metrics

def prepare_colbert_training_data(
    queries_file, 
    corpus_file, 
    qrels_file, 
    negative_samples=3, 
    max_examples=None,
    cache_file=None
):
    """
    Load all training data into memory for faster processing.
    """
    # Check if cache exists
    if cache_file and os.path.exists(cache_file):
        logger.info(f"Loading cached triplets from {cache_file}")
        start_time = time.time()
        with open(cache_file, 'rb') as f:
            triplets = pickle.load(f)
        logger.info(f"Loaded {len(triplets)} triplets in {time.time() - start_time:.2f} seconds")
        return triplets
            
    logger.info("Loading queries, corpus, and qrels into memory")
    start_time = time.time()
    
    # Load queries
    queries = {}
    with open(queries_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                queries[parts[0]] = parts[1]
    
    # Load corpus
    corpus = {}
    with open(corpus_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                corpus[parts[0]] = parts[1]
    
    # Load qrels
    qrels = {}
    with open(qrels_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 4:
                qid, _, docid, _ = parts
                if qid not in qrels:
                    qrels[qid] = []
                qrels[qid].append(docid)
    
    logger.info(f"Loaded {len(queries)} queries, {len(corpus)} documents, and {len(qrels)} qrels in {time.time() - start_time:.2f} seconds")
    
    # Generate triplets
    logger.info("Generating training triplets")
    triplets = []
    query_ids = list(qrels.keys())
    random.shuffle(query_ids)
    
    for qid in query_ids:
        if qid not in queries:
            continue
            
        query_text = queries[qid]
        pos_doc_ids = qrels.get(qid, [])
        
        for pos_id in pos_doc_ids:
            if pos_id not in corpus:
                continue
                
            pos_text = corpus[pos_id]
            
            # Sample negative documents
            neg_candidates = [doc_id for doc_id in random.sample(list(corpus.keys()), 
                           min(negative_samples * 3, len(corpus))) 
                           if doc_id not in pos_doc_ids]
            neg_ids = neg_candidates[:negative_samples]
            
            # Create triplets
            for neg_id in neg_ids:
                if neg_id not in corpus:
                    continue
                    
                neg_text = corpus[neg_id]
                triplets.append(InputExample(texts=[query_text, pos_text, neg_text]))
                
                # Break early if max_examples is reached
                if max_examples and len(triplets) >= max_examples:
                    break
            
            if max_examples and len(triplets) >= max_examples:
                break
                
        if max_examples and len(triplets) >= max_examples:
            break
    
    logger.info(f"Generated {len(triplets)} training triplets in {time.time() - start_time:.2f} seconds")
    
    # Cache triplets if cache_file is provided
    if cache_file:
        logger.info(f"Caching triplets to {cache_file}")
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        with open(cache_file, 'wb') as f:
            pickle.dump(triplets, f)
    
    return triplets

def train_with_checkpointing(
    model,
    train_objectives,
    eval_dataloader=None,
    epochs=1,
    steps_per_epoch=None,
    optimizer_class=torch.optim.AdamW,
    optimizer_params={'lr': 2e-5},
    weight_decay=0.01,
    output_path=None,
    max_grad_norm=1.0,
    show_progress_bar=True,
    gradient_accumulation_steps=8,
    checkpoint_steps=50,  # Save checkpoint every N steps
    checkpoint_path=None,   # Directory to save checkpoints
    save_best_model=True,   # Save only the best model based on eval loss
    early_stopping_patience=3  # Number of evaluations with no improvement before stopping
):
    """
    Train the model with gradient accumulation, regular checkpointing, and save best model.
    """
    logger.info("Starting training with checkpointing and best model saving")
    
    # Get dataloader and loss function
    train_dataloader = train_objectives[0][0]
    train_loss = train_objectives[0][1]
    
    # Setup checkpoint directory
    if checkpoint_path is None and output_path is not None:
        checkpoint_path = os.path.join(output_path, "checkpoints")
    
    if checkpoint_path:
        os.makedirs(checkpoint_path, exist_ok=True)
        logger.info(f"Checkpoints will be saved to {checkpoint_path}")
    
    # Calculate steps per epoch
    if steps_per_epoch is None:
        steps_per_epoch = len(train_dataloader) // gradient_accumulation_steps
        if steps_per_epoch == 0:
            steps_per_epoch = 1
    
    # Create optimizer
    optimizer_grouped_parameters = [
        {'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in ['bias', 'LayerNorm.weight', 'LayerNorm.bias'])], 
         'weight_decay': weight_decay},
        {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in ['bias', 'LayerNorm.weight', 'LayerNorm.bias'])], 
         'weight_decay': 0.0}
    ]
    
    optimizer = optimizer_class(optimizer_grouped_parameters, **optimizer_params)
    
    # Create scheduler with warmup
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    
    # Training loop variables
    global_step = 0
    best_eval_metric = float('inf')  # For minimizing loss
    best_model_path = None
    no_improvement_count = 0
    checkpoint_info = []
    
    model.train()
    
    for epoch in range(epochs):
        if show_progress_bar:
            progress_bar = tqdm(range(steps_per_epoch), desc=f"Epoch {epoch+1}/{epochs}")
        
        # Track accumulated loss
        train_loss_value = 0
        
        # Zero gradients at start of epoch
        optimizer.zero_grad()
        
        for step, batch in enumerate(train_dataloader):
            features, labels = batch
            
            # Forward pass
            loss = train_loss(features, labels)
            
            # Normalize loss for gradient accumulation
            loss_to_backward = loss / gradient_accumulation_steps
            
            # Backward pass
            loss_to_backward.backward()
            
            # Only update after accumulating gradients
            if (step + 1) % gradient_accumulation_steps == 0 or step == len(train_dataloader) - 1:
                # Clip gradients
                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                
                # Update parameters and learning rate
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                
                # Update progress bar
                if show_progress_bar:
                    progress_bar.update(1)
                
                global_step += 1
                train_loss_value += loss.item()
                
                # Log learning rate to WandB
                if wandb.run is not None:
                    wandb.log({
                        "learning_rate": scheduler.get_last_lr()[0],
                        "global_step": global_step
                    })
                
                # Regular checkpointing
                if checkpoint_path and checkpoint_steps > 0 and global_step % checkpoint_steps == 0:
                    checkpoint_file = os.path.join(checkpoint_path, f"checkpoint-{global_step}")
                    
                    # Save model
                    model.save_pretrained(checkpoint_file)
                    
                    # Save optimizer and scheduler state
                    torch.save({
                        'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(),
                        'global_step': global_step,
                        'epoch': epoch,
                    }, os.path.join(checkpoint_file, "training_state.pt"))
                    
                    logger.info(f"Saved checkpoint at step {global_step} to {checkpoint_file}")
                    checkpoint_info.append({"step": global_step, "path": checkpoint_file})
                
                # Evaluate model if eval_dataloader is provided
                if eval_dataloader is not None and (checkpoint_steps > 0 and global_step % checkpoint_steps == 0):
                    eval_metrics = evaluate_model(model, eval_dataloader, train_loss)
                    
                    # Log evaluation metrics
                    logger.info(f"Evaluation at step {global_step}: {eval_metrics}")
                    if wandb.run is not None:
                        wandb.log(eval_metrics)
                    
                    # Check for best model
                    current_metric = eval_metrics["eval_loss"]
                    
                    if save_best_model:
                        if current_metric < best_eval_metric:
                            # New best model
                            best_eval_metric = current_metric
                            
                            # Create best model directory
                            if output_path:
                                best_model_dir = os.path.join(output_path, "best_model")
                                os.makedirs(best_model_dir, exist_ok=True)
                                
                                # Save best model
                                model.save_pretrained(best_model_dir)
                                
                                # Record best model checkpoint
                                if best_model_path and os.path.exists(best_model_path) and best_model_path != best_model_dir:
                                    # Remove previous best model if it exists and is different
                                    logger.info(f"Removing previous best model at {best_model_path}")
                                
                                best_model_path = best_model_dir
                                logger.info(f"New best model with eval_loss={best_eval_metric:.4f} saved to {best_model_path}")
                                
                                # Log best metric to wandb
                                if wandb.run is not None:
                                    wandb.run.summary["best_eval_loss"] = best_eval_metric
                                    wandb.run.summary["best_model_step"] = global_step
                                    wandb.run.summary["best_model_epoch"] = epoch + 1
                            
                            # Reset early stopping counter
                            no_improvement_count = 0
                        else:
                            # No improvement
                            no_improvement_count += 1
                            logger.info(f"No improvement for {no_improvement_count} evaluation rounds")
                            
                            # Check for early stopping
                            if early_stopping_patience > 0 and no_improvement_count >= early_stopping_patience:
                                logger.info(f"Early stopping triggered after {no_improvement_count} evaluations without improvement")
                                # Break out of training loop
                                break
                
                # Free up memory
                torch.cuda.empty_cache()
        
        # Check for early stopping at epoch level
        if early_stopping_patience > 0 and no_improvement_count >= early_stopping_patience:
            logger.info(f"Early stopping triggered. Ending training after epoch {epoch+1}/{epochs}")
            break
        
        # Log epoch results
        avg_loss = train_loss_value / steps_per_epoch if steps_per_epoch > 0 else 0
        logger.info(f"Epoch {epoch+1}: Average Loss = {avg_loss:.4f}")
        
        if wandb.run is not None:
            wandb.log({
                "train_loss_epoch": avg_loss,
                "epoch": epoch + 1
            })
    
    # Save final model if requested and if we're not only saving the best model
    if output_path is not None and (not save_best_model or best_model_path is None):
        final_model_dir = os.path.join(output_path, "final_model")
        os.makedirs(final_model_dir, exist_ok=True)
        model.save_pretrained(final_model_dir)
        logger.info(f"Final model saved to {final_model_dir}")
    
    # If we have a best model and save_best_model is True, copy it to the output_path
    if save_best_model and best_model_path and output_path:
        # If output_path doesn't exist yet, create it
        if not os.path.exists(output_path):
            os.makedirs(output_path, exist_ok=True)
            
        # Copy the best model to the output_path if they're different
        if os.path.normpath(best_model_path) != os.path.normpath(output_path):
            logger.info(f"Copying best model from {best_model_path} to {output_path}")
            
            # Get all files in best_model_path
            for item in os.listdir(best_model_path):
                src_path = os.path.join(best_model_path, item)
                dst_path = os.path.join(output_path, item)
                
                # Copy file or directory
                if os.path.isfile(src_path):
                    shutil.copy2(src_path, dst_path)
                elif os.path.isdir(src_path):
                    if os.path.exists(dst_path):
                        shutil.rmtree(dst_path)
                    shutil.copytree(src_path, dst_path)
    
    # Log checkpoint information to wandb
    if wandb.run is not None and checkpoint_info:
        wandb.run.summary["checkpoints"] = checkpoint_info
        
    # Return the trained model
    return model

def train_longformer_with_maxsim(
    model_name_or_path,
    queries_file,
    corpus_file,
    qrels_file,
    output_path,
    eval_queries_file=None,  # Added eval data files
    eval_corpus_file=None,
    eval_qrels_file=None,
    max_seq_length=256,
    epochs=3,
    batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-5,
    negative_samples=3,
    margin=0.2,
    max_examples=None,
    cache_file=None,
    checkpoint_steps=50,  # Save checkpoint every N steps
    save_best_model=True,   # Save only the best model
    early_stopping_patience=3,  # Number of evaluations with no improvement before stopping
    wandb_project="Embedding Model Training",
    wandb_run_name=None,
    wandb_tags=None
):
    """
    Train a Longformer model with MaxSim scoring, regular checkpointing, and best model saving.
    """
    # Clean up memory
    torch.cuda.empty_cache()
    gc.collect()
    
    # Initialize wandb
    if has_wandb and wandb_project:
        # Generate run name if not provided
        if not wandb_run_name:
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            model_short_name = model_name_or_path.split('/')[-1]
            wandb_run_name = f"longformer-maxsim-{model_short_name}-{timestamp}"
        
        # Add tags
        if wandb_tags is None:
            wandb_tags = []
        wandb_tags.extend([
            f"grad_accum_{gradient_accumulation_steps}",
            f"batch_{batch_size}",
            "longformer_maxsim"
        ])
        
        # Start wandb run
        wandb.init(
            project=wandb_project,
            name=wandb_run_name,
            tags=wandb_tags,
            config={
                "model_name": model_name_or_path,
                "max_seq_length": max_seq_length,
                "epochs": epochs,
                "batch_size": batch_size,
                "gradient_accumulation_steps": gradient_accumulation_steps,
                "effective_batch_size": batch_size * gradient_accumulation_steps,
                "learning_rate": learning_rate,
                "negative_samples": negative_samples,
                "margin": margin,
                "approach": "longformer_maxsim",
                "checkpoint_steps": checkpoint_steps,
                "save_best_model": save_best_model,
                "early_stopping_patience": early_stopping_patience
            }
        )
    
    # Load Longformer model directly
    logger.info(f"Loading Longformer model from {model_name_or_path}")
    model = LongformerModel.from_pretrained(model_name_or_path)
    model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    
    # Prepare training data
    logger.info("Loading training data")
    try:
        train_examples = prepare_colbert_training_data(
            queries_file=queries_file,
            corpus_file=corpus_file,
            qrels_file=qrels_file,
            negative_samples=negative_samples,
            max_examples=max_examples,
            cache_file=cache_file
        )
        logger.info(f"Loaded {len(train_examples)} training examples")
    except Exception as e:
        logger.error(f"Error loading training data: {str(e)}")
        raise
    
    # Create training dataset and dataloader
    try:
        train_dataset = TripletDataset(train_examples)
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=1,
            collate_fn=custom_collate_fn
        )
        logger.info(f"Created training dataloader with {len(train_dataloader)} batches")
    except Exception as e:
        logger.error(f"Error creating training dataloader: {str(e)}")
        raise
    
    # Create MaxSim loss
    try:
        train_loss = LongformerMaxSimLoss(
            model=model,
            margin=margin,
            gradient_accumulation_steps=gradient_accumulation_steps,
            max_length=max_seq_length
        )
        logger.info("Created LongformerMaxSimLoss")
    except Exception as e:
        logger.error(f"Error creating loss function: {str(e)}")
        raise
    
    # Prepare evaluation data if provided
    eval_dataloader = None
    eval_examples = None
    
    if eval_queries_file and eval_corpus_file and eval_qrels_file:
        logger.info("Loading evaluation data")
        try:
            eval_examples = prepare_colbert_training_data(
                queries_file=eval_queries_file,
                corpus_file=eval_corpus_file,
                qrels_file=eval_qrels_file,
                negative_samples=negative_samples,
                max_examples=max_examples // 5 if max_examples else None,  # Use smaller eval set
                cache_file=None  # Don't cache eval examples
            )
            
            eval_dataset = TripletDataset(eval_examples)
            eval_dataloader = DataLoader(
                eval_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=1,
                collate_fn=custom_collate_fn
            )
            logger.info(f"Created evaluation dataloader with {len(eval_dataloader)} batches")
        except Exception as e:
            logger.warning(f"Error loading evaluation data: {str(e)}. Continuing without evaluation.")
            eval_dataloader = None
    
    # Create checkpoint directory
    checkpoint_path = os.path.join(output_path, "checkpoints")
    os.makedirs(checkpoint_path, exist_ok=True)
    
    # Calculate steps per epoch
    steps_per_epoch = len(train_dataloader) // gradient_accumulation_steps
    if steps_per_epoch == 0:
        steps_per_epoch = 1
    
    logger.info(f"Starting training with steps_per_epoch={steps_per_epoch}, checkpointing every {checkpoint_steps} steps")
    
    # Train model
    try:
        model = train_with_checkpointing(
            model=model,
            train_objectives=[(train_dataloader, train_loss)],
            eval_dataloader=eval_dataloader,
            epochs=epochs,
            steps_per_epoch=steps_per_epoch,
            optimizer_class=torch.optim.AdamW,
            optimizer_params={'lr': learning_rate},
            weight_decay=0.01,
            output_path=output_path,
            max_grad_norm=1.0,
            show_progress_bar=True,
            gradient_accumulation_steps=gradient_accumulation_steps,
            checkpoint_steps=checkpoint_steps,
            checkpoint_path=checkpoint_path,
            save_best_model=save_best_model,
            early_stopping_patience=early_stopping_patience
        )
        logger.info(f"Training complete. Model saved to {output_path}")
    except Exception as e:
        logger.error(f"Error during training: {str(e)}")
        if wandb.run is not None:
            wandb.run.summary["training_error"] = str(e)
        raise
    
    # Log final metrics to wandb
    if wandb.run is not None:
        wandb.run.summary["training_completed"] = True
        wandb.run.summary["final_epoch"] = epochs
        wandb.run.summary["training_examples"] = len(train_examples)
        
        # Log best model information
        if save_best_model:
            wandb.run.summary["best_model_saved"] = True
            wandb.run.summary["best_model_path"] = output_path
    
    # Clean up
    torch.cuda.empty_cache()
    gc.collect()
    
    return model

def process_json_and_train_batch(
    json_file, 
    output_dir,
    model_name="allenai/longformer-base-4096",
    eval_percentage=0.1,
    random_seed=42,
    max_seq_length=256,
    batch_size=2,
    gradient_accumulation_steps=16,
    epochs=3,
    learning_rate=2e-5,
    negative_samples=3,
    margin=0.2,
    max_examples=None,
    checkpoint_steps=50,      # Save checkpoint every N steps
    save_best_model=True,       # Only save best model
    early_stopping_patience=3,  # Early stopping patience
    wandb_project="Embedding Model Training",
    wandb_run_name=None,
    wandb_tags=None
):
    """
    Process a JSON dataset and train a Longformer model with MaxSim scoring.
    """
    # Create data files directory
    data_dir = os.path.join(output_dir, 'data')
    model_dir = os.path.join(output_dir, 'model')
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    
    # Path for triplet cache
    triplet_cache = os.path.join(data_dir, "triplets_cache.pkl")
    
    # Check if data files already exist
    data_files = None
    train_queries_path = os.path.join(data_dir, 'train', 'queries.tsv')
    
    if os.path.exists(train_queries_path):
        logger.info(f"Using existing data files in {data_dir}")
        # Reconstruct the data_files dictionary
        data_files = {
            'train': {
                'queries': os.path.join(data_dir, 'train', 'queries.tsv'),
                'corpus': os.path.join(data_dir, 'train', 'collection.tsv'),
                'qrels': os.path.join(data_dir, 'train', 'qrels.tsv')
            },
            'eval': {
                'queries': os.path.join(data_dir, 'eval', 'queries.tsv'),
                'corpus': os.path.join(data_dir, 'eval', 'collection.tsv'),
                'qrels': os.path.join(data_dir, 'eval', 'qrels.tsv')
            },
            'corpus': os.path.join(data_dir, 'corpus.tsv')
        }
    else:
        # Generate TSV files from JSON
        data_files = generate_data_files(
            json_file=json_file,
            output_dir=data_dir,
            eval_percentage=eval_percentage,
            random_seed=random_seed
        )
    
    # Train model using longformer with maxsim
    logger.info(f"Training Longformer model with MaxSim scoring, gradient accumulation, and checkpointing")
    model = train_longformer_with_maxsim(
        model_name_or_path=model_name,
        queries_file=data_files['train']['queries'],
        corpus_file=data_files['train']['corpus'],
        qrels_file=data_files['train']['qrels'],
        output_path=model_dir,
        # Evaluation data if available
        eval_queries_file=data_files.get('eval', {}).get('queries'),
        eval_corpus_file=data_files.get('eval', {}).get('corpus'),
        eval_qrels_file=data_files.get('eval', {}).get('qrels'),
        max_seq_length=max_seq_length,
        epochs=epochs,
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        negative_samples=negative_samples,
        margin=margin,
        max_examples=max_examples,
        cache_file=triplet_cache,
        checkpoint_steps=checkpoint_steps,
        save_best_model=save_best_model,
        early_stopping_patience=early_stopping_patience,
        wandb_project=wandb_project,
        wandb_run_name=wandb_run_name,
        wandb_tags=wandb_tags
    )
    
    logger.info(f"Training complete. Model saved to {model_dir}")
    
    return {
        'data_files': data_files,
        'model_dir': model_dir
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Longformer with MaxSim scoring")
    parser.add_argument("--json", default="colbert_training_data_errors_10percent.json", help="Path to JSON dataset file")
    parser.add_argument("--output", default="output", help="Output directory for model and data files")
    parser.add_argument("--model", default="allenai/longformer-base-4096", help="Longformer model path")
    parser.add_argument("--eval-percent", type=float, default=0.1, help="Percentage of data to use for evaluation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--max-length", type=int, default=4096, help="Maximum sequence length")
    parser.add_argument("--batch-size", type=int, default=6, help="Batch size")
    parser.add_argument("--grad-accum", type=int, default=64, help="Gradient accumulation steps")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--margin", type=float, default=0.2, help="Margin for loss function")
    parser.add_argument("--neg-samples", type=int, default=3, help="Negative samples per query-doc pair")
    parser.add_argument("--max-examples", type=int, default=None, help="Maximum training examples")
    parser.add_argument("--checkpoint-steps", type=int, default=50, help="Save checkpoint every N steps")
    parser.add_argument("--save-best-only", action="store_true", help="Save only the best model based on validation loss")
    parser.add_argument("--early-stopping", type=int, default=3, help="Early stopping patience (0 to disable)")
    parser.add_argument("--wandb-project", default="Embedding Model Training Full Size", help="Weights & Biases project name")
    parser.add_argument("--wandb-run-name", default=None, help="Weights & Biases run name")
    parser.add_argument("--wandb-tags", nargs="*", default=None, help="Additional tags for Weights & Biases")
    
    args = parser.parse_args()
    
    # Set random seed for reproducibility
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Performance optimizations
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    
    # Process JSON and train
    try:
        results = process_json_and_train_batch(
            json_file=args.json,
            output_dir=args.output,
            model_name=args.model,
            eval_percentage=args.eval_percent,
            random_seed=args.seed,
            max_seq_length=args.max_length,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            epochs=args.epochs,
            learning_rate=args.lr,
            negative_samples=args.neg_samples,
            margin=args.margin,
            max_examples=args.max_examples,
            checkpoint_steps=args.checkpoint_steps,
            save_best_model=args.save_best_only,
            early_stopping_patience=args.early_stopping,
            wandb_project=args.wandb_project,
            wandb_run_name=args.wandb_run_name,
            wandb_tags=args.wandb_tags
        )
        
        # Print summary
        logger.info("\nTraining Summary:")
        logger.info(f"- JSON dataset: {args.json}")
        logger.info(f"- Model saved to: {results['model_dir']}")
        logger.info(f"- Effective batch size: {args.batch_size * args.grad_accum}")
        logger.info(f"- Checkpoint interval: Every {args.checkpoint_steps} steps")
        if args.save_best_only:
            logger.info(f"- Best model only: Yes (saving only the best checkpoint)")
        else:
            logger.info(f"- Best model only: No (saving all checkpoints)")
        if args.early_stopping > 0:
            logger.info(f"- Early stopping: Enabled (patience={args.early_stopping})")
        else:
            logger.info(f"- Early stopping: Disabled")
        logger.info(f"- Training completed successfully!")
        
    except KeyboardInterrupt:
        logger.info("Training interrupted by user. Closing WandB run...")
        if has_wandb and wandb.run is not None:
            wandb.run.finish(exit_code=1)
    except Exception as e:
        logger.error(f"Error during training: {str(e)}")
        if has_wandb and wandb.run is not None:
            wandb.run.finish(exit_code=1)
        raise