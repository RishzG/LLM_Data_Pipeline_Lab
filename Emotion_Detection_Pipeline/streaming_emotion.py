# streaming_emotion.py
"""
Multi-Process Streaming Emotion Detection Pipeline
--------------------------------------------------
Production-ready script demonstrating parallel data loading 
with manual sharding for emotion classification.

Usage:
    python streaming_emotion.py

This script:
- Loads the dair-ai/emotion dataset in streaming mode
- Shards data across multiple worker processes
- Tokenizes on-the-fly using DeBERTa
- Demonstrates production patterns for large-scale emotion detection
"""

import os
import torch
from torch.utils.data import IterableDataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer
import multiprocessing as mp
from collections import Counter

# =============================================================================
# Configuration
# =============================================================================
CONFIG = {
    "dataset": "dair-ai/emotion",
    "model": "distilbert-base-uncased",
    "max_length": 128,
    "batch_size": 8,
    "num_workers": 4,
    "batches_per_worker": 3,  # Limit for demo
}

EMOTION_LABELS = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise"
}

# =============================================================================
# Manual Sharding Function
# =============================================================================
def manual_shard(dataset_iter, num_shards, shard_index):
    """
    Distribute streaming data across workers using modulo indexing.
    Each worker processes every Nth example where N = num_shards.
    """
    for idx, example in enumerate(dataset_iter):
        if idx % num_shards == shard_index:
            yield example

# =============================================================================
# Streaming Dataset Class
# =============================================================================
class EmotionStreamingDataset(IterableDataset):
    """
    Streaming dataset for emotion classification with on-the-fly tokenization.
    Designed for multi-process data loading.
    """
    
    def __init__(self, dataset_iter, tokenizer, max_length):
        self.dataset_iter = dataset_iter
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __iter__(self):
        for example in self.dataset_iter:
            tokens = self.tokenizer(
                example["text"],
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
                return_tensors="pt"
            )
            yield {
                "input_ids": tokens["input_ids"].squeeze(0),
                "attention_mask": tokens["attention_mask"].squeeze(0),
                "labels": torch.tensor(example["label"], dtype=torch.long),
            }

# =============================================================================
# Collate Function
# =============================================================================
def collate_fn(batch):
    """Stack individual examples into batched tensors."""
    return {
        "input_ids": torch.stack([ex["input_ids"] for ex in batch]),
        "attention_mask": torch.stack([ex["attention_mask"] for ex in batch]),
        "labels": torch.stack([ex["labels"] for ex in batch]),
    }

# =============================================================================
# Worker Entry Point
# =============================================================================
def worker_entry(rank, world_size, config):
    """
    Entry point for each worker process.
    Loads its shard of the data and processes batches.
    """
    # Load streaming dataset
    stream_ds = load_dataset(config["dataset"], split="train", streaming=True)
    
    # Get this worker's shard
    sharded_iter = manual_shard(stream_ds, world_size, rank)
    
    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config["model"])
    
    # Create dataset and loader
    emotion_dataset = EmotionStreamingDataset(
        sharded_iter, 
        tokenizer, 
        config["max_length"]
    )
    loader = DataLoader(
        emotion_dataset, 
        batch_size=config["batch_size"], 
        collate_fn=collate_fn, 
        num_workers=0  # Already in a worker process
    )
    
    print(f"[PID {os.getpid()} | Worker {rank}] Starting...")
    
    # Process batches
    emotion_counts = Counter()
    for batch_idx, batch in enumerate(loader):
        labels = batch["labels"].tolist()
        emotion_counts.update(labels)
        
        emotions_str = ", ".join([EMOTION_LABELS[l] for l in labels])
        print(f"[Worker {rank}] Batch {batch_idx} | Shape: {tuple(batch['input_ids'].shape)} | Emotions: [{emotions_str}]")
        
        if batch_idx + 1 >= config["batches_per_worker"]:
            break
    
    # Print summary for this worker
    print(f"[Worker {rank}] Done. Emotion counts: {dict(emotion_counts)}")

# =============================================================================
# Multi-Process Launcher
# =============================================================================
def launch_multi_process(config):
    """
    Launch multiple worker processes for parallel data loading.
    Uses 'spawn' context for cross-platform compatibility.
    """
    num_procs = config["num_workers"]
    ctx = mp.get_context("spawn")
    
    print(f" Launching {num_procs} worker processes...")
    print(f" Dataset: {config['dataset']}")
    print(f" Model: {config['model']}")
    print(f" Batch size: {config['batch_size']}")
    print("-" * 60)
    
    processes = []
    for rank in range(num_procs):
        p = ctx.Process(
            target=worker_entry, 
            args=(rank, num_procs, config)
        )
        p.start()
        processes.append(p)
    
    # Wait for all workers to complete
    for p in processes:
        p.join()
    
    print("-" * 60)
    print(" All workers finished!")

# =============================================================================
# Main Entry Point
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print(" Emotion Detection - Multi-Process Streaming Pipeline")
    print("=" * 60)
    print()
    
    launch_multi_process(CONFIG)
