"""
Train Generative Recommendation Model (TransformerRec)

Step 3: Train the generative recommendation model - a Transformer that
autoregressively generates semantic IDs for candidate items.

This script implements the training pipeline for TIGER-style generative retrieval:
  - Load user interaction sequences (from Amazon dataset preprocessing)
  - Load semantic IDs from RQ-VAE (checkpoints/rqvae/semantic_ids.npy)
  - Convert item sequences to semantic ID sequences
  - Train TransformerRec to autoregressively predict semantic ID tokens
  - Build trie from all semantic IDs for constrained generation
  - Evaluate with perplexity, token accuracy, exact match accuracy

Correspondence to papers:
  - TIGER (Rajput et al., 2023): "The model autoregressively generates semantic IDs"
  - OneRec (ByteDance, 2024): "Token-based autoregressive generation of item sequences"
  - ETEGRec: "Generative retrieval replacing traditional index-matching"

Usage:
    python train_generative.py --rqvae_checkpoint checkpoints/rqvae/rqvae_best.pt
"""

import argparse
import os
import pickle
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Optional, Tuple
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Project imports
from models.transformer_rec import TransformerRec
from models.trie import Trie, build_trie_from_semantic_ids


# =============================================================================
# Dataset: Semantic ID Sequence Dataset for Autoregressive Training
# =============================================================================

class SemanticIDSequenceDataset(Dataset):
    """
    Dataset that converts item ID sequences into semantic ID sequences
    for autoregressive generative training.

    Data format:
        - sequences: List of item ID sequences (each item ID is an integer)
        - semantic_ids: np.ndarray of shape (num_items, num_codebooks)
                       Maps item_id -> [c_1, c_2, ..., c_K]
        - max_seq_len: Maximum sequence length (truncate/pad)

    For each session [item_1, item_2, ..., item_K]:
        Input:  semantic IDs of items [item_1, ..., item_{K-1}]
        Target: semantic ID of item K (the next item)

    Training modes:
        Mode A - Single item prediction: Flatten all (prefix, next_item) pairs
                 from all sessions into independent training samples.
        Mode B - Session-level: Use full session sequence for next-item prediction.
    """

    def __init__(
        self,
        sequences: List[List[int]],
        semantic_ids: np.ndarray,
        max_seq_len: int = 50,
        num_codebooks: int = 3,
        mode: str = "session",
    ):
        """
        Args:
            sequences: List of user sequences, each a list of item IDs (ints).
            semantic_ids: np.ndarray of shape (num_items, num_codebooks).
                         Maps item_id -> semantic_id (array of K integers).
            max_seq_len: Max sequence length (truncate from left if longer).
            num_codebooks: Number of codebooks (K).
            mode: "session" (session-level) or "flattened" (all prefix-target pairs).
        """
        self.semantic_ids = semantic_ids
        self.max_seq_len = max_seq_len
        self.num_codebooks = num_codebooks
        self.mode = mode

        if mode == "flattened":
            # Pre-compute all (prefix, target) pairs
            self.samples = []  # List of (prefix_semantic_ids, target_semantic_id)
            for seq in sequences:
                if len(seq) < 2:
                    continue
                # Truncate if necessary
                seq = seq[-max_seq_len:] if len(seq) > max_seq_len else seq
                # For each position t >= 1, predict item_t given items_0..t-1
                for t in range(1, len(seq)):
                    prefix_items = seq[:t]
                    target_item = seq[t]
                    # Convert to semantic IDs
                    prefix_sem_ids = self.semantic_ids[prefix_items]  # (t, K)
                    target_sem_id = self.semantic_ids[target_item]    # (K,)
                    self.samples.append((prefix_sem_ids, target_sem_id))
        else:
            # Session mode: store full sequences
            self.sequences = []
            for seq in sequences:
                if len(seq) < 2:
                    continue
                seq = seq[-max_seq_len:] if len(seq) > max_seq_len else seq
                self.sequences.append(seq)

    def __len__(self) -> int:
        if self.mode == "flattened":
            return len(self.samples)
        else:
            return len(self.sequences)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Returns:
            For "flattened" mode:
                {
                    "prefix": (T, K) semantic IDs of prefix,
                    "target": (K,) semantic ID of next item,
                    "prefix_len": scalar, length of prefix
                }
            For "session" mode:
                {
                    "semantic_ids": (seq_len, K) semantic IDs of all items,
                    "seq_len": scalar, length of sequence
                    "target": (K,) semantic ID of last item (for validation)
                }
        """
        if self.mode == "flattened":
            prefix_sem_ids, target_sem_id = self.samples[idx]
            return {
                "prefix": torch.tensor(prefix_sem_ids, dtype=torch.long),  # (T, K)
                "target": torch.tensor(target_sem_id, dtype=torch.long),   # (K,)
                "prefix_len": len(prefix_sem_ids),
            }
        else:
            seq = self.sequences[idx]
            sem_ids = self.semantic_ids[seq]  # (seq_len, K)
            return {
                "semantic_ids": torch.tensor(sem_ids, dtype=torch.long),  # (L, K)
                "seq_len": len(seq),
                "target": torch.tensor(sem_ids[-1], dtype=torch.long),    # (K,)
            }


def collate_session_batch(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Collate function for session-mode dataset.
    Pads sequences to the same length within a batch.
    """
    max_len = max(item["seq_len"] for item in batch)

    batch_size = len(batch)
    K = batch[0]["semantic_ids"].shape[1]

    padded_sem_ids = torch.zeros(batch_size, max_len, K, dtype=torch.long)
    lengths = torch.zeros(batch_size, dtype=torch.long)
    targets = torch.zeros(batch_size, K, dtype=torch.long)

    for i, item in enumerate(batch):
        seq_len = item["seq_len"]
        padded_sem_ids[i, :seq_len, :] = item["semantic_ids"]
        lengths[i] = seq_len
        targets[i] = item["target"]

    # Input: all items except the last; Target: all items (shifted)
    input_seq = padded_sem_ids[:, :-1, :]  # (B, max_len-1, K)
    target_seq = padded_sem_ids[:, 1:, :]  # (B, max_len-1, K)

    return {
        "input_seq": input_seq,
        "target_seq": target_seq,
        "lengths": lengths,
        "seq_len": max_len - 1,
    }


def collate_flattened_batch(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Collate function for flattened-mode dataset.
    Pads prefix sequences to the same length.
    """
    max_prefix_len = max(item["prefix_len"] for item in batch)

    batch_size = len(batch)
    K = batch[0]["target"].shape[0]

    padded_prefix = torch.zeros(batch_size, max_prefix_len, K, dtype=torch.long)
    prefix_lengths = torch.zeros(batch_size, dtype=torch.long)
    targets = torch.zeros(batch_size, K, dtype=torch.long)

    for i, item in enumerate(batch):
        plen = item["prefix_len"]
        padded_prefix[i, :plen, :] = item["prefix"]
        prefix_lengths[i] = plen
        targets[i] = item["target"]

    return {
        "prefix": padded_prefix,
        "prefix_len": prefix_lengths,
        "target": targets,
    }


# =============================================================================
# Trie Construction
# =============================================================================

def build_trie_from_all_semantic_ids(semantic_ids: np.ndarray) -> Trie:
    """
    Build a trie from all semantic IDs in the catalog.

    Args:
        semantic_ids: np.ndarray of shape (num_items, num_codebooks).

    Returns:
        Trie object containing all semantic IDs.
    """
    sem_ids_list = [sem_ids.tolist() for sem_ids in semantic_ids]
    item_indices = list(range(len(sem_ids_list)))
    trie = build_trie_from_semantic_ids(sem_ids_list, item_indices)
    return trie


# =============================================================================
# Metrics Computation
# =============================================================================

@torch.no_grad()
def compute_perplexity(model: TransformerRec, data_loader: DataLoader, device: torch.device) -> float:
    """
    Compute perplexity (exp(mean cross-entropy)) over the dataset.

    For session-level evaluation:
        - For each session, compute cross-entropy at each position.
        - Average across all positions and samples.
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for batch in data_loader:
        input_seq = batch["input_seq"].to(device)  # (B, L, K)
        target_seq = batch["target_seq"].to(device)  # (B, L, K)

        # Forward pass
        logits = model(input_seq, return_all=False)  # (B, L, K, V)

        # Compute cross-entropy at each position
        B, L, K, V = logits.shape
        for t in range(L):
            for k_idx in range(K):
                pred = logits[:, t, k_idx, :]  # (B, V)
                target = target_seq[:, t, k_idx]  # (B,)
                loss = F.cross_entropy(pred, target, reduction='sum')
                total_loss += loss.item()
                total_tokens += B

    # Perplexity = exp(mean cross-entropy)
    mean_loss = total_loss / max(total_tokens, 1)
    perplexity = np.exp(mean_loss)
    return perplexity


@torch.no_grad()
def compute_token_accuracy(
    model: TransformerRec, data_loader: DataLoader, device: torch.device
) -> Tuple[float, float]:
    """
    Compute token-level accuracy and exact-match accuracy.

    Returns:
        token_acc: Fraction of correctly predicted codebook tokens.
        exact_acc: Fraction of items where ALL codebook tokens are correct.
    """
    model.eval()
    total_tokens = 0
    correct_tokens = 0
    total_items = 0
    exact_matches = 0

    for batch in data_loader:
        input_seq = batch["input_seq"].to(device)  # (B, L, K)
        target_seq = batch["target_seq"].to(device)  # (B, L, K)

        logits = model(input_seq, return_all=False)  # (B, L, K, V)

        B, L, K, V = logits.shape
        predictions = logits.argmax(dim=-1)  # (B, L, K)

        for t in range(L):
            # Token accuracy at position t
            correct = (predictions[:, t, :] == target_seq[:, t, :])  # (B, K)
            total_tokens += B * K
            correct_tokens += correct.sum().item()

            # Exact match: all K codebook tokens correct at position t
            exact = correct.all(dim=-1)  # (B,)
            total_items += B
            exact_matches += exact.sum().item()

    token_acc = correct_tokens / max(total_tokens, 1)
    exact_acc = exact_matches / max(total_items, 1)
    return token_acc, exact_acc


# =============================================================================
# Generation and Retrieval Evaluation
# =============================================================================

@torch.no_grad()
def generate_and_evaluate(
    model: TransformerRec,
    data_loader: DataLoader,
    trie: Trie,
    device: torch.device,
    top_k: int = 10,
    chunk_size: int = 1000,
) -> Dict[str, float]:
    """
    Generate semantic IDs for validation sequences and compute retrieval metrics.

    For each session prefix:
        1. Run model.forward(prefix) to get logits for the next item.
        2. Score ALL valid semantic IDs from the trie using chunked computation.
        3. Take top-k by score and compute HR@k and NDCG@k.

    To handle large catalogs efficiently, candidate scoring is done in chunks
    (default chunk_size=1000).

    Args:
        model: TransformerRec model.
        data_loader: DataLoader with session data.
        trie: Trie containing all valid semantic IDs.
        device: torch device.
        top_k: Maximum k for HR@k and NDCG@k (up to 10).
        chunk_size: Number of candidates to score at once (to control memory usage).

    Returns:
        Dictionary with retrieval metrics (HR@k, NDCG@k).
    """
    model.eval()

    # Get all valid semantic IDs from the trie
    all_sem_ids = trie.get_all_semantic_ids()  # List of List[int]
    all_sem_ids_tensor = torch.tensor(all_sem_ids, dtype=torch.long, device=device)  # (N, K)
    num_candidates = len(all_sem_ids)

    # Build mapping from semantic ID tuple to index (for fast ground truth lookup)
    sem_id_to_idx = {tuple(s): i for i, s in enumerate(all_sem_ids)}

    hr_at_k = {1: 0, 5: 0, 10: 0}
    ndcg_at_k = {1: 0, 5: 0, 10: 0}
    total = 0

    for batch in data_loader:
        input_seq = batch["input_seq"].to(device)  # (B, L, K)
        target_seq = batch["target_seq"].to(device)  # (B, L, K)
        B = input_seq.shape[0]

        # Get model logits for the next item at the last position
        logits = model(input_seq, return_all=False)  # (B, L, K, V)
        last_pos_log_probs = F.log_softmax(logits[:, -1, :, :], dim=-1)  # (B, K, V)

        for i in range(B):
            # Ground truth: next item after the prefix (last target)
            gt = tuple(target_seq[i, -1, :].cpu().tolist())
            gt_idx = sem_id_to_idx.get(gt)

            if gt_idx is None:
                continue  # Ground truth not in trie (shouldn't happen)

            # Score all candidates in chunks to control memory usage
            # For each chunk of candidates: compute log P(candidate | prefix)
            all_scores = []
            for start in range(0, num_candidates, chunk_size):
                end = min(start + chunk_size, num_candidates)
                chunk_sem_ids = all_sem_ids_tensor[start:end]  # (chunk, K)
                chunk_size_actual = end - start

                # last_pos_log_probs[i]: (K, V), chunk_sem_ids: (chunk, K)
                # Expand: (chunk, K, V) -> gather along V -> (chunk, K) -> sum -> (chunk,)
                chunk_log_probs = last_pos_log_probs[i].unsqueeze(0).expand(
                    chunk_size_actual, -1, -1
                ).gather(
                    2, chunk_sem_ids.unsqueeze(-1)
                ).squeeze(-1).sum(dim=-1)  # (chunk,)

                all_scores.append(chunk_log_probs)

            all_scores = torch.cat(all_scores, dim=0)  # (N,)

            # Get top-k candidates
            actual_k = min(top_k, num_candidates)
            top_k_scores, top_k_indices = torch.topk(all_scores, k=actual_k)

            # Find ground truth rank
            gt_rank = None
            for rank, idx in enumerate(top_k_indices.cpu().tolist()):
                if idx == gt_idx:
                    gt_rank = rank
                    break

            # Compute metrics
            if gt_rank is not None:
                for k in [1, 5, 10]:
                    if gt_rank < k:
                        hr_at_k[k] += 1
                        ndcg_at_k[k] += 1.0 / np.log2(gt_rank + 2)

            total += 1

    metrics = {}
    for k in [1, 5, 10]:
        metrics[f"HR@{k}"] = hr_at_k[k] / max(total, 1)
        metrics[f"NDCG@{k}"] = ndcg_at_k[k] / max(total, 1)
    return metrics


# =============================================================================
# Load Data (Amazon Dataset)
# =============================================================================

def load_amazon_data(data_dir: str) -> Tuple[List[List[int]], List[List[int]], int]:
    """
    Load Amazon dataset sequences.

    Expected files:
        - train_sequences.pkl: Training sequences
        - val_sequences.pkl: Validation sequences
        - num_items.txt: Number of unique items

    Returns:
        train_sequences, val_sequences, num_items
    """
    # Handle dummy data
    if data_dir.lower() == "dummy":
        return create_dummy_sequences()

    train_path = os.path.join(data_dir, "train_sequences.pkl")
    val_path = os.path.join(data_dir, "val_sequences.pkl")
    num_items_path = os.path.join(data_dir, "num_items.txt")

    if not os.path.exists(train_path):
        raise FileNotFoundError(
            f"Training data not found at {train_path}. "
            f"Please run the Amazon dataset preprocessing script first."
        )

    with open(train_path, 'rb') as f:
        train_sequences = pickle.load(f)
    with open(val_path, 'rb') as f:
        val_sequences = pickle.load(f)
    with open(num_items_path, 'r') as f:
        num_items = int(f.read().strip())

    return train_sequences, val_sequences, num_items


# =============================================================================
# Dummy Data for Testing
# =============================================================================

def create_dummy_sequences(
    num_users: int = 500,
    num_items: int = 1000,
    min_seq_len: int = 5,
    max_seq_len: int = 40,
    seed: int = 42,
) -> Tuple[List[List[int]], List[List[int]], int]:
    """
    Create dummy sequential data for testing.

    Generates random user interaction sequences. Items are integers in [0, num_items).
    Splits into train/val (85/15).

    Returns:
        train_sequences, val_sequences (list of item-ID lists), num_items
    """
    np.random.seed(seed)
    all_sequences = []
    for uid in range(num_users):
        n = np.random.randint(min_seq_len, max_seq_len)
        seq = np.random.randint(0, num_items, size=n).tolist()
        all_sequences.append(seq)

    split = int(0.85 * len(all_sequences))
    train_seqs = all_sequences[:split]
    val_seqs = all_sequences[split:]
    return train_seqs, val_seqs, num_items


# =============================================================================
# Data Loading
# =============================================================================

def load_amazon_data(data_dir: str) -> Tuple[List[List[int]], List[List[int]], int]:
    """
    Load Amazon dataset sequences.

    Expected files:
        - train_sequences.pkl: Training sequences
        - val_sequences.pkl: Validation sequences
        - num_items.txt: Number of unique items

    Returns:
        train_sequences, val_sequences, num_items
    """
    # Handle dummy data
    if data_dir.lower() == "dummy":
        return create_dummy_sequences()

    train_path = os.path.join(data_dir, "train_sequences.pkl")
    val_path = os.path.join(data_dir, "val_sequences.pkl")
    num_items_path = os.path.join(data_dir, "num_items.txt")

    if not os.path.exists(train_path):
        raise FileNotFoundError(
            f"Training data not found at {train_path}. "
            f"Please run the Amazon dataset preprocessing script first."
        )

    with open(train_path, 'rb') as f:
        train_sequences = pickle.load(f)
    with open(val_path, 'rb') as f:
        val_sequences = pickle.load(f)
    with open(num_items_path, 'r') as f:
        num_items = int(f.read().strip())

    return train_sequences, val_sequences, num_items


# =============================================================================
# Plotting
# =============================================================================

def plot_metrics(metrics_history: Dict[str, List], output_dir: str):
    """
    Plot training metrics and save to output_dir.
    """
    epochs = metrics_history["epoch"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    # Loss (all epochs)
    axes[0, 0].plot(epochs, metrics_history["train_loss"], label="Train Loss")
    axes[0, 0].plot(epochs, metrics_history["val_loss"], label="Val Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].set_title("Training & Validation Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Perplexity and other detailed metrics are only computed every N epochs.
    # Filter out None values and use their corresponding epoch indices.
    metrics_epochs = [e for e, p in zip(epochs, metrics_history["val_perplexity"]) if p is not None]
    metrics_perplexity = [p for p in metrics_history["val_perplexity"] if p is not None]
    metrics_token_acc = [p for p in metrics_history["val_token_acc"] if p is not None]
    metrics_exact_acc = [p for p in metrics_history["val_exact_acc"] if p is not None]
    metrics_hr10 = [p for p in metrics_history["val_hr_at_10"] if p is not None]
    metrics_ndcg10 = [p for p in metrics_history["val_ndcg_at_10"] if p is not None]

    if metrics_epochs:
        # Perplexity
        axes[0, 1].plot(metrics_epochs, metrics_perplexity, label="Val Perplexity", marker='o')
        axes[0, 1].set_xlabel("Epoch")
        axes[0, 1].set_ylabel("Perplexity")
        axes[0, 1].set_title("Validation Perplexity")
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # Token Accuracy
        axes[0, 2].plot(metrics_epochs, metrics_token_acc, label="Token Acc", marker='o')
        axes[0, 2].set_xlabel("Epoch")
        axes[0, 2].set_ylabel("Accuracy")
        axes[0, 2].set_title("Validation Token Accuracy")
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)

        # Exact Match Accuracy
        axes[1, 0].plot(metrics_epochs, metrics_exact_acc, label="Exact Match", marker='o')
        axes[1, 0].set_xlabel("Epoch")
        axes[1, 0].set_ylabel("Accuracy")
        axes[1, 0].set_title("Validation Exact Match Accuracy")
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # HR@10
        axes[1, 1].plot(metrics_epochs, metrics_hr10, label="HR@10", marker='o')
        axes[1, 1].set_xlabel("Epoch")
        axes[1, 1].set_ylabel("HR@10")
        axes[1, 1].set_title("Validation HR@10")
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        # NDCG@10
        axes[1, 2].plot(metrics_epochs, metrics_ndcg10, label="NDCG@10", marker='o')
        axes[1, 2].set_xlabel("Epoch")
        axes[1, 2].set_ylabel("NDCG@10")
        axes[1, 2].set_title("Validation NDCG@10")
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
    else:
        # No detailed metrics available yet
        for ax in axes.flat[1:]:
            ax.text(0.5, 0.5, "No detailed metrics yet", ha='center', va='center',
                    transform=ax.transAxes, fontsize=10, color='gray')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "training_metrics.png"), dpi=150)
    plt.close()


# =============================================================================
# Main Training Loop
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Train Generative Recommendation Model (TransformerRec)"
    )

    # Data paths
    parser.add_argument("--data_dir", type=str, default="data/amazon_mi",
                        help="Path to data directory")
    parser.add_argument("--rqvae_checkpoint", type=str,
                        default="checkpoints/rqvae/rqvae_best.pt",
                        help="Path to RQ-VAE checkpoint")
    parser.add_argument("--sasrec_checkpoint", type=str, default=None,
                        help="Path to SASRec checkpoint for initialization (optional)")
    parser.add_argument("--output_dir", type=str, default="checkpoints/generative",
                        help="Path to save checkpoints")

    # Model configuration
    parser.add_argument("--num_codebooks", type=int, default=3,
                        help="Number of codebooks")
    parser.add_argument("--codebook_size", type=int, default=256,
                        help="Size of each codebook")
    parser.add_argument("--embed_dim", type=int, default=256,
                        help="Embedding dimension")
    parser.add_argument("--num_layers", type=int, default=4,
                        help="Number of transformer layers")
    parser.add_argument("--num_heads", type=int, default=4,
                        help="Number of attention heads")
    parser.add_argument("--dropout", type=float, default=0.1,
                        help="Dropout rate")

    # Training configuration
    parser.add_argument("--max_seq_len", type=int, default=50,
                        help="Max sequence length")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=0.0005,
                        help="Learning rate")
    parser.add_argument("--num_epochs", type=int, default=50,
                        help="Number of epochs")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Sampling temperature")

    # Other
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")

    args = parser.parse_args()

    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Configuration: {args}")

    # =========================================================================
    # 1. Load data
    # =========================================================================
    print("\n" + "="*60)
    print("Step 1: Loading data...")
    print("="*60)

    train_sequences, val_sequences, num_items = load_amazon_data(args.data_dir)
    print(f"Loaded {len(train_sequences)} training sequences, "
          f"{len(val_sequences)} validation sequences")
    print(f"Number of items: {num_items}")

    # =========================================================================
    # 2. Load semantic IDs from RQ-VAE
    # =========================================================================
    print("\n" + "="*60)
    print("Step 2: Loading semantic IDs from RQ-VAE...")
    print("="*60)

    semantic_ids_path = os.path.join(
        os.path.dirname(args.rqvae_checkpoint), "semantic_ids.npy"
    )
    if not os.path.exists(semantic_ids_path):
        # Try to generate semantic IDs from RQ-VAE checkpoint
        print(f"Semantic IDs not found at {semantic_ids_path}")
        print("Loading RQ-VAE checkpoint and generating semantic IDs...")

        from models.rqvae import RQVAE, SemanticIDGenerator

        checkpoint = torch.load(args.rqvae_checkpoint, map_location="cpu", weights_only=False)

        # Infer RQ-VAE config from checkpoint
        rqvae_state = checkpoint['model_state_dict']
        # Try to infer dimensions from state dict
        item_emb_dim = rqvae_state['encoder.0.weight'].shape[1]
        latent_dim = rqvae_state['encoder.6.weight'].shape[0]
        num_codebooks = args.num_codebooks
        codebook_size = args.codebook_size

        print(f"RQ-VAE config: item_emb_dim={item_emb_dim}, latent_dim={latent_dim}, "
              f"num_codebooks={num_codebooks}, codebook_size={codebook_size}")

        # Initialize RQ-VAE with same config
        generator = SemanticIDGenerator(
            item_emb_dim=item_emb_dim,
            latent_dim=latent_dim,
            num_codebooks=num_codebooks,
            codebook_size=codebook_size,
        )
        generator.load_state_dict(rqvae_state)
        generator = generator.to(device)
        generator.eval()

        # Load item embeddings (needed to generate semantic IDs)
        # Try to load from the RQ-VAE checkpoint or from data
        item_embeddings_path = os.path.join(args.data_dir, "item_embeddings.npy")
        if os.path.exists(item_embeddings_path):
            item_embeddings = np.load(item_embeddings_path)
            print(f"Loaded item embeddings from {item_embeddings_path}")
        else:
            # Generate random embeddings as fallback (for testing)
            print("Item embeddings not found. Using random embeddings for testing.")
            item_embeddings = np.random.randn(num_items, item_emb_dim)

        # Generate semantic IDs
        item_embeddings_tensor = torch.tensor(item_embeddings, dtype=torch.float32).to(device)
        with torch.no_grad():
            semantic_ids = generator.encode(item_embeddings_tensor).cpu().numpy()

        # Save semantic IDs
        np.save(semantic_ids_path, semantic_ids)
        print(f"Saved semantic IDs to {semantic_ids_path}")
    else:
        semantic_ids = np.load(semantic_ids_path)
        print(f"Loaded semantic IDs from {semantic_ids_path}")

    print(f"Semantic IDs shape: {semantic_ids.shape}")

    # Validate semantic IDs shape matches expected
    if semantic_ids.shape[1] != args.num_codebooks:
        print(f"Warning: semantic_ids shape {semantic_ids.shape} doesn't match "
              f"num_codebooks={args.num_codebooks}. Adjusting...")
        args.num_codebooks = semantic_ids.shape[1]

    # =========================================================================
    # 3. Build trie from all semantic IDs
    # =========================================================================
    print("\n" + "="*60)
    print("Step 3: Building trie from semantic IDs...")
    print("="*60)

    trie = build_trie_from_all_semantic_ids(semantic_ids)
    print(f"Built trie with {len(trie)} items")

    # Save trie to output directory
    trie_path = os.path.join(args.output_dir, "trie.pkl")
    with open(trie_path, 'wb') as f:
        pickle.dump(trie, f)
    print(f"Saved trie to {trie_path}")

    # =========================================================================
    # 4. Create datasets and data loaders
    # =========================================================================
    print("\n" + "="*60)
    print("Step 4: Creating datasets...")
    print("="*60)

    train_dataset = SemanticIDSequenceDataset(
        sequences=train_sequences,
        semantic_ids=semantic_ids,
        max_seq_len=args.max_seq_len,
        num_codebooks=args.num_codebooks,
        mode="session",  # Session-level training
    )
    val_dataset = SemanticIDSequenceDataset(
        sequences=val_sequences,
        semantic_ids=semantic_ids,
        max_seq_len=args.max_seq_len,
        num_codebooks=args.num_codebooks,
        mode="session",
    )

    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Val dataset size: {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_session_batch,
        num_workers=0,
        pin_memory=True if device.type == "cuda" else False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_session_batch,
        num_workers=0,
        pin_memory=True if device.type == "cuda" else False,
    )

    # =========================================================================
    # 5. Initialize model
    # =========================================================================
    print("\n" + "="*60)
    print("Step 5: Initializing TransformerRec model...")
    print("="*60)

    model = TransformerRec(
        num_codebooks=args.num_codebooks,
        codebook_size=args.codebook_size,
        embed_dim=args.embed_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        max_seq_len=args.max_seq_len + 1,  # +1 for BOS token
        embedding_combination="sum",
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    print(f"Model architecture:\n{model}")

    # Optionally initialize from SASRec checkpoint
    if args.sasrec_checkpoint is not None and os.path.exists(args.sasrec_checkpoint):
        print(f"Loading SASRec checkpoint from {args.sasrec_checkpoint}")
        sasrec_checkpoint = torch.load(args.sasrec_checkpoint, map_location=device, weights_only=False)
        # TODO: Map SASRec weights to TransformerRec if compatible
        print("SASRec initialization not yet implemented (architecture mismatch).")

    # =========================================================================
    # 6. Optimizer and scheduler
    # =========================================================================
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.01,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.num_epochs,
        eta_min=args.lr * 0.01,
    )

    # =========================================================================
    # 7. Training loop
    # =========================================================================
    print("\n" + "="*60)
    print("Step 6: Starting training...")
    print("="*60)

    best_val_loss = float('inf')
    best_epoch = -1

    # Metrics history for plotting
    metrics_history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "val_perplexity": [],
        "val_token_acc": [],
        "val_exact_acc": [],
        "val_hr_at_10": [],
        "val_ndcg_at_10": [],
    }

    for epoch in range(1, args.num_epochs + 1):
        # ---- Training ----
        model.train()
        train_losses = []

        for batch_idx, batch in enumerate(train_loader):
            input_seq = batch["input_seq"].to(device)  # (B, L, K)
            target_seq = batch["target_seq"].to(device)  # (B, L, K)

            optimizer.zero_grad()

            # Compute loss
            loss = model.compute_loss(input_seq, mask=None)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_losses.append(loss.item())

            if (batch_idx + 1) % 50 == 0:
                print(f"  Epoch {epoch}, Batch {batch_idx+1}/{len(train_loader)}, "
                      f"Loss: {loss.item():.4f}")

        avg_train_loss = np.mean(train_losses)

        # ---- Validation ----
        model.eval()
        val_losses = []

        with torch.no_grad():
            for batch in val_loader:
                input_seq = batch["input_seq"].to(device)
                target_seq = batch["target_seq"].to(device)

                loss = model.compute_loss(input_seq, mask=None)
                val_losses.append(loss.item())

        avg_val_loss = np.mean(val_losses)

        # ---- Metrics (every 5 epochs for expensive ones) ----
        # Store basic metrics every epoch
        metrics_history["epoch"].append(epoch)
        metrics_history["train_loss"].append(avg_train_loss)
        metrics_history["val_loss"].append(avg_val_loss)

        # Compute perplexity and token accuracy every 5 epochs (expensive)
        if epoch % 5 == 0 or epoch == 1:
            val_perplexity = compute_perplexity(model, val_loader, device)
            val_token_acc, val_exact_acc = compute_token_accuracy(model, val_loader, device)
            generate_metrics = generate_and_evaluate(
                model, val_loader, trie, device, top_k=10, chunk_size=1000
            )
            metrics_history["val_perplexity"].append(val_perplexity)
            metrics_history["val_token_acc"].append(val_token_acc)
            metrics_history["val_exact_acc"].append(val_exact_acc)
            metrics_history["val_hr_at_10"].append(generate_metrics.get("HR@10", 0.0))
            metrics_history["val_ndcg_at_10"].append(generate_metrics.get("NDCG@10", 0.0))

            print(f"\n{'='*60}")
            print(f"Epoch {epoch}/{args.num_epochs}")
            print(f"{'='*60}")
            print(f"  Train Loss:       {avg_train_loss:.4f}")
            print(f"  Val Loss:         {avg_val_loss:.4f}")
            print(f"  Val Perplexity:   {val_perplexity:.4f}")
            print(f"  Val Token Acc:    {val_token_acc:.4f}")
            print(f"  Val Exact Acc:    {val_exact_acc:.4f}")
            print(f"  Val HR@10:        {generate_metrics.get('HR@10', 0):.4f}")
            print(f"  Val NDCG@10:      {generate_metrics.get('NDCG@10', 0):.4f}")

            # Save checkpoint (model + optimizer state + trie for inference)
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'trie_state': trie,  # Trie for constrained generation during inference
                'metrics': {
                    'train_loss': avg_train_loss,
                    'val_loss': avg_val_loss,
                    'val_perplexity': val_perplexity,
                    'val_token_acc': val_token_acc,
                    'val_exact_acc': val_exact_acc,
                },
            }

            # Save epoch checkpoint
            epoch_ckpt_path = os.path.join(args.output_dir, f"generative_epoch_{epoch}.pt")
            torch.save(checkpoint, epoch_ckpt_path)
            print(f"  Saved epoch checkpoint to {epoch_ckpt_path}")

            # Save best checkpoint
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_epoch = epoch
                best_ckpt_path = os.path.join(args.output_dir, "generative_best.pt")
                torch.save(checkpoint, best_ckpt_path)
                print(f"  *** New best model! Saved to {best_ckpt_path} ***")
        else:
            # Append None to detailed metrics (not computed this epoch)
            metrics_history["val_perplexity"].append(None)
            metrics_history["val_token_acc"].append(None)
            metrics_history["val_exact_acc"].append(None)
            metrics_history["val_hr_at_10"].append(None)
            metrics_history["val_ndcg_at_10"].append(None)
            # Just print progress
            print(f"Epoch {epoch:3d}/{args.num_epochs} | "
                  f"Train: {avg_train_loss:.4f} | Val: {avg_val_loss:.4f}")

        # Update learning rate
        scheduler.step()

    # =========================================================================
    # 8. Plot and save final results
    # =========================================================================
    print("\n" + "="*60)
    print("Training complete!")
    print("="*60)
    print(f"Best model at epoch {best_epoch} with val_loss={best_val_loss:.4f}")

    # Plot metrics
    plot_metrics(metrics_history, args.output_dir)
    print(f"Saved training plots to {args.output_dir}/training_metrics.png")

    # Save metrics history
    metrics_path = os.path.join(args.output_dir, "metrics_history.json")
    with open(metrics_path, 'w') as f:
        json.dump(metrics_history, f, indent=2)
    print(f"Saved metrics history to {metrics_path}")

    # Load best model and run final evaluation
    print("\nLoading best model for final evaluation...")
    best_ckpt_path = os.path.join(args.output_dir, "generative_best.pt")
    best_checkpoint = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_checkpoint['model_state_dict'])
    model = model.to(device)

    # Final metrics
    final_perplexity = compute_perplexity(model, val_loader, device)
    final_token_acc, final_exact_acc = compute_token_accuracy(model, val_loader, device)

    print(f"\nFinal Evaluation (best model):")
    print(f"  Perplexity:    {final_perplexity:.4f}")
    print(f"  Token Acc:     {final_token_acc:.4f}")
    print(f"  Exact Match:   {final_exact_acc:.4f}")

    # Save final metrics
    final_metrics = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "final_perplexity": final_perplexity,
        "final_token_acc": final_token_acc,
        "final_exact_acc": final_exact_acc,
    }
    final_metrics_path = os.path.join(args.output_dir, "final_metrics.json")
    with open(final_metrics_path, 'w') as f:
        json.dump(final_metrics, f, indent=2)
    print(f"Saved final metrics to {final_metrics_path}")


if __name__ == "__main__":
    main()
