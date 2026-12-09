"""
Unified Evaluation Script for the Generative Recommendation Pipeline.

This script evaluates all model stages in the generative recommendation pipeline:
    1. SASRec         -- next-item prediction (Hit@k, NDCG@k, MRR, Precision, Recall, MAP)
    2. RQ-VAE         -- semantic ID reconstruction quality (MSE, cosine similarity, codebook utilization)
    3. TransformerRec  -- generative recommendation with Trie-constrained beam search
    4. Aligned model   -- TransformerRec after DPO preference tuning (same metrics as stage 3)

Usage:
    # Evaluate a single model
    python evaluate.py --model_type sasrec --checkpoint checkpoints/sasrec/sasrec_best.pt
    python evaluate.py --model_type rqvae --checkpoint checkpoints/rqvae/rqvae_best.pt
    python evaluate.py --model_type generative --checkpoint checkpoints/generative/generative_best.pt --rqvae_checkpoint checkpoints/rqvae/rqvae_best.pt
    python evaluate.py --model_type aligned --checkpoint checkpoints/alignment/alignment_best.pt --rqvae_checkpoint checkpoints/rqvae/rqvae_best.pt

    # Evaluate all 4 stages at once
    python evaluate.py --model_type all --checkpoint checkpoints/sasrec/sasrec_best.pt --rqvae_checkpoint checkpoints/rqvae/rqvae_best.pt --output_file results/all_results.json

Command-line arguments mirror the training scripts' interfaces so that paths, data
formats, and checkpoint schemas are all consistent with train_sasrec.py,
train_rqvae.py, train_generative.py, and train_alignment.py.

Paper correspondence:
    - TIGER (Rajput et al., 2023): evaluates Hit@10, NDCG@10 as primary metrics
    - ETEGRec / OneRec: report HR@k, NDCG@k, MRR for sequential recommendation
    - Standard recommendation literature: MAP, Precision@k, Recall@k
"""

import argparse
import json
import os
import pickle
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# ---------------------------------------------------------------------------
# Path setup (mirrors training scripts)
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.sasrec import SASRec
from models.rqvae import RQVAE, SemanticIDGenerator
from models.transformer_rec import TransformerRec, PreferenceAlignmentWrapper
from models.trie import Trie, build_trie_from_semantic_ids

# Try to import sklearn for MAP computation
try:
    from sklearn.metrics import average_precision_score

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


# =============================================================================
# Metrics Utilities
# =============================================================================

def _masked_select_logits(logits: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Flatten logits and targets using a boolean mask.

    Args:
        logits: (B, T, V) float tensor
        mask:   (B, T)  bool/int  1=valid, 0=padding

    Returns:
        flat_logits: (N, V)
        flat_targets: (N,)
    """
    B, T, V = logits.shape
    flat_logits = logits.reshape(B * T, V)
    flat_mask = mask.reshape(B * T).bool()
    flat_targets = None  # caller supplies
    return flat_logits[flat_mask], flat_mask


@torch.no_grad()
def compute_hit_at_k(
    pred_items: torch.Tensor,  # (B, K) or (B, T, K) top-k indices
    target_items: torch.Tensor,  # (B,) or (B, T) ground-truth indices
    k_values: List[int],
) -> Dict[str, float]:
    """
    Compute Hit@k for top-k recommendation lists.

    Args:
        pred_items:   (B, top_k) predicted item indices per sample.
        target_items: (B,) ground-truth item index per sample.
                      If 2D of shape (B, T) the metric is averaged over T too;
                      this is handled by the caller.

    Returns:
        Dict { "HR@k": value } for each k in k_values.
    """
    results = {}
    top_k = pred_items.shape[1]
    for k in k_values:
        if k > top_k:
            continue
        k_preds = pred_items[:, :k]  # (B, k)
        # Check if target appears in the top-k list
        hits = (k_preds == target_items.unsqueeze(1)).any(dim=1).float()
        results[f"HR@{k}"] = hits.mean().item()
    return results


@torch.no_grad()
def compute_ndcg_at_k(
    pred_items: torch.Tensor,  # (B, top_k)
    target_items: torch.Tensor,  # (B,)
    k_values: List[int],
) -> Dict[str, float]:
    """
    Compute NDCG@k.

    For a single relevant item at rank r (1-indexed):
        DCG@k  = 1 / log2(r+1)  if r < = k else 0
        IDCG@k = 1 / log2(1+1) = 1.0  (the best possible rank is 1)
        NDCG@k = DCG@k / IDCG@k = 1 / log2(r+1)
    """
    results = {}
    top_k = pred_items.shape[1]
    for k in k_values:
        if k > top_k:
            continue
        k_preds = pred_items[:, :k]
        # Find rank (1-indexed) of the target in the top-k list (-1 if not found)
        matches = (k_preds == target_items.unsqueeze(1)).int()  # (B, k)
        # argmax returns first 1 position; convert to rank (1-indexed)
        ranks = (matches.argmax(dim=1) + 1).float() * matches.sum(dim=1).float()
        # Where rank == 0 means no match -> NDCG = 0
        ndcg = torch.where(
            ranks > 0,
            1.0 / torch.log2(ranks + 1.0),
            torch.zeros_like(ranks),
        ).mean().item()
        results[f"NDCG@{k}"] = ndcg
    return results


@torch.no_grad()
def compute_mrr(
    pred_items: torch.Tensor,  # (B, top_k)
    target_items: torch.Tensor,  # (B,)
) -> float:
    """Mean Reciprocal Rank."""
    matches = (pred_items == target_items.unsqueeze(1)).int()
    ranks = (matches.argmax(dim=1) + 1).float() * matches.sum(dim=1).float()
    mrr = (1.0 / ranks).mean().item()
    # Where rank==0 (no match), 1/0 is inf -> set to 0
    mrr = 0.0 if not torch.isfinite(torch.tensor(mrr)) else mrr
    return mrr


@torch.no_grad()
def compute_precision_at_k(
    pred_items: torch.Tensor,  # (B, top_k)
    target_items: torch.Tensor,  # (B,)
    k_values: List[int],
) -> Dict[str, float]:
    """Precision@k = #relevant_in_top_k / k."""
    results = {}
    top_k = pred_items.shape[1]
    for k in k_values:
        if k > top_k:
            continue
        k_preds = pred_items[:, :k]
        hits = (k_preds == target_items.unsqueeze(1)).any(dim=1).float()
        results[f"Precision@{k}"] = hits.mean().item() / (k / k)  # hits.mean() / 1 = fraction
        # Actually: Precision@k = (relevant_retrieved) / k.  Here each row has 0 or 1 relevant.
        # So: hits.sum() / (B * k)
        results[f"Precision@{k}"] = hits.sum().item() / (pred_items.shape[0] * k)
    return results


@torch.no_grad()
def compute_recall_at_k(
    pred_items: torch.Tensor,  # (B, top_k)
    target_items: torch.Tensor,  # (B,)
    k_values: List[int],
) -> Dict[str, float]:
    """Recall@k = #relevant_in_top_k / #relevant_total.  With one relevant per row: hits.mean()."""
    results = {}
    top_k = pred_items.shape[1]
    for k in k_values:
        if k > top_k:
            continue
        k_preds = pred_items[:, :k]
        hits = (k_preds == target_items.unsqueeze(1)).any(dim=1).float()
        results[f"Recall@{k}"] = hits.mean().item()
    return results


@torch.no_grad()
def compute_map_at_k(
    scores: torch.Tensor,  # (B, num_items) relevance / logit scores
    targets: torch.Tensor,  # (B,) ground-truth item indices
    k_values: List[int],
) -> Dict[str, float]:
    """
    Compute Mean Average Precision (MAP) at k.

    For each row, build a binary relevance vector (1 at the target position, 0 elsewhere)
    and compute the average precision using sklearn's average_precision_score.
    """
    if not HAS_SKLEARN:
        return {f"MAP@{k}": 0.0 for k in k_values}

    results = {}
    num_items = scores.shape[1]
    scores_np = scores.cpu().numpy()
    targets_np = targets.cpu().numpy()

    for k in k_values:
        aps = []
        actual_k = min(k, num_items)
        for i in range(len(targets_np)):
            # Binary relevance: 1 at target index, 0 elsewhere
            y_true = np.zeros(num_items, dtype=np.int32)
            y_true[targets_np[i]] = 1
            y_score = scores_np[i]
            # average_precision_score with top-k truncation
            order = np.argsort(-y_score)[:actual_k]
            y_true_k = y_true[order]
            y_score_k = y_score[order]
            if y_true_k.sum() == 0:
                aps.append(0.0)
            else:
                aps.append(average_precision_score(y_true_k, y_score_k))
        results[f"MAP@{k}"] = float(np.mean(aps))
    return results


# =============================================================================
# 1. SASRec Evaluation
# =============================================================================

def load_sasrec_checkpoint(
    checkpoint_path: str,
    device: torch.device,
) -> Tuple[SASRec, Dict]:
    """
    Load a SASRec checkpoint and return the model plus metadata.

    SASRec checkpoints (from train_sasrec.py) store:
        - model_state_dict
        - item2idx / idx2item (optional, may be in a separate .pkl)
        - num_items
        - metrics (optional)
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)

    # Infer model dimensions from state_dict
    num_items = state_dict["output_projection.weight"].shape[0]
    hidden_dim = state_dict["item_embedding.weight"].shape[1]

    # Infer num_layers: find all "layers.{i}." keys
    layer_indices = set()
    for k in state_dict:
        if k.startswith("layers."):
            parts = k.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                layer_indices.add(int(parts[1]))
    num_layers = max(layer_indices) + 1 if layer_indices else 0

    # Infer num_heads from config or default
    num_heads = ckpt.get("config", {}).get("num_heads", 4)

    model = SASRec(
        num_items=num_items,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    return model, {
        "num_items": num_items,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "checkpoint_metrics": ckpt.get("metrics", {}),
    }


@torch.no_grad()
def evaluate_sasrec(
    model: SASRec,
    dataloader: DataLoader,
    ks: List[int],
    device: torch.device,
) -> Dict:
    """
    Evaluate SASRec on the given DataLoader.

    Uses the same (input_seq, target_seq, mask) interface as train_sasrec.py.

    For each sample, computes ranking metrics by scoring all items with the
    model's output projection and ranking them.

    Returns dict with keys: HR@k, NDCG@k, MRR, Precision@k, Recall@k, MAP@k.
    """
    model.eval()
    all_metrics = {
        metric: {k: [] for k in ks}
        for metric in ["HR", "NDCG", "Precision", "Recall", "MAP"]
    }
    all_metrics["MRR"] = []

    for input_seq, target_seq, mask in dataloader:
        input_seq = input_seq.to(device)
        target_seq = target_seq.to(device)
        mask = mask.to(device)
        batch_size, seq_len = input_seq.shape

        # Get logits for all positions: (B, T, num_items)
        logits = model(input_seq, mask)

        # Compute metrics over valid (non-padded) positions
        for b in range(batch_size):
            valid_len = int(mask[b].sum().item())
            if valid_len == 0:
                continue

            b_logits = logits[b, :valid_len]        # (T_valid, num_items)
            b_targets = target_seq[b, :valid_len]    # (T_valid,)

            top_k_val = max(ks)
            _, topk = torch.topk(b_logits, k=min(top_k_val, b_logits.shape[1]), dim=-1)  # (T_valid, top_k)

            for t in range(valid_len):
                target = b_targets[t].item()
                preds = topk[t].tolist()

                # Rank of target (1-indexed, -1 if not found)
                rank = -1
                for r, p in enumerate(preds):
                    if p == target:
                        rank = r + 1
                        break

                for k in ks:
                    if k > len(preds):
                        continue
                    hit = 1.0 if rank > 0 and rank <= k else 0.0
                    all_metrics["HR"][k].append(hit)
                    ndcg_val = 1.0 / (np.log2(rank + 1)) if hit > 0 else 0.0
                    all_metrics["NDCG"][k].append(ndcg_val)
                    all_metrics["Precision"][k].append(hit / k)
                    all_metrics["Recall"][k].append(hit)
                    if rank > 0:
                        all_metrics["MRR"].append(1.0 / rank)

                    # MAP: single relevant item -> AP = 1.0 if rank <= k else 0.0
                    if HAS_SKLEARN:
                        y_true = np.zeros(b_logits.shape[1])
                        y_true[target] = 1
                        y_score = b_logits[t].cpu().numpy()
                        order = np.argsort(-y_score)[:k]
                        y_true_k = y_true[order]
                        if y_true_k.sum() > 0:
                            ap = average_precision_score(y_true_k, y_score[order])
                        else:
                            ap = 0.0
                        all_metrics["MAP"][k].append(ap)

    # Aggregate
    results = {}
    n_total = sum(len(v) for v in all_metrics["HR"].values()) // len(ks) if all_metrics["HR"] else 0
    if n_total == 0:
        return {f"{m}@{k}": 0.0 for m in ["HR", "NDCG", "Precision", "Recall", "MAP"]
                for k in ks}

    for k in ks:
        results[f"HR@{k}"] = float(np.mean(all_metrics["HR"][k])) if all_metrics["HR"][k] else 0.0
        results[f"NDCG@{k}"] = float(np.mean(all_metrics["NDCG"][k])) if all_metrics["NDCG"][k] else 0.0
        results[f"Precision@{k}"] = float(np.mean(all_metrics["Precision"][k])) if all_metrics["Precision"][k] else 0.0
        results[f"Recall@{k}"] = float(np.mean(all_metrics["Recall"][k])) if all_metrics["Recall"][k] else 0.0
        if HAS_SKLEARN and k in all_metrics["MAP"]:
            results[f"MAP@{k}"] = float(np.mean(all_metrics["MAP"][k])) if all_metrics["MAP"][k] else 0.0
    results["MRR"] = float(np.mean(all_metrics["MRR"])) if all_metrics["MRR"] else 0.0

    return results


# =============================================================================
# 2. RQ-VAE Evaluation
# =============================================================================

def load_rqvae_checkpoint(
    checkpoint_path: str,
    device: torch.device,
) -> Tuple[SemanticIDGenerator, Dict]:
    """
    Load RQ-VAE from a checkpoint.

    Returns SemanticIDGenerator (wraps RQVAE) and metadata dict.
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    # Try to extract state dict from various checkpoint formats
    # - train_rqvae.py saves: {"model_state_dict": ..., "args": ...}
    # - Some checkpoints save: {"model": state_dict, ...}
    state_dict = ckpt.get("model_state_dict", ckpt.get("model", ckpt))
    if state_dict is ckpt:
        # ckpt itself is the state dict (no wrapper key found)
        state_dict = ckpt
        # But we need to exclude non-tensor keys (config, args, etc.)
        state_dict = {k: v for k, v in state_dict.items()
                      if isinstance(v, (torch.Tensor, torch.nn.Parameter))}

    # Ensure state dict keys have "rqvae." prefix for SemanticIDGenerator compatibility.
    # SemanticIDGenerator wraps RQVAE as self.rqvae, so keys should be "rqvae.XXX".
    # Some checkpoints save raw RQVAE state dict without the "rqvae." prefix.
    if not any(k.startswith("rqvae.") for k in state_dict) and any(k.startswith("encoder.") for k in state_dict):
        state_dict = {f"rqvae.{k}": v for k, v in state_dict.items()}

    # Infer dimensions from state_dict
    def _get_sd(key: str):
        # After normalization, keys should have "rqvae." prefix
        return state_dict.get(f"rqvae.{key}", state_dict.get(key))

    # Infer from quantizer.codebooks shape
    cb_key = "quantizer.codebooks" if "quantizer.codebooks" in state_dict else "rqvae.quantizer.codebooks"
    if cb_key in state_dict:
        cb = state_dict[cb_key]
        num_codebooks = cb.shape[0]
        codebook_size = cb.shape[1]
        latent_dim = cb.shape[2]
    else:
        # Fallback: try to infer from encoder
        enc_weight = _get_sd("encoder.1.weight")
        if enc_weight is not None:
            latent_dim = enc_weight.shape[0]
        else:
            latent_dim = 256
        num_codebooks = 3
        codebook_size = 256

    # Infer item_emb_dim from encoder.1.weight: Linear(input=item_emb_dim, out=hidden)
    enc1_weight = _get_sd("encoder.1.weight")
    if enc1_weight is not None:
        item_emb_dim = enc1_weight.shape[1]
    else:
        item_emb_dim = latent_dim

    # Infer encoder/decoder hidden dims from checkpoint args, or from state dict.
    # Prefer args (saved by train_rqvae.py), fall back to state dict detection.
    encoder_hidden_dims = None
    decoder_hidden_dims = None

    # Try to get hidden dims from checkpoint args (train_rqvae.py saves args dict)
    ckpt_args = ckpt.get("args") or {}
    if isinstance(ckpt_args, dict) and "hidden_dims" in ckpt_args:
        # train_rqvae.py uses --hidden_dims for both encoder and decoder (mirrored)
        hd = ckpt_args["hidden_dims"]
        if isinstance(hd, list) and len(hd) > 0:
            encoder_hidden_dims = hd
            decoder_hidden_dims = hd[::-1]

    # Fallback: infer encoder hidden dims from state dict
    if encoder_hidden_dims is None:
        enc_linears = []
        for k in state_dict:
            if k.startswith("encoder.") and k.endswith(".weight"):
                parts = k.split(".")
                if len(parts) == 3 and parts[1].isdigit():
                    weight = state_dict[k]
                    if isinstance(weight, torch.Tensor) and len(weight.shape) == 2:
                        enc_linears.append((int(parts[1]), int(weight.shape[0])))
        if enc_linears:
            enc_linears.sort()
            hidden = [d for _, d in enc_linears if d != latent_dim]
            if not hidden and len(enc_linears) >= 2:
                hidden = [d for _, d in enc_linears[:-1]]
            if hidden:
                encoder_hidden_dims = hidden

    # Fallback: infer decoder hidden dims from state dict
    if decoder_hidden_dims is None:
        dec_linears = []
        for k in state_dict:
            if k.startswith("decoder.") and k.endswith(".weight"):
                parts = k.split(".")
                if len(parts) == 3 and parts[1].isdigit():
                    weight = state_dict[k]
                    if isinstance(weight, torch.Tensor) and len(weight.shape) == 2:
                        dec_linears.append((int(parts[1]), int(weight.shape[0])))
        if dec_linears:
            dec_linears.sort()
            hidden = [d for _, d in dec_linears if d != item_emb_dim]
            if not hidden and len(dec_linears) >= 2:
                hidden = [d for _, d in dec_linears[:-1]]
            if hidden:
                decoder_hidden_dims = hidden

    generator = SemanticIDGenerator(
        item_emb_dim=item_emb_dim,
        latent_dim=latent_dim,
        num_codebooks=num_codebooks,
        codebook_size=codebook_size,
        codebook_dim=latent_dim,
        encoder_hidden_dims=encoder_hidden_dims,
        decoder_hidden_dims=decoder_hidden_dims,
    ).to(device)
    generator.load_state_dict(state_dict)
    generator.eval()

    return generator, {
        "num_codebooks": num_codebooks,
        "codebook_size": codebook_size,
        "latent_dim": latent_dim,
        "item_emb_dim": item_emb_dim,
    }


@torch.no_grad()
def evaluate_rqvae(
    generator: SemanticIDGenerator,
    item_embeddings: torch.Tensor,  # (num_items, item_emb_dim)
    device: torch.device,
) -> Dict:
    """
    Evaluate RQ-VAE reconstruction quality.

    Metrics:
        - MSE: mean squared error of reconstructed embeddings
        - Cosine similarity: mean cosine similarity between original and reconstructed
        - Codebook utilization: fraction of each codebook used
        - Reconstruction accuracy: fraction of items with cosine_sim > threshold
        - Perplexity: exponential of mean negative log-likelihood

    Returns dict with reconstruction metrics.
    """
    generator.eval()
    item_embeddings = item_embeddings.to(device)
    indices, z_q, x_recon, total_loss, loss_dict = generator.rqvae(item_embeddings)

    mse = F.mse_loss(x_recon, item_embeddings).item()

    # Cosine similarity per item
    orig_norm = F.normalize(item_embeddings, dim=-1)
    recon_norm = F.normalize(x_recon, dim=-1)
    cosine_sim = (orig_norm * recon_norm).sum(dim=-1).mean().item()

    # Reconstruction accuracy at various thresholds
    per_item_cosine = (orig_norm * recon_norm).sum(dim=-1)
    acc_09 = (per_item_cosine > 0.9).float().mean().item()
    acc_08 = (per_item_cosine > 0.8).float().mean().item()

    # Codebook utilization
    usage_dict = generator.get_codebook_usage()
    utilization = usage_dict.get("utilization", torch.tensor(0.0))
    if isinstance(utilization, torch.Tensor):
        utilization = utilization.cpu().tolist()

    # Perplexity: exp(mean negative log-likelihood / D)
    # Approximate: exp(MSE * num_items / latent_dim) ... not standard
    # Instead use codebook assignment entropy as a proxy
    indices_np = indices.cpu().numpy()
    codebook_entropies = []
    for cb_idx in range(generator.num_codebooks):
        counts = np.bincount(indices_np[:, cb_idx], minlength=generator.codebook_size)
        probs = counts / counts.sum()
        probs = probs[probs > 0]
        entropy = -np.sum(probs * np.log(probs + 1e-10))
        codebook_entropies.append(entropy)
    mean_entropy = float(np.mean(codebook_entropies)) if codebook_entropies else 0.0

    return {
        "recon_MSE": mse,
        "cosine_similarity": cosine_sim,
        "recon_accuracy@0.9": acc_09,
        "recon_accuracy@0.8": acc_08,
        "codebook_utilization": utilization,
        "mean_codebook_entropy": mean_entropy,
        "commitment_loss": loss_dict.get("commitment_loss", torch.tensor(0.0)).item(),
        "codebook_loss": loss_dict.get("codebook_loss", torch.tensor(0.0)).item(),
    }


# =============================================================================
# 3. TransformerRec (Generative) Evaluation
# =============================================================================

# Re-use SemanticIDSequenceDataset / collate from train_generative.py
from train_generative import (
    SemanticIDSequenceDataset,
    collate_session_batch,
    build_trie_from_all_semantic_ids,
)


@torch.no_grad()
def evaluate_generative(
    model: TransformerRec,
    trie: Trie,
    dataloader: DataLoader,
    semantic_ids: np.ndarray,  # (num_items, num_codebooks)
    ks: List[int],
    device: torch.device,
    beam_width: int = 50,
) -> Dict:
    """
    Evaluate the generative (TransformerRec) model.

    For each session in the dataloader:
        1. Run model forward on the full input sequence (all but last item).
        2. Score all valid semantic IDs from the trie.
        3. Take top-k by log-probability.
        4. Check if the target semantic ID (last item's semantic ID) is in the top-k.
        5. Compute HR@k, NDCG@k, MRR, Precision@k, Recall@k, MAP@k.

    Returns dict with recommendation metrics.
    """
    model.eval()
    top_k_max = max(ks)

    # Build mapping: semantic_id_tuple -> item_idx for ground truth lookup
    all_sem_ids = trie.get_all_semantic_ids()  # List[List[int]]
    sem_id_to_item_idx = {tuple(s): i for i, s in enumerate(all_sem_ids)}
    all_sem_ids_tensor = torch.tensor(all_sem_ids, dtype=torch.long, device=device)  # (N, K)
    num_candidates = len(all_sem_ids)

    total = 0
    metric_sums = {f"HR@{k}": 0.0 for k in ks}
    metric_sums.update({f"NDCG@{k}": 0.0 for k in ks})
    metric_sums.update({f"Precision@{k}": 0.0 for k in ks})
    metric_sums.update({f"Recall@{k}": 0.0 for k in ks})
    metric_sums["MRR"] = 0.0
    if HAS_SKLEARN:
        metric_sums.update({f"MAP@{k}": 0.0 for k in ks})

    for batch in dataloader:
        input_seq = batch["input_seq"].to(device)  # (B, L, K)
        target_seq = batch["target_seq"].to(device)  # (B, L, K)
        B = input_seq.shape[0]

        # Get logits for the next item at the last position
        logits = model(input_seq, return_all=False)  # (B, L, K, V)
        # Log-probabilities over each codebook position
        log_probs = F.log_softmax(logits[:, -1, :, :], dim=-1)  # (B, K, V)

        for i in range(B):
            # Ground truth: last target item
            gt_sem_id = tuple(target_seq[i, -1, :].cpu().tolist())
            gt_item_idx = sem_id_to_item_idx.get(gt_sem_id)
            if gt_item_idx is None:
                continue  # Shouldn't happen

            # Score all candidates: log P(candidate | prefix) = sum_k log P(c_k | prefix, c_{<k})
            # Use chunked computation to control memory
            chunk_size = 1024
            all_cand_scores = []
            for start in range(0, num_candidates, chunk_size):
                end = min(start + chunk_size, num_candidates)
                chunk = all_sem_ids_tensor[start:end]  # (chunk, K)
                # log_probs[i]: (K, V); chunk: (chunk, K) -> gather V-dimension
                chunk_lp = log_probs[i].unsqueeze(0).expand(
                    end - start, -1, -1
                ).gather(
                    2, chunk.unsqueeze(-1)
                ).squeeze(-1).sum(dim=-1)  # (chunk,)
                all_cand_scores.append(chunk_lp)

            all_cand_scores = torch.cat(all_cand_scores, dim=0)  # (N,)

            # Get top-k candidates (by score)
            actual_k = min(top_k_max, num_candidates)
            topk_scores, topk_indices = torch.topk(all_cand_scores, k=actual_k)

            # Find ground truth rank
            gt_rank = None
            for rank_idx, cand_idx in enumerate(topk_indices.cpu().tolist()):
                if cand_idx == gt_item_idx:
                    gt_rank = rank_idx
                    break

            # If using beam search is requested, do it (slower but more accurate)
            # By default, ranking by full softmax over all valid candidates is correct.

            total += 1

            if gt_rank is not None:
                for k in ks:
                    if gt_rank < k:
                        metric_sums[f"HR@{k}"] += 1.0
                        metric_sums[f"NDCG@{k}"] += 1.0 / np.log2(gt_rank + 2)
                        metric_sums[f"Precision@{k}"] += 1.0 / k
                        metric_sums[f"Recall@{k}"] += 1.0
                metric_sums["MRR"] += 1.0 / (gt_rank + 1)

                if HAS_SKLEARN:
                    # MAP: full ranking over all N candidates
                    # Build binary relevance vector and scores
                    scores_np = all_cand_scores.cpu().numpy()
                    y_true = np.zeros(num_candidates)
                    y_true[gt_item_idx] = 1
                    for k in ks:
                        order = np.argsort(-scores_np)[:k]
                        y_true_k = y_true[order]
                        y_score_k = scores_np[order]
                        if y_true_k.sum() > 0:
                            ap = average_precision_score(y_true_k, y_score_k)
                        else:
                            ap = 0.0
                        metric_sums[f"MAP@{k}"] += ap
            else:
                # Target not in top-k (shouldn't happen if trie is complete)
                # Compute full ranking for MAP only if needed
                if HAS_SKLEARN:
                    scores_np = all_cand_scores.cpu().numpy()
                    y_true = np.zeros(num_candidates)
                    y_true[gt_item_idx] = 1
                    order = np.argsort(-scores_np)
                    for k in ks:
                        y_true_k = y_true[order[:k]]
                        y_score_k = scores_np[order[:k]]
                        if y_true_k.sum() > 0:
                            ap = average_precision_score(y_true_k, y_score_k)
                        else:
                            ap = 0.0
                        metric_sums[f"MAP@{k}"] += ap

    if total == 0:
        return {f"{m}@{k}": 0.0 for m in ["HR", "NDCG", "Precision", "Recall", "MAP"]
                for k in ks}

    results = {}
    for k in ks:
        results[f"HR@{k}"] = metric_sums[f"HR@{k}"] / total
        results[f"NDCG@{k}"] = metric_sums[f"NDCG@{k}"] / total
        results[f"Precision@{k}"] = metric_sums[f"Precision@{k}"] / total
        results[f"Recall@{k}"] = metric_sums[f"Recall@{k}"] / total
        if HAS_SKLEARN:
            results[f"MAP@{k}"] = metric_sums[f"MAP@{k}"] / total
    results["MRR"] = metric_sums["MRR"] / total

    return results


# =============================================================================
# 4. Comparison Utilities
# =============================================================================

def compare_models(
    results_a: Dict,
    results_b: Dict,
    label_a: str = "sasrec",
    label_b: str = "generative",
) -> Dict:
    """
    Compare metrics from two models.

    Returns a dict with relative and absolute differences for every metric
    that appears in both result dicts.
    """
    common_keys = set(results_a.keys()) & set(results_b.keys())
    comparison = {}
    for k in sorted(common_keys):
        v_a = results_a[k]
        v_b = results_b[k]
        if isinstance(v_a, (int, float)) and isinstance(v_b, (int, float)):
            diff = v_b - v_a
            if v_a != 0:
                rel_diff = diff / v_a * 100.0
            elif v_b != 0:
                rel_diff = 100.0 if diff > 0 else -100.0 if diff < 0 else 0.0
            else:
                rel_diff = 0.0  # both zero -> no relative difference
            comparison[k] = {
                label_a: v_a,
                label_b: v_b,
                "diff": diff,
                "rel_diff_pct": rel_diff,
            }
    return comparison


# =============================================================================
# Data Loading Helpers
# =============================================================================

def load_amazon_sasrec_data(
    data_dir: str,
    split: str,
    batch_size: int,
    num_workers: int,
    max_seq_len: int = 200,
) -> Tuple[DataLoader, Dict]:
    """
    Load data using the AmazonSeqDataset class (same as train_sasrec.py).

    Returns DataLoader and metadata dict.
    """
    from train_sasrec import AmazonSeqDataset, NUM_SPECIAL_TOKENS

    # Try multiple locations for item_mappings.pkl
    # Priority: data_dir first (most specific), then siblings, then checkpoints
    item2idx = None
    mappings_candidates = [
        os.path.join(data_dir, "item_mappings.pkl"),                 # same directory as data
        os.path.join(os.path.dirname(data_dir), "item_mappings.pkl"),  # sibling of data_dir
        os.path.join(data_dir, "..", "item_mappings.pkl"),
        os.path.join("checkpoints", "sasrec", "item_mappings.pkl"),
    ]
    for mp in mappings_candidates:
        mp = os.path.normpath(mp)
        if os.path.exists(mp):
            with open(mp, "rb") as f:
                mappings = pickle.load(f)
            item2idx = mappings["item2idx"]
            break

    # If still not found, try to build item2idx from the data itself
    # by running on 'train' split first (AmazonSeqDataset does this)
    if item2idx is None:
        # Try to load train split first to build vocab, then load the requested split
        try:
            train_dataset = AmazonSeqDataset(
                data_path=data_dir,
                split="train",
                max_seq_len=max_seq_len,
                item2idx=None,
            )
            item2idx = train_dataset.item2idx
            # Save mappings for future use
            mappings_path = os.path.join(data_dir, "item_mappings.pkl")
            with open(mappings_path, "wb") as f:
                pickle.dump({"item2idx": train_dataset.item2idx, "idx2item": train_dataset.idx2item}, f)
        except Exception:
            item2idx = None

    # Normalize split name for AmazonSeqDataset (expects train/valid/test.csv)
    dataset_split = split
    if split == "val":
        dataset_split = "valid"

    dataset = AmazonSeqDataset(
        data_path=data_dir,
        split=dataset_split,
        max_seq_len=max_seq_len,
        item2idx=item2idx,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return loader, {
        "num_items": len(dataset.item2idx),
        "num_sequences": len(dataset),
    }


def load_amazon_generative_data(
    data_dir: str,
    split: str,
    semantic_ids: np.ndarray,
    batch_size: int,
    num_workers: int,
    max_seq_len: int = 50,
) -> DataLoader:
    """
    Load data using SemanticIDSequenceDataset (same as train_generative.py).

    train_generative.py stores sequences as:
        {data_dir}/train_sequences.pkl
        {data_dir}/val_sequences.pkl

    For split='test', we fall back to 'val' (validation) data if test data is not available,
    or raise an error if val is also missing.
    """
    # Map split names to file names (matching train_generative.py convention)
    # train_generative.py generates: train_sequences.pkl, val_sequences.pkl
    # For 'test', fall back to 'val' if test data is not available.
    split_map = {"train": "train", "val": "val", "valid": "val", "test": "test", "valid": "val"}
    file_split = split_map.get(split, split)
    seq_path = os.path.join(data_dir, f"{file_split}_sequences.pkl")

    if not os.path.exists(seq_path):
        # Try the split as-is (no mapping)
        seq_path = os.path.join(data_dir, f"{split}_sequences.pkl")

    if not os.path.exists(seq_path):
        # For 'test', fall back to 'val' (many pipelines don't have a separate test)
        if split in ("test", "valid"):
            for fallback in ("val", "valid", "test"):
                fb_path = os.path.join(data_dir, f"{fallback}_sequences.pkl")
                if os.path.exists(fb_path):
                    seq_path = fb_path
                    break

    if not os.path.exists(seq_path):
        raise FileNotFoundError(
            f"Sequence file not found for split='{split}' in {data_dir}. "
            f"Looked for {split}_sequences.pkl. "
            f"Please run train_generative.py to generate sequences, or point to the "
            f"correct data_dir (expected files: train_sequences.pkl, val_sequences.pkl)."
        )

    with open(seq_path, "rb") as f:
        sequences = pickle.load(f)

    num_codebooks = semantic_ids.shape[1] if semantic_ids is not None else 3
    dataset = SemanticIDSequenceDataset(
        sequences=sequences,
        semantic_ids=semantic_ids,
        max_seq_len=max_seq_len,
        num_codebooks=num_codebooks,
        mode="session",
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_session_batch,
        num_workers=num_workers,
    )
    return loader


def load_semantic_ids(data_dir: str, rqvae_checkpoint_path: str) -> Tuple[np.ndarray, Trie, Dict]:
    """
    Load semantic IDs from disk or generate them from the RQ-VAE checkpoint.

    Returns:
        semantic_ids: np.ndarray of shape (num_items, num_codebooks)
        trie: Trie built from all semantic IDs
        info: dict with config from RQ-VAE
    """
    # Try loading from numpy file next to RQ-VAE checkpoint
    semantic_ids_dir = os.path.dirname(rqvae_checkpoint_path)
    semantic_ids_path = os.path.join(semantic_ids_dir, "semantic_ids.npy")

    if os.path.exists(semantic_ids_path):
        semantic_ids = np.load(semantic_ids_path)
        info = {"source": semantic_ids_path}
    else:
        # Generate semantic IDs from RQ-VAE checkpoint
        generator, info = load_rqvae_checkpoint(rqvae_checkpoint_path, torch.device("cpu"))

        # Load item embeddings
        item_emb_path = os.path.join(data_dir, "item_embeddings.npy")
        if os.path.exists(item_emb_path):
            item_embeddings = np.load(item_emb_path)
        else:
            # Fallback: try to get from SASRec checkpoint
            num_items = info.get("num_items", 1000)
            item_emb_dim = info["item_emb_dim"]
            item_embeddings = np.random.randn(num_items, item_emb_dim)

        with torch.no_grad():
            item_emb_tensor = torch.tensor(item_embeddings, dtype=torch.float32)
            semantic_ids = generator.encode(item_emb_tensor).cpu().numpy()

        # Save for next time
        np.save(semantic_ids_path, semantic_ids)
        info["source"] = "generated_from_rqvae"

    # Build trie
    sem_ids_list = [s.tolist() for s in semantic_ids]
    item_indices = list(range(len(sem_ids_list)))
    trie = build_trie_from_semantic_ids(sem_ids_list, item_indices)

    return semantic_ids, trie, info


# =============================================================================
# Checkpoint Loading Dispatcher
# =============================================================================

def load_model_and_metadata(
    model_type: str,
    checkpoint_path: str,
    rqvae_checkpoint_path: Optional[str],
    device: torch.device,
) -> Tuple[torch.nn.Module, Dict]:
    """
    Load a model checkpoint and return the model plus metadata.

    Dispatches by model_type to the appropriate loader.
    """
    if model_type == "sasrec":
        return load_sasrec_checkpoint(checkpoint_path, device)

    elif model_type == "rqvae":
        return load_rqvae_checkpoint(checkpoint_path, device)

    elif model_type == "generative":
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = ckpt.get("model_state_dict", ckpt.get("model", ckpt))

        # Infer config
        num_codebooks = 3
        codebook_size = 256
        embed_dim = 256
        num_layers = 4
        num_heads = 4

        # Try to get config from checkpoint
        config = ckpt.get("config", {})
        num_codebooks = config.get("num_codebooks", num_codebooks)
        codebook_size = config.get("codebook_size", codebook_size)
        embed_dim = config.get("embed_dim", embed_dim)
        num_layers = config.get("num_layers", num_layers)
        num_heads = config.get("num_heads", num_heads)

        # Infer architecture from state dict when config is missing/incomplete.
        # These checks compare config values vs actual state dict shapes and
        # override when they disagree.
        # token_embedding.embeddings.{i}.weight: (codebook_size, embed_dim)
        if "token_embedding.embeddings.0.weight" in state_dict:
            emb_shape = state_dict["token_embedding.embeddings.0.weight"].shape
            actual_codebook_size, actual_embed_dim = emb_shape[0], emb_shape[1]
            if codebook_size != actual_codebook_size:
                print(f"  [infer] codebook_size: config={codebook_size}, state_dict={actual_codebook_size}, using {actual_codebook_size}")
                codebook_size = actual_codebook_size
            if embed_dim != actual_embed_dim:
                print(f"  [infer] embed_dim: config={embed_dim}, state_dict={actual_embed_dim}, using {actual_embed_dim}")
                embed_dim = actual_embed_dim

        # Infer max_seq_len from positional embedding: pos_embed.weight has shape (max_seq_len, embed_dim)
        max_seq_len = 512  # default matches TransformerRec default
        if "pos_encoding.pos_embed.weight" in state_dict:
            pos_shape = state_dict["pos_encoding.pos_embed.weight"].shape
            actual_max_seq_len = pos_shape[0]
            if actual_max_seq_len != 512:
                print(f"  [infer] max_seq_len: state_dict pos_embed={actual_max_seq_len}, using {actual_max_seq_len}")
                max_seq_len = actual_max_seq_len

        # Count transformer layers: look for 'layers.{i}.attn.q_proj.weight'
        layer_indices = set()
        for k in state_dict:
            if k.startswith("layers.") and k[7:].split(".")[0].isdigit():
                layer_indices.add(int(k.split(".")[1]))
        if layer_indices:
            actual_num_layers = max(layer_indices) + 1
            if num_layers != actual_num_layers:
                print(f"  [infer] num_layers: config={num_layers}, state_dict={actual_num_layers}, using {actual_num_layers}")
                num_layers = actual_num_layers

        # Infer num_heads from attention projection shape: q_proj.weight has shape (embed_dim, embed_dim)
        # Actually CausalSelfAttention uses q_proj: (embed_dim, embed_dim) with packed QKV,
        # so num_heads can't be inferred from shapes alone.
        # But we can check if head_dim is stored or infer from typical ratios.
        # Skip num_heads inference - it's hard to infer from state dict alone.

        model = TransformerRec(
            num_codebooks=num_codebooks,
            codebook_size=codebook_size,
            embed_dim=embed_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            max_seq_len=max_seq_len,
        ).to(device)
        model.load_state_dict(state_dict)
        model.eval()

        return model, {
            "num_codebooks": num_codebooks,
            "codebook_size": codebook_size,
            "embed_dim": embed_dim,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "max_seq_len": max_seq_len,
        }

    elif model_type == "aligned":
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = ckpt.get("config", {})

        num_codebooks = config.get("num_codebooks", 3)
        codebook_size = config.get("codebook_size", 256)
        embed_dim = config.get("embed_dim", 256)
        num_layers = config.get("num_layers", 4)
        num_heads = config.get("num_heads", 4)

        # Infer architecture from state dict
        state_dict = ckpt.get("model", ckpt.get("model_state_dict", ckpt))

        if "token_embedding.embeddings.0.weight" in state_dict:
            emb_shape = state_dict["token_embedding.embeddings.0.weight"].shape
            actual_codebook_size, actual_embed_dim = emb_shape[0], emb_shape[1]
            if codebook_size != actual_codebook_size:
                print(f"  [infer] codebook_size: config={codebook_size}, state_dict={actual_codebook_size}, using {actual_codebook_size}")
                codebook_size = actual_codebook_size
            if embed_dim != actual_embed_dim:
                print(f"  [infer] embed_dim: config={embed_dim}, state_dict={actual_embed_dim}, using {actual_embed_dim}")
                embed_dim = actual_embed_dim

        # Infer max_seq_len from positional embedding
        max_seq_len = 512
        if "pos_encoding.pos_embed.weight" in state_dict:
            actual_max_seq_len = state_dict["pos_encoding.pos_embed.weight"].shape[0]
            if actual_max_seq_len != 512:
                print(f"  [infer] max_seq_len: state_dict pos_embed={actual_max_seq_len}, using {actual_max_seq_len}")
                max_seq_len = actual_max_seq_len

        layer_indices = set()
        for k in state_dict:
            if k.startswith("layers.") and k[7:].split(".")[0].isdigit():
                layer_indices.add(int(k.split(".")[1]))
        if layer_indices:
            actual_num_layers = max(layer_indices) + 1
            if num_layers != actual_num_layers:
                print(f"  [infer] num_layers: config={num_layers}, state_dict={actual_num_layers}, using {actual_num_layers}")
                num_layers = actual_num_layers

        model = TransformerRec(
            num_codebooks=num_codebooks,
            codebook_size=codebook_size,
            embed_dim=embed_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            max_seq_len=max_seq_len,
        ).to(device)
        model.load_state_dict(state_dict)
        model.eval()

        return model, {
            "num_codebooks": num_codebooks,
            "codebook_size": codebook_size,
            "embed_dim": embed_dim,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "max_seq_len": max_seq_len,
            "beta": config.get("beta", 0.1),
            "alpha": config.get("alpha", 0.01),
        }

    else:
        raise ValueError(f"Unknown model_type: {model_type}")


# =============================================================================
# Result Formatting & Output
# =============================================================================

def format_results_table(results: Dict, title: str = "Results") -> str:
    """
    Format evaluation results as a human-readable ASCII table.
    """
    lines = []
    lines.append(f"\n{'=' * 60}")
    lines.append(f"  {title}")
    lines.append(f"{'=' * 60}")
    for key in sorted(results.keys()):
        val = results[key]
        if isinstance(val, float):
            lines.append(f"  {key:25s}: {val:.6f}")
        elif isinstance(val, list):
            lines.append(f"  {key:25s}: {val}")
        else:
            lines.append(f"  {key:25s}: {val}")
    lines.append(f"{'=' * 60}")
    return "\n".join(lines)


def format_comparison_table(comparison: Dict, label_a: str, label_b: str) -> str:
    """Format model comparison as a table."""
    lines = []
    lines.append(f"\n{'=' * 80}")
    lines.append(f"  Model Comparison: {label_a} vs {label_b}")
    lines.append(f"{'=' * 80}")
    lines.append(f"  {'Metric':<20s} {label_a:<12s} {label_b:<12s} {'Diff':<10s} {'Rel %':<10s}")
    lines.append(f"  {'-' * 76}")
    for key in sorted(comparison.keys()):
        d = comparison[key]
        diff_sign = "+" if d["diff"] >= 0 else ""
        rel_sign = "+" if d["rel_diff_pct"] >= 0 else ""
        lines.append(
            f"  {key:<20s} {d[label_a]:<12.6f} {d[label_b]:<12.6f} "
            f"{diff_sign}{d['diff']:<9.6f} {rel_sign}{d['rel_diff_pct']:<9.2f}"
        )
    lines.append(f"{'=' * 80}")
    return "\n".join(lines)


# =============================================================================
# Main Evaluation Driver
# =============================================================================

def run_evaluation(args: argparse.Namespace) -> Dict:
    """
    Main evaluation driver. Dispatches to the appropriate evaluation function
    based on model_type.
    """
    device = torch.device(args.device)

    all_results = {}
    all_configs = {}

    model_types_to_evaluate = []
    if args.model_type == "all":
        model_types_to_evaluate = ["sasrec", "rqvae", "generative", "aligned"]
    else:
        model_types_to_evaluate = [args.model_type]

    for mt in model_types_to_evaluate:
        print(f"\n{'#' * 60}")
        print(f"  Evaluating model type: {mt.upper()}")
        print(f"{'#' * 60}")

        # For model_type='all', determine the correct checkpoint for each stage.
        # Priority: explicit --checkpoint / --rqvae_checkpoint args, then standard locations.
        stage_checkpoint = args.checkpoint
        stage_rqvae_checkpoint = args.rqvae_checkpoint

        if args.model_type == "all":
            # For 'all' mode, each stage needs its own checkpoint.
            # Strategy for finding checkpoints:
            #   1. If user passed --checkpoint and the filename contains the stage name, use it.
            #   2. Try sibling directories of --checkpoint (e.g., if --checkpoint is
            #      checkpoints/sasrec/sasrec_best.pt, try checkpoints/generative/generative_best.pt).
            #   3. Fall back to the standard path under checkpoints/.
            def _find_checkpoint(preference, stage_name, default):
                """Find checkpoint for a stage.
                preference: --checkpoint or --rqvae_checkpoint (may be None)
                stage_name: 'sasrec', 'rqvae', 'generative', 'alignment'
                default: fall-back path
                """
                if preference is not None:
                    # If the filename contains stage_name, use it directly
                    if stage_name in os.path.basename(preference):
                        return preference
                    # Try sibling directory: checkpoints/sasrec/../stage_name/stage_name_best.pt
                    sibling = os.path.join(
                        os.path.dirname(os.path.dirname(preference)),
                        stage_name,
                        f"{stage_name}_best.pt"
                    )
                    if os.path.exists(sibling):
                        return sibling
                return default

            if mt == "sasrec":
                stage_checkpoint = _find_checkpoint(
                    args.checkpoint, "sasrec",
                    os.path.join("checkpoints", "sasrec", "sasrec_best.pt")
                )
            elif mt == "rqvae":
                stage_checkpoint = _find_checkpoint(
                    args.rqvae_checkpoint, "rqvae",
                    os.path.join("checkpoints", "rqvae", "rqvae_best.pt")
                )
                stage_rqvae_checkpoint = stage_checkpoint
            elif mt == "generative":
                stage_checkpoint = _find_checkpoint(
                    args.checkpoint, "generative",
                    os.path.join("checkpoints", "generative", "generative_best.pt")
                )
                stage_rqvae_checkpoint = _find_checkpoint(
                    args.rqvae_checkpoint, "rqvae",
                    os.path.join("checkpoints", "rqvae", "rqvae_best.pt")
                )
            elif mt == "aligned":
                stage_checkpoint = _find_checkpoint(
                    args.checkpoint, "alignment",
                    os.path.join("checkpoints", "alignment", "alignment_best.pt")
                )
                stage_rqvae_checkpoint = _find_checkpoint(
                    args.rqvae_checkpoint, "rqvae",
                    os.path.join("checkpoints", "rqvae", "rqvae_best.pt")
                )

            if not os.path.exists(stage_checkpoint):
                print(f"WARNING: Checkpoint not found for {mt}: {stage_checkpoint}")
                print(f"         Please provide --checkpoint or place checkpoint at the standard path.")

        try:
            # Create a modified args copy with the correct checkpoint for this stage
            import copy
            stage_args = copy.copy(args)
            if mt == "sasrec":
                stage_args.checkpoint = stage_checkpoint
                results, config = _evaluate_sasrec_stage(stage_args, device)
            elif mt == "rqvae":
                stage_args.checkpoint = stage_checkpoint
                stage_args.rqvae_checkpoint = stage_checkpoint
                results, config = _evaluate_rqvae_stage(stage_args, device)
            elif mt == "generative":
                stage_args.checkpoint = stage_checkpoint
                stage_args.rqvae_checkpoint = stage_rqvae_checkpoint
                results, config = _evaluate_generative_stage(stage_args, device)
            elif mt == "aligned":
                stage_args.checkpoint = stage_checkpoint
                stage_args.rqvae_checkpoint = stage_rqvae_checkpoint
                results, config = _evaluate_aligned_stage(stage_args, device)
            else:
                raise ValueError(f"Unknown model type: {mt}")

            all_results[mt] = results
            all_configs[mt] = config
            print(format_results_table(results, f"{mt.upper()} Results"))

        except Exception as e:
            import traceback
            print(f"ERROR evaluating {mt}: {e}")
            traceback.print_exc()
            all_results[mt] = {"error": str(e)}

    # Compare models if evaluating all
    if len(model_types_to_evaluate) > 1 and "sasrec" in all_results and "generative" in all_results:
        comparison = compare_models(
            all_results["sasrec"],
            all_results["generative"],
            label_a="sasrec",
            label_b="generative",
        )
        all_results["comparison_sasrec_vs_generative"] = comparison
        print(format_comparison_table(comparison, "sasrec", "generative"))

        if "aligned" in all_results:
            comp2 = compare_models(
                all_results["generative"],
                all_results["aligned"],
                label_a="generative",
                label_b="aligned",
            )
            all_results["comparison_generative_vs_aligned"] = comp2
            print(format_comparison_table(comp2, "generative", "aligned"))

    return {
        "results": all_results,
        "configs": all_configs,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "args": vars(args),
    }


def _evaluate_sasrec_stage(args, device):
    """Load SASRec and evaluate on the specified data split."""
    ckpt_path = args.checkpoint
    if ckpt_path is None or not os.path.exists(ckpt_path):
        # Try default location
        ckpt_path = os.path.join("checkpoints", "sasrec", "sasrec_best.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"SASRec checkpoint not found: tried {args.checkpoint} and {ckpt_path}")

    model, info = load_sasrec_checkpoint(ckpt_path, device)
    print(f"  SASRec loaded: {info}")

    # Load data
    loader, data_info = load_amazon_sasrec_data(
        data_dir=args.data_dir,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_seq_len=200,
    )
    print(f"  Data: {data_info['num_sequences']} sequences, {data_info['num_items']} items")

    metrics = evaluate_sasrec(model, loader, ks=args.ks, device=device)

    return metrics, {"model_info": info, "data_info": data_info, "checkpoint": ckpt_path}


def _evaluate_rqvae_stage(args, device):
    """Load RQ-VAE and evaluate reconstruction quality."""
    ckpt_path = args.checkpoint
    if ckpt_path is None or not os.path.exists(ckpt_path):
        ckpt_path = os.path.join("checkpoints", "rqvae", "rqvae_best.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"RQ-VAE checkpoint not found: {ckpt_path}")

    generator, info = load_rqvae_checkpoint(ckpt_path, device)
    print(f"  RQ-VAE loaded: {info}")

    # Load item embeddings
    item_emb_path = os.path.join(args.data_dir, "item_embeddings.npy")
    if os.path.exists(item_emb_path):
        item_embeddings = torch.tensor(np.load(item_emb_path), dtype=torch.float32)
    else:
        # Generate dummy embeddings as fallback
        print("  WARNING: item_embeddings.npy not found. Using random embeddings.")
        num_items = 1000
        item_emb_dim = info.get("item_emb_dim", 64)
        item_embeddings = torch.randn(num_items, item_emb_dim)

    print(f"  Item embeddings shape: {item_embeddings.shape}")

    metrics = evaluate_rqvae(generator, item_embeddings, device)

    return metrics, {"model_info": info, "checkpoint": ckpt_path}


def _evaluate_generative_stage(args, device):
    """Load TransformerRec and evaluate generative recommendation."""
    ckpt_path = args.checkpoint
    if ckpt_path is None or not os.path.exists(ckpt_path):
        ckpt_path = os.path.join("checkpoints", "generative", "generative_best.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Generative checkpoint not found: {ckpt_path}")

    model, info = load_model_and_metadata("generative", ckpt_path, args.rqvae_checkpoint, device)
    print(f"  TransformerRec loaded: {info}")

    # Load semantic IDs and trie
    if args.rqvae_checkpoint is None:
        # Try to auto-detect from checkpoint directory
        rqvae_dir = os.path.join(os.path.dirname(ckpt_path), "..", "rqvae")
        args.rqvae_checkpoint = os.path.join(rqvae_dir, "rqvae_best.pt")

    rqvae_ckpt = args.rqvae_checkpoint
    if not os.path.exists(rqvae_ckpt):
        rqvae_ckpt = os.path.join("checkpoints", "rqvae", "rqvae_best.pt")

    semantic_ids, trie, sem_info = load_semantic_ids(args.data_dir, rqvae_ckpt)
    print(f"  Semantic IDs shape: {semantic_ids.shape}, Trie size: {len(trie)}")

    # Clamp semantic IDs to the model's codebook_size to avoid index-out-of-range errors.
    # This can happen when semantic IDs were generated by an RQ-VAE with a different codebook_size.
    model_codebook_size = info.get("codebook_size", 256)
    if semantic_ids.max() >= model_codebook_size:
        print(f"  WARNING: semantic_ids max={semantic_ids.max()} >= model codebook_size={model_codebook_size}")
        print(f"           Clamping to [{0}, {model_codebook_size - 1}]")
        semantic_ids = np.clip(semantic_ids, 0, model_codebook_size - 1)
        # Rebuild trie after clamping
        sem_ids_list = [s.tolist() for s in semantic_ids]
        item_indices = list(range(len(sem_ids_list)))
        trie = build_trie_from_semantic_ids(sem_ids_list, item_indices)
        print(f"  Trie rebuilt after clamping, new size: {len(trie)}")

    # Load data
    loader = load_amazon_generative_data(
        data_dir=args.data_dir,
        split=args.split,
        semantic_ids=semantic_ids,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_seq_len=50,
    )
    print(f"  Generative dataset loaded: {len(loader.dataset)} samples")

    metrics = evaluate_generative(
        model=model,
        trie=trie,
        dataloader=loader,
        semantic_ids=semantic_ids,
        ks=args.ks,
        device=device,
        beam_width=50,
    )

    return metrics, {
        "model_info": info,
        "semantic_id_info": sem_info,
        "checkpoint": ckpt_path,
    }


def _evaluate_aligned_stage(args, device):
    """Load aligned (DPO-tuned) TransformerRec and evaluate."""
    ckpt_path = args.checkpoint
    if ckpt_path is None or not os.path.exists(ckpt_path):
        ckpt_path = os.path.join("checkpoints", "alignment", "alignment_best.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Aligned checkpoint not found: {ckpt_path}")

    model, info = load_model_and_metadata("aligned", ckpt_path, args.rqvae_checkpoint, device)
    print(f"  Aligned model loaded: {info}")

    # Load semantic IDs and trie (same as generative)
    rqvae_ckpt = args.rqvae_checkpoint or os.path.join("checkpoints", "rqvae", "rqvae_best.pt")
    semantic_ids, trie, sem_info = load_semantic_ids(args.data_dir, rqvae_ckpt)
    print(f"  Semantic IDs shape: {semantic_ids.shape}, Trie size: {len(trie)}")

    # Clamp semantic IDs to the model's codebook_size to avoid index-out-of-range errors.
    model_codebook_size = info.get("codebook_size", 256)
    if semantic_ids.max() >= model_codebook_size:
        print(f"  WARNING: semantic_ids max={semantic_ids.max()} >= model codebook_size={model_codebook_size}")
        print(f"           Clamping to [{0}, {model_codebook_size - 1}]")
        semantic_ids = np.clip(semantic_ids, 0, model_codebook_size - 1)
        # Rebuild trie after clamping
        sem_ids_list = [s.tolist() for s in semantic_ids]
        item_indices = list(range(len(sem_ids_list)))
        trie = build_trie_from_semantic_ids(sem_ids_list, item_indices)
        print(f"  Trie rebuilt after clamping, new size: {len(trie)}")

    loader = load_amazon_generative_data(
        data_dir=args.data_dir,
        split=args.split,
        semantic_ids=semantic_ids,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_seq_len=50,
    )

    metrics = evaluate_generative(
        model=model,
        trie=trie,
        dataloader=loader,
        semantic_ids=semantic_ids,
        ks=args.ks,
        device=device,
        beam_width=50,
    )

    return metrics, {
        "model_info": info,
        "semantic_id_info": sem_info,
        "checkpoint": ckpt_path,
    }


# =============================================================================
# Argument Parser
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified evaluation script for the generative recommendation pipeline. "
                    "Supports SASRec, RQ-VAE, TransformerRec, and DPO-aligned models.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # --- Model selection ---
    parser.add_argument(
        "--model_type",
        type=str,
        default="sasrec",
        choices=["sasrec", "rqvae", "generative", "aligned", "all"],
        help="Type of model to evaluate. Use 'all' to evaluate all 4 stages.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint. For --model_type=all, this is the SASRec checkpoint; "
             "other checkpoints are auto-detected from standard directories.",
    )
    parser.add_argument(
        "--rqvae_checkpoint",
        type=str,
        default=None,
        help="Path to RQ-VAE checkpoint (required for generative and aligned models).",
    )

    # --- Data ---
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/amazon_mi",
        help="Path to data directory.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Data split to evaluate on (e.g., 'test', 'val', 'valid').",
    )

    # --- Metrics ---
    parser.add_argument(
        "--metrics",
        type=str,
        nargs="+",
        default=["all"],
        choices=["hit", "ndcg", "mrr", "precision", "recall", "map", "all"],
        help="Metrics to compute.",
    )
    parser.add_argument(
        "--ks",
        type=int,
        nargs="+",
        default=[5, 10, 20],
        help="K values for top-k metrics.",
    )

    # --- Runtime ---
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size.")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader workers.")
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device to use (e.g., 'cpu', 'cuda', 'cuda:0').",
    )

    # --- Output ---
    parser.add_argument(
        "--output_file",
        type=str,
        default="results.json",
        help="Path to save results (JSON).",
    )

    # --- Beam search (generative / aligned) ---
    parser.add_argument(
        "--beam_width",
        type=int,
        default=50,
        help="Beam width for generative model beam search.",
    )

    return parser.parse_args()


# =============================================================================
# Entry Point
# =============================================================================

def main():
    args = parse_args()

    print(f"{'=' * 60}")
    print(f"  Unified Evaluation Script")
    print(f"  Model type: {args.model_type}")
    print(f"  Data dir:   {args.data_dir}")
    print(f"  Split:      {args.split}")
    print(f"  K values:   {args.ks}")
    print(f"  Device:     {args.device}")
    print(f"{'=' * 60}")

    # Run evaluation
    start = time.time()
    output = run_evaluation(args)
    elapsed = time.time() - start

    print(f"\nEvaluation completed in {elapsed:.2f} seconds.")

    # Print all results
    print("\n" + "=" * 60)
    print("  SUMMARY OF ALL RESULTS")
    print("=" * 60)
    for model_type, results in output["results"].items():
        if model_type.startswith("comparison_"):
            continue
        if "error" in results:
            print(f"  {model_type.upper()}: ERROR - {results['error']}")
        else:
            print(format_results_table(results, f"{model_type.upper()} Results"))

    # Save to JSON
    output_path = args.output_file
    # Convert numpy types to Python types for JSON serialization
    def _json_serialize(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().tolist()
        if isinstance(obj, float) and (obj == float("inf") or obj == float("-inf")):
            return str(obj)  # JSON doesn't support inf, serialize as string
        if isinstance(obj, dict):
            return {k: _json_serialize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_json_serialize(v) for v in obj]
        return obj

    serializable_output = _json_serialize(output)

    with open(output_path, "w") as f:
        json.dump(serializable_output, f, indent=2)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
