"""
Step 4: Preference Alignment Fine-Tuning (DPO / PPO)

This script fine-tunes a pre-trained generative recommendation model using
Direct Preference Optimization (DPO, Rafailov et al., 2023), which aligns the
model with user preferences without requiring an explicit reward model or RL loop.

Preference pairs are formatted as (user_history, preferred_item, rejected_item),
where user_history is a sequence of semantic IDs the user has interacted with,
and preferred_item / rejected_item are single semantic IDs.

The script can also generate synthetic preference data for testing when no
labeled preference file is available.

Paper correspondence:
  - "Direct Preference Optimization: Your Language Model is Secretly a Reward Model"
    (Rafailov et al., NeurIPS 2023)
  - "Aligning Language Models for Recommendation" (RecAlign)
  - RLHF for recommendation: aligning generative recommenders with user preferences
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Allow imports when running from generative_rec/ as cwd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.transformer_rec import TransformerRec, PreferenceAlignmentWrapper
from models.trie import Trie
from models.rqvae import RQVAE


# =============================================================================
# Preference Data Loading & Synthetic Generation
# =============================================================================

def load_preference_data(
    path: str,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """
    Load preference data from a CSV or PT file.

    Expected CSV columns:
        user_id, item_seq (semicolon-separated semantic IDs),
        preferred_item (semicolon-separated K tokens),
        rejected_item (semicolon-separated K tokens)

    Also supports .pt (pickled list of tuples) for faster loading.

    Returns:
        List of (user_seq, preferred_item, rejected_item) where each is a
        (1, seq_len, K) or (1, K) tensor suitable for the model.
        user_seq: (seq_len, K) LongTensor — user interaction history
        preferred_item: (K,) LongTensor
        rejected_item: (K,) LongTensor
    """
    if path.endswith(".pt"):
        data = torch.load(path, map_location="cpu", weights_only=False)
        return data

    prefs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    with open(path, "r") as f:
        header = f.readline()  # skip header
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 4:
                continue
            user_id, seq_str, pref_str, rej_str = parts[:4]

            # Parse user sequence: "c1_1:c2_1:c3_1;c1_2:c2_2:c3_2;..."
            seq_tokens: List[List[int]] = []
            if seq_str:
                for item_str in seq_str.split(";"):
                    tokens = [int(t) for t in item_str.split(":") if t]
                    if tokens:
                        seq_tokens.append(tokens)
            user_seq = torch.tensor(seq_tokens, dtype=torch.long)  # (seq_len, K)

            pref_tokens = torch.tensor(
                [int(t) for t in pref_str.split(":") if t], dtype=torch.long
            )  # (K,)
            rej_tokens = torch.tensor(
                [int(t) for t in rej_str.split(":") if t], dtype=torch.long
            )  # (K,)

            prefs.append((user_seq, pref_tokens, rej_tokens))
    return prefs


def generate_synthetic_preference_data(
    semantic_ids: torch.Tensor,
    num_samples: int = 10000,
    min_history_len: int = 3,
    max_history_len: int = 20,
    seed: int = 42,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """
    Generate synthetic preference pairs for testing DPO training.

    Strategy:
      - Randomly sample a "user history" as a subsequence of `semantic_ids`.
      - Pick a random item from the catalog as the "preferred" item.
      - Pick another random item as the "rejected" item.
      - In real data the preference signal would come from explicit feedback
        (ratings, likes) or implicit feedback (clicks vs. non-clicks); here we
        use a synthetic heuristic: items with a lower index in codebook-0
        (coarse category) are treated as "preferred" to create a learnable
        signal.  This is only for testing that the training loop runs.

    Args:
        semantic_ids: (num_items, K) all catalog semantic IDs.
        num_samples: Number of preference pairs to generate.
        min_history_len: Minimum user history length.
        max_history_len: Maximum user history length.
        seed: Random seed.

    Returns:
        List of (user_seq, preferred_item, rejected_item) tuples.
    """
    rng = random.Random(seed)
    np_rng = np.random.RandomState(seed)
    num_items, K = semantic_ids.shape
    prefs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    for _ in range(num_samples):
        # Sample history length
        hist_len = rng.randint(min_history_len, max_history_len + 1)
        hist_indices = torch.tensor(
            np_rng.choice(num_items, size=hist_len, replace=False), dtype=torch.long
        )
        user_seq = semantic_ids[hist_indices]  # (hist_len, K)

        # Preferred item: random catalog item
        pref_idx = rng.randrange(num_items)
        # Rejected item: a different random catalog item
        rej_idx = rng.randrange(num_items)
        while rej_idx == pref_idx:
            rej_idx = rng.randrange(num_items)

        # Synthetic preference signal: lower codebook-0 token is "preferred"
        pref_item = semantic_ids[pref_idx]
        rej_item = semantic_ids[rej_idx]
        if pref_item[0].item() > rej_item[0].item():
            pref_item, rej_item = rej_item, pref_item

        prefs.append((user_seq, pref_item.clone(), rej_item.clone()))

    return prefs


def collate_preference_batch(
    batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """
    Collate a list of preference tuples into padded tensors.

    Args:
        batch: List of (user_seq, preferred_item, rejected_item).
               user_seq: (seq_len, K), preferred_item: (K,), rejected_item: (K,)
        device: Torch device.

    Returns:
        prefix: (batch, max_seq_len, K) padded user sequences, or None if
                all histories are empty.
        preferred: (batch, K)
        rejected: (batch, K)
    """
    max_len = max(s[0].shape[0] for s in batch)
    K = batch[0][1].shape[0]
    B = len(batch)

    pref = torch.stack([b[1] for b in batch], dim=0).to(device)   # (B, K)
    rej = torch.stack([b[2] for b in batch], dim=0).to(device)     # (B, K)

    # Pad user sequences to max_len
    pad_seq = torch.zeros(max_len, K, dtype=torch.long, device=device)
    prefix_list = []
    for b in batch:
        seq = b[0].to(device)  # (seq_len, K)
        padded = pad_seq.clone()
        padded[:seq.shape[0], :] = seq
        prefix_list.append(padded)
    prefix = torch.stack(prefix_list, dim=0)  # (B, max_len, K)

    return prefix, pref, rej


# =============================================================================
# DPO / Preference Alignment Training
# =============================================================================

class DPOTrainer:
    """
    Trainer for DPO-based preference alignment of a generative recommender.

    The trainer:
      1. Loads a pre-trained TransformerRec as the policy (pi_theta).
      2. Maintains a frozen reference copy (pi_ref) for the DPO implicit reward.
      3. Optimizes the DPO loss over (preferred, rejected) semantic ID pairs
         conditioned on user history prefixes.

    Reference: Rafailov et al., "Direct Preference Optimization: Your Language
    Model is Secretly a Reward Model", NeurIPS 2023.
    """

    def __init__(
        self,
        policy: PreferenceAlignmentWrapper,
        ref_model: TransformerRec,
        lr: float = 1e-4,
        beta: float = 0.1,
        alpha: float = 0.01,
        device: torch.device = torch.device("cpu"),
    ):
        self.policy = policy
        self.ref_model = ref_model
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad = False
        self.beta = beta
        self.alpha = alpha
        self.device = device

        self.optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, policy.parameters()),
            lr=lr,
        )

    def compute_dpo_loss(
        self,
        preferred: torch.Tensor,
        rejected: torch.Tensor,
        prefix: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute DPO loss and diagnostic metrics.

        Args:
            preferred: (B, K) preferred semantic ID sequences.
            rejected:  (B, K) rejected semantic ID sequences.
            prefix:    (B, seq_len, K) user history prefix, or None.

        Returns:
            loss: Scalar DPO loss (with optional KL penalty).
            metrics: Dict with loss, preference_accuracy, kl_div.
        """
        # DPO loss via PreferenceAlignmentWrapper
        loss = self.policy.dpo_loss(preferred, rejected, prefix)  # scalar

        # Diagnostic metrics (no grad)
        with torch.no_grad():
            log_pi_w = self.policy._log_prob(self.policy.model, preferred, prefix)
            log_pi_l = self.policy._log_prob(self.policy.model, rejected, prefix)
            log_ref_w = self.policy._log_prob(self.ref_model, preferred, prefix)
            log_ref_l = self.policy._log_prob(self.ref_model, rejected, prefix)

            # Preference accuracy: fraction where log pi(preferred) > log pi(rejected)
            pref_acc = (log_pi_w > log_pi_l).float().mean().item()

            # KL divergence from reference: E[log pi_theta - log pi_ref] over preferred
            kl_div = (log_pi_w - log_ref_w).mean().item()

            # Implicit reward margin
            rewards_w = self.beta * (log_pi_w - log_ref_w)
            rewards_l = self.beta * (log_pi_l - log_ref_l)
            margin = (rewards_w - rewards_l).mean().item()

        # Optional KL penalty (α * KL(pi_theta || pi_ref))
        if self.alpha > 0.0:
            kl_penalty = self.alpha * kl_div
            loss = loss + torch.tensor(kl_penalty, device=loss.device)

        metrics = {
            "dpo_loss": loss.item(),
            "preference_accuracy": pref_acc,
            "kl_div": kl_div,
            "reward_margin": margin,
        }
        return loss, metrics

    @torch.no_grad()
    def evaluate(
        self,
        prefs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        batch_size: int = 32,
    ) -> Dict[str, float]:
        """Evaluate DPO loss and metrics on a held-out preference set."""
        self.policy.eval()
        total_loss = 0.0
        total_acc = 0.0
        total_kl = 0.0
        n_batches = 0

        for i in range(0, len(prefs), batch_size):
            batch = prefs[i : i + batch_size]
            prefix, preferred, rejected = collate_preference_batch(batch, self.device)
            # prefix: (B, max_len, K) — for DPO we reshape to expected input
            # _log_prob expects (B, K) for single items; handle via loop
            # Using policy.dpo_loss directly on unbatched items for correctness:
            # For eval we use the wrapper's forward pass on each sample.
            # Instead, call dpo_loss which handles batching internally.
            _, metrics = self.compute_dpo_loss(preferred, rejected, prefix)
            total_loss += metrics["dpo_loss"]
            total_acc += metrics["preference_accuracy"]
            total_kl += metrics["kl_div"]
            n_batches += 1

        self.policy.train()
        return {
            "eval_dpo_loss": total_loss / max(n_batches, 1),
            "eval_preference_accuracy": total_acc / max(n_batches, 1),
            "eval_kl_div": total_kl / max(n_batches, 1),
        }


# =============================================================================
# Main Training Loop
# =============================================================================

def build_trie_from_semantic_ids(semantic_ids: torch.Tensor) -> Trie:
    """
    Build a Trie containing all catalog semantic IDs for constrained decoding.

    Args:
        semantic_ids: (num_items, K) semantic IDs.

    Returns:
        Populated Trie with each item indexed by its row number.
    """
    if semantic_ids.numel() == 0:
        return None
    trie = Trie()
    for i in range(semantic_ids.shape[0]):
        tokens = semantic_ids[i].tolist()
        trie.insert(tokens, i)
    return trie


def main():
    parser = argparse.ArgumentParser(
        description="Step 4: Preference alignment fine-tuning using DPO"
    )
    parser.add_argument(
        "--generative_checkpoint",
        type=str,
        default="checkpoints/generative/generative_best.pt",
        help="Path to pre-trained generative model checkpoint",
    )
    parser.add_argument(
        "--rqvae_checkpoint",
        type=str,
        default="checkpoints/rqvae/rqvae_best.pt",
        help="Path to RQ-VAE checkpoint (for SemanticIDGenerator)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="checkpoints/alignment",
        help="Directory to save alignment checkpoints",
    )
    parser.add_argument(
        "--preference_data",
        type=str,
        default="data/amazon_mi/preferences.csv",
        help="Path to preference data CSV (or .pt). If missing and "
             "--synthetic_prefs is set, synthetic data will be generated.",
    )
    parser.add_argument(
        "--synthetic_prefs",
        action="store_true",
        help="Generate synthetic preference data for testing.",
    )
    parser.add_argument(
        "--synthetic_num_samples",
        type=int,
        default=5000,
        help="Number of synthetic preference pairs to generate.",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.1,
        help="DPO temperature parameter (β in the DPO loss).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.01,
        help="KL penalty weight (α * KL(pi_θ || pi_ref)).",
    )
    parser.add_argument(
        "--batch_size", type=int, default=32, help="Training batch size."
    )
    parser.add_argument(
        "--lr", type=float, default=1e-4, help="Learning rate."
    )
    parser.add_argument(
        "--num_epochs", type=int, default=20, help="Number of training epochs."
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device (cuda or cpu).",
    )
    parser.add_argument(
        "--eval_every",
        type=int,
        default=1,
        help="Evaluate every N epochs.",
    )
    parser.add_argument(
        "--save_every",
        type=int,
        default=5,
        help="Save epoch checkpoint every N epochs.",
    )
    args = parser.parse_args()

    # --- Reproducibility ---
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    # --- Load RQ-VAE / SemanticIDGenerator (frozen) ---
    print(f"Loading RQ-VAE from {args.rqvae_checkpoint} ...")
    rqvae_ckpt = torch.load(args.rqvae_checkpoint, map_location="cpu", weights_only=False)
    # Support both raw state_dict and {"model_state_dict": state_dict, "args/config": ...}
    if isinstance(rqvae_ckpt, dict) and "model_state_dict" in rqvae_ckpt:
        rqvae_state_raw = rqvae_ckpt["model_state_dict"]
        # Try to get config from "args" (train_rqvae.py saves args namespace) or "config"
        _args_obj = rqvae_ckpt.get("args", rqvae_ckpt.get("config", {}))
        if isinstance(_args_obj, dict):
            rqvae_config = _args_obj
        elif hasattr(_args_obj, '__dict__'):
            rqvae_config = {k: getattr(_args_obj, k) for k in dir(_args_obj) if not k.startswith('_')}
        else:
            rqvae_config = {}
    elif isinstance(rqvae_ckpt, dict) and "model" in rqvae_ckpt:
        rqvae_state_raw = rqvae_ckpt["model"]
        rqvae_config = rqvae_ckpt.get("config", {})
    else:
        rqvae_state_raw = rqvae_ckpt
        rqvae_config = {}

    # Strip "rqvae." prefix if present (saved from SemanticIDGenerator wrapper)
    rqvae_state = {}
    for k, v in rqvae_state_raw.items():
        if k.startswith("rqvae."):
            rqvae_state[k[len("rqvae."):]] = v
        else:
            rqvae_state[k] = v

    # Infer RQ-VAE config from state dict shapes if not stored in config
    num_codebooks = rqvae_config.get("num_codebooks", None)
    codebook_size = rqvae_config.get("codebook_size", None)
    latent_dim = rqvae_config.get("latent_dim", None)
    codebook_dim = rqvae_config.get("codebook_dim", None)
    if "quantizer.codebooks" in rqvae_state:
        cb = rqvae_state["quantizer.codebooks"]
        # cb shape: (num_codebooks, codebook_size, codebook_dim)
        if num_codebooks is None:
            num_codebooks = cb.shape[0]
        if codebook_size is None:
            codebook_size = cb.shape[1]
        if codebook_dim is None:
            codebook_dim = cb.shape[2]
        if latent_dim is None:
            latent_dim = codebook_dim  # codebook_dim == latent_dim
    num_codebooks = num_codebooks or 3
    codebook_size = codebook_size or 256
    latent_dim = latent_dim or 64

    rqvae = RQVAE(
        item_emb_dim=latent_dim,
        latent_dim=latent_dim,
        num_codebooks=num_codebooks,
        codebook_size=codebook_size,
        codebook_dim=latent_dim,
    )
    rqvae.load_state_dict(rqvae_state)
    rqvae.eval()
    for p in rqvae.parameters():
        p.requires_grad = False
    print(f"  RQ-VAE loaded: {num_codebooks} codebooks x {codebook_size} vocab")

    # SemanticIDGenerator is not needed for DPO training (we operate on pre-computed
    # semantic IDs from the preference data).  Import kept for evaluation scripts.
    # id_generator = SemanticIDGenerator(...)

    # --- Load pre-trained TransformerRec (policy) ---
    print(f"Loading generative model from {args.generative_checkpoint} ...")
    gen_ckpt = torch.load(args.generative_checkpoint, map_location="cpu", weights_only=False)
    # Support both {"model_state_dict": ...} and {"model": ...} formats
    if isinstance(gen_ckpt, dict) and "model_state_dict" in gen_ckpt:
        gen_state = gen_ckpt["model_state_dict"]
        gen_config = gen_ckpt.get("config", {})
    elif isinstance(gen_ckpt, dict) and "model" in gen_ckpt:
        gen_state = gen_ckpt["model"]
        gen_config = gen_ckpt.get("config", {})
    else:
        gen_state = gen_ckpt
        gen_config = {}

    # Infer model config from state dict (more reliable than saved config)
    # State dict keys: token_embedding.embeddings.{i}.weight, layers.{i}.*, heads.{i}.weight
    # embed_dim: from token_embedding.embeddings.0.weight shape [codebook_size, embed_dim]
    # num_codebooks: count of token_embedding.embeddings.* keys
    # num_layers: count of layers.{i}.* keys
    # max_seq_len: from pos_encoding.pos_embed.weight shape [max_seq_len, embed_dim]
    # num_heads: harder to infer, use default or config
    embed_dim_from_state = None
    num_codebooks_from_state = None
    num_layers_from_state = None
    max_seq_len_from_state = None
    for k in gen_state:
        if k.startswith("token_embedding.embeddings.") and k.endswith(".weight"):
            if embed_dim_from_state is None:
                embed_dim_from_state = gen_state[k].shape[1]
            if num_codebooks_from_state is None:
                cb_keys = [kk for kk in gen_state if kk.startswith("token_embedding.embeddings.") and kk.endswith(".weight")]
                num_codebooks_from_state = len(cb_keys)
        if k.startswith("layers.") and ".attn.q_proj.weight" in k:
            layer_idx = int(k.split(".")[1])
            if num_layers_from_state is None or layer_idx + 1 > num_layers_from_state:
                num_layers_from_state = layer_idx + 1
        if k == "pos_encoding.pos_embed.weight":
            max_seq_len_from_state = gen_state[k].shape[0]

    embed_dim = gen_config.get("embed_dim", embed_dim_from_state or 128)
    num_layers = gen_config.get("num_layers", num_layers_from_state or 6)
    num_heads = gen_config.get("num_heads", 8)
    if num_codebooks_from_state is not None:
        num_codebooks = num_codebooks_from_state  # override with state dict inference

    model = TransformerRec(
        num_codebooks=num_codebooks,
        codebook_size=codebook_size,
        embed_dim=embed_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        max_seq_len=max_seq_len_from_state or 512,
    )
    model.load_state_dict(gen_state)
    print(f"  TransformerRec loaded: {num_layers} layers, d={embed_dim}, "
          f"h={num_heads}")

    # --- Reference model (frozen copy) ---
    ref_model = TransformerRec(
        num_codebooks=num_codebooks,
        codebook_size=codebook_size,
        embed_dim=embed_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        max_seq_len=max_seq_len_from_state or 512,
    )
    ref_model.load_state_dict(model.state_dict())
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False
    print("  Reference model (frozen copy) ready.")

    # --- Preference Alignment Wrapper ---
    policy_wrapper = PreferenceAlignmentWrapper(model, beta=args.beta)
    # Override the lazy-initialized ref_model with our explicitly created one
    policy_wrapper.ref_model = ref_model
    policy_wrapper.to(device)
    ref_model.to(device)

    # --- Build Trie from all catalog semantic IDs ---
    # We need the full set of semantic IDs to build the trie.
    # Try to get them from the id_generator or from saved semantic_ids.pt
    semantic_ids_path = os.path.join(
        os.path.dirname(args.preference_data), "semantic_ids.pt"
    )
    if os.path.exists(semantic_ids_path):
        all_semantic_ids = torch.load(semantic_ids_path, map_location="cpu", weights_only=False)
        print(f"  Loaded {all_semantic_ids.shape[0]} catalog semantic IDs "
              f"from {semantic_ids_path}")
    else:
        # Fallback: generate from RQ-VAE codebook combinations (might be large)
        # Instead, we try to extract from preference data if available
        print("  WARNING: semantic_ids.pt not found; trie may be incomplete. "
              "Generating from preference data only.")
        all_semantic_ids = None

    # --- Load or generate preference data ---
    if args.synthetic_prefs or not os.path.exists(args.preference_data):
        if not os.path.exists(args.preference_data):
            print(f"Preference data not found at {args.preference_data}; "
                  f"generating synthetic data ({args.synthetic_num_samples} samples).")
        else:
            print(f"Generating synthetic preference data "
                  f"({args.synthetic_num_samples} samples).")

        if all_semantic_ids is None:
            # Create dummy semantic IDs if we truly have nothing
            print("  WARNING: no catalog semantic IDs available; generating "
                  "random dummy IDs for synthetic preferences.")
            dummy_n = max(args.synthetic_num_samples * 3, 1000)
            all_semantic_ids = torch.randint(
                0, codebook_size, (dummy_n, num_codebooks), dtype=torch.long
            )

        prefs = generate_synthetic_preference_data(
            all_semantic_ids,
            num_samples=args.synthetic_num_samples,
            seed=args.seed,
        )
        # Save synthetic prefs for reproducibility
        synth_path = os.path.join(args.output_dir, "synthetic_prefs.pt")
        torch.save(prefs, synth_path)
        print(f"  Saved synthetic preferences to {synth_path}")
    else:
        print(f"Loading preference data from {args.preference_data} ...")
        prefs = load_preference_data(args.preference_data)
        print(f"  Loaded {len(prefs)} preference pairs.")

    # --- Train / validation split ---
    rng = torch.Generator()
    rng.manual_seed(args.seed)
    perm = torch.randperm(len(prefs), generator=rng)
    split = int(0.9 * len(prefs))
    train_prefs = [prefs[i] for i in perm[:split].tolist()]
    val_prefs = [prefs[i] for i in perm[split:].tolist()]
    print(f"  Train: {len(train_prefs)} pairs, Val: {len(val_prefs)} pairs")

    # --- Build catalog trie for constrained generation (optional, for eval) ---
    if all_semantic_ids is not None:
        trie = build_trie_from_semantic_ids(all_semantic_ids)
        print(f"  Trie built with {all_semantic_ids.shape[0]} entries.")
    else:
        trie = None

    # --- Trainer ---
    trainer = DPOTrainer(
        policy=policy_wrapper,
        ref_model=ref_model,
        lr=args.lr,
        beta=args.beta,
        alpha=args.alpha,
        device=device,
    )

    # --- Training loop ---
    best_val_loss = float("inf")
    for epoch in range(1, args.num_epochs + 1):
        policy_wrapper.train()
        train_loss = 0.0
        train_acc = 0.0
        train_kl = 0.0
        n_train_batches = 0

        # Shuffle training data
        epoch_indices = torch.randperm(len(train_prefs), generator=rng).tolist()

        for start in range(0, len(train_prefs), args.batch_size):
            batch_indices = epoch_indices[start : start + args.batch_size]
            batch = [train_prefs[i] for i in batch_indices]
            prefix, preferred, rejected = collate_preference_batch(batch, device)

            loss, metrics = trainer.compute_dpo_loss(preferred, rejected, prefix)

            trainer.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                filter(lambda p: p.requires_grad, policy_wrapper.parameters()), 1.0
            )
            trainer.optimizer.step()

            train_loss += metrics["dpo_loss"]
            train_acc += metrics["preference_accuracy"]
            train_kl += metrics["kl_div"]
            n_train_batches += 1

        avg_train_loss = train_loss / max(n_train_batches, 1)
        avg_train_acc = train_acc / max(n_train_batches, 1)
        avg_train_kl = train_kl / max(n_train_batches, 1)

        log_str = (
            f"Epoch {epoch:03d}/{args.num_epochs} | "
            f"train_loss={avg_train_loss:.4f} | "
            f"train_acc={avg_train_acc:.4f} | "
            f"train_kl={avg_train_kl:.4f}"
        )

        # --- Validation ---
        if epoch % args.eval_every == 0 and len(val_prefs) > 0:
            val_metrics = trainer.evaluate(val_prefs, batch_size=args.batch_size)
            log_str += (
                f" | val_loss={val_metrics['eval_dpo_loss']:.4f} | "
                f"val_acc={val_metrics['eval_preference_accuracy']:.4f} | "
                f"val_kl={val_metrics['eval_kl_div']:.4f}"
            )

            # Save best
            if val_metrics["eval_dpo_loss"] < best_val_loss:
                best_val_loss = val_metrics["eval_dpo_loss"]
                ckpt_path = os.path.join(args.output_dir, "alignment_best.pt")
                torch.save(
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "optimizer": trainer.optimizer.state_dict(),
                        "val_loss": val_metrics["eval_dpo_loss"],
                        "config": {
                            "num_codebooks": num_codebooks,
                            "codebook_size": codebook_size,
                            "embed_dim": embed_dim,
                            "num_layers": num_layers,
                            "num_heads": num_heads,
                            "beta": args.beta,
                            "alpha": args.alpha,
                        },
                    },
                    ckpt_path,
                )
                print(f"  [*] Saved best model to {ckpt_path} "
                      f"(val_loss={best_val_loss:.4f})")

        print(log_str)

        # --- Periodic epoch checkpoint ---
        if epoch % args.save_every == 0:
            ckpt_path = os.path.join(
                args.output_dir, f"alignment_epoch_{epoch:03d}.pt"
            )
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": trainer.optimizer.state_dict(),
                    "config": {
                        "num_codebooks": num_codebooks,
                        "codebook_size": codebook_size,
                        "embed_dim": embed_dim,
                        "num_layers": num_layers,
                        "num_heads": num_heads,
                    },
                },
                ckpt_path,
            )
            print(f"  Saved epoch checkpoint to {ckpt_path}")

    # --- Save final model ---
    final_path = os.path.join(args.output_dir, "alignment_final.pt")
    torch.save(
        {
            "epoch": args.num_epochs,
            "model": model.state_dict(),
            "optimizer": trainer.optimizer.state_dict(),
            "config": {
                "num_codebooks": num_codebooks,
                "codebook_size": codebook_size,
                "embed_dim": embed_dim,
                "num_layers": num_layers,
                "num_heads": num_heads,
            },
        },
        final_path,
    )
    print(f"\nTraining complete. Final model saved to {final_path}")
    print(f"Best val loss: {best_val_loss:.4f}")

    # --- Post-alignment evaluation note ---
    print(
        "\nTo evaluate the aligned model, run:\n"
        f"  python evaluate.py --checkpoint {os.path.join(args.output_dir, 'alignment_best.pt')}"
    )


if __name__ == "__main__":
    main()
