"""
Train RQ-VAE (Residual Quantization VAE) for Semantic ID Generation

This is Step 2 in the generative recommendation pipeline:
    Step 1: Train SASRec -> produces item embeddings (item_embedding.weight)
    Step 2: Train RQ-VAE  -> produces discrete semantic IDs for each item
    Step 3: Train autoregressive Transformer -> generates semantic IDs given user history

Correspondence to papers:
    - TIGER: "Each item is assigned a unique multi-codebook semantic ID"
    - OneRec: Uses RQ-VAE to generate hierarchical item tokens
    - The hierarchical semantic ID allows autoregressive generation

Usage:
    # Train from SASRec checkpoint (recommended)
    python train_rqvae.py --sasrec_checkpoint checkpoints/sasrec/sasrec_best.pt

    # Train from pre-saved item embedding file
    python train_rqvae.py --item_emb_file data/item_embeddings.npy

    # Generate synthetic embeddings for testing (no checkpoint needed)
    python train_rqvae.py --num_items 1000 --item_emb_dim 64
"""

import os
import sys
import argparse
import pickle
import json
from typing import Optional, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Local imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.rqvae import RQVAE, SemanticIDGenerator


# =============================================================================
# Utility Functions
# =============================================================================

def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_item_embeddings_from_checkpoint(
    checkpoint_path: str,
    device: torch.device = torch.device("cpu"),
) -> Tuple[np.ndarray, int, int]:
    """
    Load item embeddings from a trained SASRec checkpoint.

    SASRec checkpoints typically store:
        - model_state_dict: contains 'item_embedding.weight' of shape [num_items, hidden_dim]
        - config: model configuration

    Args:
        checkpoint_path: Path to the SASRec checkpoint file (.pt)
        device: Device to load the checkpoint onto

    Returns:
        item_embeddings: numpy array of shape [num_items, item_emb_dim]
        num_items: number of items in the catalog
        item_emb_dim: dimension of each item embedding

    Raises:
        FileNotFoundError: If checkpoint_path does not exist
        KeyError: If checkpoint does not contain item_embedding.weight
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"SASRec checkpoint not found: {checkpoint_path}")

    print(f"Loading item embeddings from SASRec checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Try different possible keys for the model state dict
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif "model" in checkpoint:
        if isinstance(checkpoint["model"], dict):
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint["model"].state_dict()
    else:
        state_dict = checkpoint  # Assume the entire file is the state dict

    # Look for item embedding weight
    item_emb_key = None
    for key in state_dict.keys():
        if "item_embedding" in key and "weight" in key:
            item_emb_key = key
            break

    if item_emb_key is None:
        # Try to find by common naming patterns
        for key in ["item_emb.weight", "item_embedding.weight", "item_embs"]:
            if key in state_dict:
                item_emb_key = key
                break

    if item_emb_key is None:
        available_keys = list(state_dict.keys())[:20]
        raise KeyError(
            f"Could not find item embedding weight in checkpoint. "
            f"Available keys (first 20): {available_keys}"
        )

    item_emb_weight = state_dict[item_emb_key]
    if isinstance(item_emb_weight, nn.Parameter):
        item_emb_weight = item_emb_weight.data

    item_embeddings = item_emb_weight.detach().cpu().numpy()
    num_items, item_emb_dim = item_embeddings.shape

    print(f"  Loaded item embeddings: shape={item_embeddings.shape}")
    print(f"  num_items={num_items}, item_emb_dim={item_emb_dim}")

    return item_embeddings, num_items, item_emb_dim


def load_item_embeddings_from_file(
    embedding_file: str,
    device: torch.device = torch.device("cpu"),
) -> Tuple[np.ndarray, int, int]:
    """
    Load item embeddings from a saved .npy or .pt file.

    Args:
        embedding_file: Path to .npy (numpy array) or .pt (torch tensor) file
        device: Device for loading (only relevant for .pt files)

    Returns:
        item_embeddings: numpy array of shape [num_items, item_emb_dim]
        num_items: number of items
        item_emb_dim: embedding dimension
    """
    if not os.path.exists(embedding_file):
        raise FileNotFoundError(f"Embedding file not found: {embedding_file}")

    print(f"Loading item embeddings from file: {embedding_file}")

    if embedding_file.endswith(".npy"):
        item_embeddings = np.load(embedding_file)
    elif embedding_file.endswith(".pt") or embedding_file.endswith(".pth"):
        tensor = torch.load(embedding_file, map_location=device, weights_only=False)
        if isinstance(tensor, torch.Tensor):
            item_embeddings = tensor.detach().cpu().numpy()
        elif isinstance(tensor, np.ndarray):
            item_embeddings = tensor
        else:
            raise ValueError(f"Unexpected tensor type: {type(tensor)}")
    else:
        raise ValueError(
            f"Unsupported file format: {embedding_file}. "
            f"Use .npy (numpy) or .pt/.pth (torch)."
        )

    if item_embeddings.ndim != 2:
        raise ValueError(
            f"Expected 2D array [num_items, emb_dim], got shape {item_embeddings.shape}"
        )

    num_items, item_emb_dim = item_embeddings.shape
    print(f"  Loaded item embeddings: shape={item_embeddings.shape}")

    return item_embeddings, num_items, item_emb_dim


def generate_synthetic_item_embeddings(
    num_items: int,
    item_emb_dim: int,
    seed: int = 42,
    cluster_structure: bool = True,
) -> Tuple[np.ndarray, int, int]:
    """
    Generate synthetic item embeddings for testing when no SASRec checkpoint exists.

    This creates realistic-looking item embeddings with optional cluster structure
    to simulate the kind of embeddings a trained SASRec model would produce.

    Args:
        num_items: Number of items to generate embeddings for
        item_emb_dim: Dimension of each item embedding
        seed: Random seed for reproducibility
        cluster_structure: If True, embed items in clusters (more realistic).
                          If False, pure random normal.

    Returns:
        item_embeddings: numpy array of shape [num_items, item_emb_dim]
        num_items: same as input
        item_emb_dim: same as input

    The cluster_structure option creates embeddings where items within the same
    cluster are closer together in embedding space. This helps test whether the
    RQ-VAE learns meaningful hierarchical semantic IDs (items in the same cluster
    should share prefix codes in their semantic IDs).
    """
    print(f"Generating synthetic item embeddings: num_items={num_items}, dim={item_emb_dim}")
    print(f"  Cluster structure: {cluster_structure}")

    rng = np.random.RandomState(seed)

    if cluster_structure:
        # Create cluster centers, then sample items around them
        # This simulates items belonging to categories/genres
        num_clusters = max(num_items // 20, 5)  # ~20 items per cluster on average
        cluster_centers = rng.randn(num_clusters, item_emb_dim)

        # Assign each item to a cluster (with some items shared across clusters)
        cluster_assignments = rng.randint(0, num_clusters, size=num_items)

        # Sample from cluster centers with noise
        noise_scale = 0.3
        item_embeddings = np.zeros((num_items, item_emb_dim))
        for i in range(num_items):
            center = cluster_centers[cluster_assignments[i]]
            item_embeddings[i] = center + noise_scale * rng.randn(item_emb_dim)

        # Normalize embeddings (typical for learned embeddings)
        norms = np.linalg.norm(item_embeddings, axis=1, keepdims=True)
        item_embeddings = item_embeddings / (norms + 1e-8)

        print(f"  Generated {num_clusters} cluster centers with ~{num_items // num_clusters} items each")
    else:
        # Pure random normal (no structure)
        item_embeddings = rng.randn(num_items, item_emb_dim).astype(np.float32)
        # Normalize
        norms = np.linalg.norm(item_embeddings, axis=1, keepdims=True)
        item_embeddings = item_embeddings / (norms + 1e-8)

    print(f"  Synthetic embeddings shape: {item_embeddings.shape}")
    return item_embeddings, num_items, item_emb_dim


# =============================================================================
# Training Function
# =============================================================================

def train_rqvae(
    item_embeddings: np.ndarray,
    args,
    device: torch.device,
) -> Tuple[SemanticIDGenerator, Dict]:
    """
    Train the RQ-VAE model on item embeddings.

    Args:
        item_embeddings: numpy array of shape [num_items, item_emb_dim]
        args: argparse namespace with training hyperparameters
        device: torch device to train on

    Returns:
        generator: Trained SemanticIDGenerator
        history: Training history (losses, metrics per epoch)
    """
    num_items, item_emb_dim = item_embeddings.shape

    print("\n" + "=" * 60)
    print("Initializing RQ-VAE Model")
    print("=" * 60)
    print(f"  Item embedding dim: {item_emb_dim}")
    print(f"  Latent dim: {args.latent_dim}")
    print(f"  Num codebooks: {args.num_codebooks}")
    print(f"  Codebook size: {args.codebook_size}")
    print(f"  Codebook dim: {args.codebook_dim}")
    print(f"  Hidden dims: {args.hidden_dims}")
    print(f"  Commitment cost: {args.commitment_cost}")
    print(f"  Total semantic ID space: {args.codebook_size ** args.num_codebooks}")
    print(f"  Device: {device}")

    # Create the SemanticIDGenerator (wraps RQVAE)
    generator = SemanticIDGenerator(
        item_emb_dim=item_emb_dim,
        latent_dim=args.latent_dim,
        num_codebooks=args.num_codebooks,
        codebook_size=args.codebook_size,
        codebook_dim=args.codebook_dim,
        encoder_hidden_dims=args.hidden_dims,
        decoder_hidden_dims=args.hidden_dims[::-1],  # mirror encoder by default
        commitment_cost=args.commitment_cost,
        use_ema=True,
        ema_decay=0.99,
        dropout=args.dropout,
    ).to(device)

    # Count model parameters
    total_params = sum(p.numel() for p in generator.parameters())
    trainable_params = sum(p.numel() for p in generator.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    # Optimizer (only optimize non-EMA parameters; EMA buffers update internally)
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, generator.parameters()),
        lr=args.lr,
        betas=(0.9, 0.999),
    )

    # Learning rate scheduler (optional cosine annealing)
    if args.use_lr_scheduler:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.num_epochs, eta_min=args.lr * 0.01
        )
    else:
        scheduler = None

    # Convert embeddings to torch tensor
    item_emb_tensor = torch.tensor(item_embeddings, dtype=torch.float32).to(device)

    # Create DataLoader
    dataset = TensorDataset(item_emb_tensor)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )

    # Training history
    history = {
        "epoch": [],
        "recon_loss": [],
        "commitment_loss": [],
        "codebook_loss": [],
        "total_loss": [],
        "codebook_usage": [],
        "mse": [],
        "cosine_sim": [],
        "recon_accuracy": [],
    }

    best_loss = float("inf")

    print("\n" + "=" * 60)
    print("Starting Training")
    print("=" * 60)

    for epoch in range(1, args.num_epochs + 1):
        generator.train()
        epoch_recon_loss = 0.0
        epoch_commit_loss = 0.0
        epoch_codebook_loss = 0.0
        epoch_total_loss = 0.0
        num_batches = 0

        for batch in dataloader:
            batch_emb = batch[0].to(device)  # [batch, item_emb_dim]

            optimizer.zero_grad()

            # Forward pass
            indices, z_q, x_recon, total_loss, loss_dict = generator(batch_emb)

            # Backward pass
            total_loss.backward()

            # Gradient clipping (important for VQ-VAE stability)
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    filter(lambda p: p.requires_grad, generator.parameters()),
                    args.grad_clip,
                )

            optimizer.step()

            # Accumulate losses
            epoch_recon_loss += loss_dict["recon_loss"].item()
            epoch_commit_loss += loss_dict["commitment_loss"].item()
            epoch_codebook_loss += loss_dict["codebook_loss"].item()
            epoch_total_loss += total_loss.item()
            num_batches += 1

        # Average losses
        avg_recon_loss = epoch_recon_loss / num_batches
        avg_commit_loss = epoch_commit_loss / num_batches
        avg_codebook_loss = epoch_codebook_loss / num_batches
        avg_total_loss = epoch_total_loss / num_batches

        # LR scheduler step
        if scheduler is not None:
            scheduler.step()

        # ------------------------------------------------------------------
        # Epoch-level metrics (every args.log_every epochs or at the end)
        # ------------------------------------------------------------------
        log_this_epoch = (epoch % args.log_every == 0) or (epoch == 1) or (epoch == args.num_epochs)

        if log_this_epoch:
            generator.eval()

            # Compute reconstruction metrics on full dataset (in batches if large)
            with torch.no_grad():
                all_recon = []
                all_original = []
                for batch in dataloader:
                    batch_emb = batch[0].to(device)
                    _, _, x_recon, _, _ = generator(batch_emb)
                    all_recon.append(x_recon.cpu())
                    all_original.append(batch_emb.cpu())
                all_recon = torch.cat(all_recon, dim=0)
                all_original = torch.cat(all_original, dim=0)

                # MSE
                mse = F.mse_loss(all_recon, all_original).item()

                # Cosine similarity
                orig_norm = F.normalize(all_original, dim=-1)
                recon_norm = F.normalize(all_recon, dim=-1)
                cosine_sim = (orig_norm * recon_norm).sum(dim=-1).mean().item()

                # Reconstruction accuracy (cosine similarity > threshold)
                per_item_cosine = (orig_norm * recon_norm).sum(dim=-1)
                recon_accuracy = (per_item_cosine > args.recon_threshold).float().mean().item()

            # Codebook usage
            usage_dict = generator.get_codebook_usage()
            codebook_usage = usage_dict["utilization"].cpu().tolist()
            avg_usage = np.mean(codebook_usage)

            # Update history
            history["epoch"].append(epoch)
            history["recon_loss"].append(avg_recon_loss)
            history["commitment_loss"].append(avg_commit_loss)
            history["codebook_loss"].append(avg_codebook_loss)
            history["total_loss"].append(avg_total_loss)
            history["codebook_usage"].append(codebook_usage)
            history["mse"].append(mse)
            history["cosine_sim"].append(cosine_sim)
            history["recon_accuracy"].append(recon_accuracy)

            # Log
            print(
                f"Epoch [{epoch:4d}/{args.num_epochs}]  "
                f"Loss: {avg_total_loss:.6f}  "
                f"Recon: {avg_recon_loss:.6f}  "
                f"Commit: {avg_commit_loss:.6f}  "
                f"Codebook: {avg_codebook_loss:.6f}  "
                f"|  "
                f"MSE: {mse:.6f}  "
                f"Cosine: {cosine_sim:.4f}  "
                f"Acc@{args.recon_threshold}: {recon_accuracy:.4f}  "
                f"|  "
                f"Usage: {[f'{u:.2f}' for u in codebook_usage]}  "
                f"(avg: {avg_usage:.2f})"
            )

        # Save checkpoint
        if avg_total_loss < best_loss:
            best_loss = avg_total_loss
            save_checkpoint(
                generator=generator,
                optimizer=optimizer,
                epoch=epoch,
                history=history,
                output_dir=args.output_dir,
                filename="rqvae_best.pt",
                item_embeddings=item_embeddings,
                args=args,
            )
            print(f"  -> New best model saved (loss: {best_loss:.6f})")

        # Save periodic checkpoint
        if epoch % args.save_every == 0:
            save_checkpoint(
                generator=generator,
                optimizer=optimizer,
                epoch=epoch,
                history=history,
                output_dir=args.output_dir,
                filename=f"rqvae_epoch_{epoch}.pt",
                item_embeddings=item_embeddings,
                args=args,
            )
            print(f"  -> Periodic checkpoint saved (epoch {epoch})")

    print("\n" + "=" * 60)
    print("Training Complete")
    print("=" * 60)
    print(f"  Best loss: {best_loss:.6f}")

    # Load best model
    best_path = os.path.join(args.output_dir, "rqvae_best.pt")
    if os.path.exists(best_path):
        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        generator.load_state_dict(checkpoint["model_state_dict"])
        print(f"  Loaded best model from {best_path}")

    return generator, history


# =============================================================================
# Checkpoint Saving
# =============================================================================

@torch.no_grad()
def save_checkpoint(
    generator: SemanticIDGenerator,
    optimizer: optim.Optimizer,
    epoch: int,
    history: Dict,
    output_dir: str,
    filename: str,
    item_embeddings: np.ndarray,
    args,
) -> None:
    """
    Save a training checkpoint.

    Checkpoint format:
        {
            'epoch': int,
            'model_state_dict': generator.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'semantic_ids': np.ndarray of shape [num_items, num_codebooks],
            'codebook_usage': list of float (per-codebook utilization),
            'item_embeddings': original item embeddings (for reference),
            'metrics': dict of training metrics,
            'args': training arguments (for reproducibility),
        }
    """
    os.makedirs(output_dir, exist_ok=True)

    # Generate semantic IDs for all items (encode)
    device = next(generator.parameters()).device
    item_emb_tensor = torch.tensor(item_embeddings, dtype=torch.float32).to(device)
    semantic_ids = generator.encode(item_emb_tensor).cpu().numpy()

    # Get codebook usage
    usage_dict = generator.get_codebook_usage()
    codebook_usage = usage_dict["utilization"].cpu().tolist()

    # Compute current reconstruction metrics
    recon_metrics = generator.compute_reconstruction_accuracy(item_emb_tensor)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": generator.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "semantic_ids": semantic_ids,
        "codebook_usage": codebook_usage,
        "item_embeddings": item_embeddings,
        "metrics": {
            "recon_mse": recon_metrics["mse"],
            "cosine_sim": recon_metrics["cosine_sim"],
            "recon_accuracy": recon_metrics["accuracy_at_threshold"],
        },
        "history": history,
        "args": vars(args) if not isinstance(args, dict) else args,
    }

    path = os.path.join(output_dir, filename)
    torch.save(checkpoint, path)


# =============================================================================
# Semantic ID Generation and Saving
# =============================================================================

@torch.no_grad()
def generate_and_save_semantic_ids(
    generator: SemanticIDGenerator,
    item_embeddings: np.ndarray,
    output_dir: str,
    args,
) -> Tuple[np.ndarray, Dict]:
    """
    Generate semantic IDs for all items and save them.

    Output files:
        - semantic_ids.npy: numpy array [num_items, num_codebooks] (int)
        - semantic_ids.pkl: pickled list of lists (more readable)
        - semantic_id_to_items.json: mapping from semantic ID string to list of item indices
        - codebook_usage.json: per-codebook utilization statistics

    Returns:
        semantic_ids: numpy array [num_items, num_codebooks]
        id_to_items: dict mapping semantic ID string to list of item indices
    """
    print("\n" + "=" * 60)
    print("Generating Semantic IDs for All Items")
    print("=" * 60)

    device = next(generator.parameters()).device
    item_emb_tensor = torch.tensor(item_embeddings, dtype=torch.float32).to(device)

    # Encode all items to semantic IDs
    semantic_ids = generator.encode(item_emb_tensor).cpu().numpy()  # [num_items, num_codebooks]
    num_items, num_codebooks = semantic_ids.shape

    print(f"  Generated semantic IDs: shape={semantic_ids.shape}")

    # Save as numpy
    np.save(os.path.join(output_dir, "semantic_ids.npy"), semantic_ids)
    print(f"  Saved semantic_ids.npy")

    # Save as pickle (more readable for debugging)
    semantic_ids_list = semantic_ids.tolist()  # List[List[int]]
    with open(os.path.join(output_dir, "semantic_ids.pkl"), "wb") as f:
        pickle.dump(semantic_ids_list, f)
    print(f"  Saved semantic_ids.pkl")

    # Build semantic ID -> item mapping
    # One semantic ID may map to multiple items (collisions)
    id_to_items: Dict[str, List[int]] = {}
    for item_idx, sid in enumerate(semantic_ids_list):
        sid_key = ",".join(map(str, sid))  # e.g., "42,178,231"
        if sid_key not in id_to_items:
            id_to_items[sid_key] = []
        id_to_items[sid_key].append(item_idx)

    # Count collisions
    num_unique_ids = len(id_to_items)
    collisions = sum(1 for items in id_to_items.values() if len(items) > 1)
    max_collision_size = max(len(items) for items in id_to_items.values()) if id_to_items else 0

    print(f"  Total items: {num_items}")
    print(f"  Unique semantic IDs: {num_unique_ids}")
    print(f"  Collisions (ID shared by >1 item): {collisions}")
    print(f"  Max collision group size: {max_collision_size}")
    print(f"  Collision rate: {collisions / num_unique_ids * 100:.2f}% of IDs, "
          f"{1 - num_unique_ids / num_items * 100:.2f}% of items")

    # Save ID -> items mapping
    # Use JSON for human readability (IDs are short enough)
    # For large catalogs, use pickle instead
    if num_unique_ids < 1_000_000:
        with open(os.path.join(output_dir, "semantic_id_to_items.json"), "w") as f:
            json.dump(id_to_items, f)
        print(f"  Saved semantic_id_to_items.json")
    else:
        with open(os.path.join(output_dir, "semantic_id_to_items.pkl"), "wb") as f:
            pickle.dump(id_to_items, f)
        print(f"  Saved semantic_id_to_items.pkl (large catalog)")

    # Save codebook usage
    usage_dict = generator.get_codebook_usage()
    usage_info = {
        "utilization_per_codebook": usage_dict["utilization"].cpu().tolist(),
        "num_codebooks": generator.num_codebooks,
        "codebook_size": generator.codebook_size,
        "total_possible_ids": generator.codebook_size ** generator.num_codebooks,
        "num_unique_ids_used": num_unique_ids,
    }
    with open(os.path.join(output_dir, "codebook_usage.json"), "w") as f:
        json.dump(usage_info, f, indent=2)
    print(f"  Saved codebook_usage.json")

    return semantic_ids, id_to_items


# =============================================================================
# Plotting Utilities
# =============================================================================

def plot_training_history(history: Dict, output_dir: str) -> None:
    """
    Plot training curves and save to output_dir.

    Plots:
        1. Loss curves (recon, commitment, codebook, total)
        2. Codebook usage over time (per codebook)
        3. Reconstruction metrics (MSE, cosine similarity, accuracy)
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  Warning: matplotlib not installed. Skipping plots.")
        return

    os.makedirs(output_dir, exist_ok=True)
    epochs = history["epoch"]

    # Figure 1: Loss curves
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("RQ-VAE Training History", fontsize=14)

    # Total + reconstruction loss
    ax = axes[0, 0]
    ax.plot(epochs, history["total_loss"], label="Total Loss", linewidth=2)
    ax.plot(epochs, history["recon_loss"], label="Recon Loss", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Total and Reconstruction Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Commitment + codebook loss
    ax = axes[0, 1]
    ax.plot(epochs, history["commitment_loss"], label="Commitment Loss", linewidth=2)
    ax.plot(epochs, history["codebook_loss"], label="Codebook Loss", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Commitment and Codebook Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Codebook usage (per codebook)
    ax = axes[1, 0]
    codebook_usage = np.array(history["codebook_usage"])  # [num_log_epochs, num_codebooks]
    if len(codebook_usage) > 0:
        for cb_idx in range(codebook_usage.shape[1]):
            ax.plot(epochs, codebook_usage[:, cb_idx], label=f"Codebook {cb_idx}", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Utilization (0-1)")
    ax.set_title("Codebook Usage Over Time")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])

    # Reconstruction metrics
    ax = axes[1, 1]
    if "mse" in history and len(history["mse"]) > 0:
        ax2 = ax.twinx()
        ax.plot(epochs, history["mse"], label="MSE", color="blue", linewidth=2)
        ax2.plot(epochs, history["cosine_sim"], label="Cosine Sim", color="red", linewidth=2)
        ax.set_ylabel("MSE", color="blue")
        ax2.set_ylabel("Cosine Similarity", color="red")
        ax.set_title("Reconstruction Quality")
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No reconstruction metrics logged", ha="center", va="center")
        ax.set_title("Reconstruction Quality (no data)")

    plt.tight_layout()
    plot_path = os.path.join(output_dir, "training_history.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved training plot: {plot_path}")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Train RQ-VAE for Semantic ID Generation (Step 2 in generative rec pipeline)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data arguments
    parser.add_argument(
        "--sasrec_checkpoint",
        type=str,
        default="checkpoints/sasrec/sasrec_best.pt",
        help="Path to SASRec checkpoint (contains item_embedding.weight)",
    )
    parser.add_argument(
        "--item_emb_file",
        type=str,
        default=None,
        help="Path to item embeddings file (.npy or .pt), alternative to --sasrec_checkpoint",
    )
    parser.add_argument(
        "--num_items",
        type=int,
        default=1000,
        help="Number of items (for synthetic data generation if no checkpoint/file given)",
    )
    parser.add_argument(
        "--item_emb_dim",
        type=int,
        default=64,
        help="Item embedding dimension (for synthetic data, ignored if loading from file)",
    )
    parser.add_argument(
        "--no_cluster_structure",
        action="store_true",
        help="Disable cluster structure in synthetic embeddings (pure random)",
    )

    # Model arguments
    parser.add_argument(
        "--latent_dim",
        type=int,
        default=256,
        help="Latent dimension (bottleneck size)",
    )
    parser.add_argument(
        "--num_codebooks",
        type=int,
        default=3,
        help="Number of residual codebooks (length of semantic ID)",
    )
    parser.add_argument(
        "--codebook_size",
        type=int,
        default=256,
        help="Size of each codebook (values per position in semantic ID)",
    )
    parser.add_argument(
        "--codebook_dim",
        type=int,
        default=256,
        help="Dimension per codebook entry (must equal latent_dim for RQ-VAE)",
    )
    parser.add_argument(
        "--hidden_dims",
        type=str,
        default="512,512",
        help="Encoder/decoder hidden dimensions (comma-separated ints)",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="Dropout rate for encoder/decoder MLPs",
    )

    # Training arguments
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--num_epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument(
        "--commitment_cost",
        type=float,
        default=0.25,
        help="Commitment cost (beta) for VQ loss",
    )
    parser.add_argument(
        "--grad_clip",
        type=float,
        default=1.0,
        help="Gradient clipping norm (0 to disable)",
    )
    parser.add_argument(
        "--use_lr_scheduler",
        action="store_true",
        help="Use cosine annealing LR scheduler",
    )

    # Logging / checkpointing
    parser.add_argument(
        "--output_dir",
        type=str,
        default="checkpoints/rqvae",
        help="Directory to save checkpoints and outputs",
    )
    parser.add_argument(
        "--log_every",
        type=int,
        default=5,
        help="Log metrics every N epochs",
    )
    parser.add_argument(
        "--save_every",
        type=int,
        default=20,
        help="Save periodic checkpoint every N epochs",
    )
    parser.add_argument(
        "--recon_threshold",
        type=float,
        default=0.9,
        help="Cosine similarity threshold for reconstruction accuracy",
    )
    parser.add_argument(
        "--no_plot",
        action="store_true",
        help="Disable training plot generation (skip matplotlib)",
    )

    # Misc
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to train on (auto-detect if not specified)",
    )

    args = parser.parse_args()

    # Parse hidden_dims
    args.hidden_dims = [int(x) for x in args.hidden_dims.split(",") if x.strip()]

    # Set seed
    set_seed(args.seed)

    # Device
    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    # =========================================================================
    # Load / Generate Item Embeddings
    # =========================================================================
    item_embeddings = None
    num_items = args.num_items
    item_emb_dim = args.item_emb_dim

    # Priority: 1) SASRec checkpoint, 2) item_emb_file, 3) synthetic
    if args.sasrec_checkpoint is not None and os.path.exists(args.sasrec_checkpoint):
        try:
            item_embeddings, num_items, item_emb_dim = load_item_embeddings_from_checkpoint(
                args.sasrec_checkpoint, device
            )
        except Exception as e:
            print(f"  Warning: Failed to load SASRec checkpoint: {e}")
            print(f"  Falling back to synthetic data generation.")

    if item_embeddings is None and args.item_emb_file is not None:
        try:
            item_embeddings, num_items, item_emb_dim = load_item_embeddings_from_file(
                args.item_emb_file, device
            )
        except Exception as e:
            print(f"  Warning: Failed to load embedding file: {e}")
            print(f"  Falling back to synthetic data generation.")

    if item_embeddings is None:
        item_embeddings, num_items, item_emb_dim = generate_synthetic_item_embeddings(
            num_items=num_items,
            item_emb_dim=item_emb_dim,
            seed=args.seed,
            cluster_structure=not args.no_cluster_structure,
        )

    print(f"\nFinal data: {num_items} items, embedding dim={item_emb_dim}")

    # Validate embedding dimension against codebook_dim
    if args.codebook_dim != args.latent_dim:
        print(
            f"  Warning: codebook_dim ({args.codebook_dim}) != latent_dim ({args.latent_dim}). "
            f"RQ-VAE requires them equal for residual summation. Setting codebook_dim = latent_dim."
        )
        args.codebook_dim = args.latent_dim

    # =========================================================================
    # Train RQ-VAE
    # =========================================================================
    generator, history = train_rqvae(item_embeddings, args, device)

    # =========================================================================
    # Generate and Save Semantic IDs
    # =========================================================================
    os.makedirs(args.output_dir, exist_ok=True)
    semantic_ids, id_to_items = generate_and_save_semantic_ids(
        generator, item_embeddings, args.output_dir, args
    )

    # =========================================================================
    # Save Training History
    # =========================================================================
    history_path = os.path.join(args.output_dir, "training_history.json")
    # Convert numpy arrays to lists for JSON serialization
    history_json = {}
    for key, val in history.items():
        if isinstance(val, list) and len(val) > 0 and hasattr(val[0], "tolist"):
            history_json[key] = [v.tolist() if hasattr(v, "tolist") else v for v in val]
        else:
            history_json[key] = val
    with open(history_path, "w") as f:
        json.dump(history_json, f, indent=2)
    print(f"  Saved training history: {history_path}")

    # =========================================================================
    # Plot Training Curves
    # =========================================================================
    if not args.no_plot:
        plot_training_history(history, args.output_dir)

    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Output directory: {args.output_dir}")
    print(f"  Items: {num_items}")
    print(f"  Item embedding dim: {item_emb_dim}")
    print(f"  Semantic ID shape: [{num_items}, {args.num_codebooks}]")
    print(f"  ID space: {args.codebook_size}^{args.num_codebooks} = {args.codebook_size ** args.num_codebooks}")
    print(f"  Unique IDs: {len(id_to_items)}")
    print(f"  Files generated:")
    for f in sorted(os.listdir(args.output_dir)):
        fp = os.path.join(args.output_dir, f)
        size_mb = os.path.getsize(fp) / (1024 * 1024)
        print(f"    {f} ({size_mb:.2f} MB)")
    print("\nNext step: Train the autoregressive Transformer on semantic IDs")
    print("  python train_transformer.py --rqvae_checkpoint checkpoints/rqvae/rqvae_best.pt")


if __name__ == "__main__":
    main()
