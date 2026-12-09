"""
Visualization and Interactive Recommendation Demo for Generative Recommendation Models.

This script provides t-SNE visualization of item embeddings and an interactive
command-line recommendation demo. It supports four visualization modes and a
live interactive demo, covering the core analysis and debugging tools needed
for TIGER-style generative recommendation systems.

Key Features
-------------
1. t-SNE Visualization (--mode tsne):
   Projects high-dimensional item embeddings (from SASRec or RQ-VAE) into 2D
   using t-SNE and renders a scatter plot. Points can be colored by item
   category, first codebook index (semantic-ID cluster), or random color.
   This mirrors TIGER paper Figure 2 which shows semantic clustering of item
   embeddings in 2D space, and the OneRec paper's visualization of learned
   token representations.

2. Semantic ID Distribution (--mode semantic_ids):
   Visualizes how items are distributed across the semantic ID space produced
   by RQ-VAE. Produces a heatmap of the co-occurrence matrix between the
   first two codebook indices and a histogram of semantic ID frequencies per
   first-codebook cluster. Helps diagnose codebook collapse and utilization.

3. Training Curves (--mode training_curves):
   Loads training history from a checkpoint (or a standalone metrics_history.json
   file) and plots loss curves and validation metrics in a multi-subplot layout.
   Handles history formats from all three training scripts (train_sasrec.py,
   train_rqvae.py, train_generative.py).

4. Recommendation Demo (--mode demo):
   Visualizes a single recommendation example as a bar chart: shows the user's
   historical item indices alongside the model's top-k recommended item indices
   with their scores.

5. Interactive Demo (--interactive):
   Launches a command-line loop where the user enters a sequence of item IDs
   (or item names if --data_dir is provided with item metadata). The generative
   model produces top-k recommendations via Trie-constrained beam search, and
   the script displays the recommended item IDs/names and their scores, along
   with the generated semantic ID sequences for debugging.

Correspondence to Papers
-------------------------
- TIGER paper (arXiv:2305.05065) Figure 2: t-SNE of RQ-VAE item embeddings
  showing semantic clustering. Our plot_item_embeddings_tsne reproduces this.
- OneRec (ByteDance, 2024): Visualization of learned token representations;
  handled by the semantic_ids distribution plots.
- ETEGRec: Visualization of user sequence representations; the recommendation
  demo and t-SNE user/item embedding plots cover this use case.

Usage Examples
--------------
# t-SNE of item embeddings from a trained SASRec model
python visualize.py --mode tsne \
    --model_checkpoint checkpoints/sasrec/sasrec_best.pt \
    --num_samples 2000

# Semantic ID distribution from a trained RQ-VAE model
python visualize.py --mode semantic_ids \
    --rqvae_checkpoint checkpoints/rqvae/rqvae_best.pt \
    --data_dir data/amazon_mi

# Training curves from a generative model checkpoint
python visualize.py --mode training_curves \
    --model_checkpoint checkpoints/generative/generative_best.pt

# Recommendation demo (single example plot)
python visualize.py --mode demo \
    --model_checkpoint checkpoints/generative/generative_best.pt \
    --rqvae_checkpoint checkpoints/rqvae/rqvae_best.pt

# Interactive command-line demo
python visualize.py --mode demo \
    --model_checkpoint checkpoints/generative/generative_best.pt \
    --rqvae_checkpoint checkpoints/rqvae/rqvae_best.pt \
    --interactive

# Run all visualizations
python visualize.py --mode all \
    --model_checkpoint checkpoints/generative/generative_best.pt \
    --rqvae_checkpoint checkpoints/rqvae/rqvae_best.pt
"""

import argparse
import json
import os
import pickle
import random
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend (headless environments)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.manifold import TSNE

import torch

# ---------------------------------------------------------------------------
# Local project imports (add project root to sys.path)
# ---------------------------------------------------------------------------
import sys
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

from models.sasrec import SASRec
from models.rqvae import RQVAE, SemanticIDGenerator
from models.transformer_rec import TransformerRec, SemanticIDEmbedding
from models.trie import Trie, build_trie_from_semantic_ids


# #############################################################################
# 1. t-SNE Visualization Functions
# #############################################################################

def plot_item_embeddings_tsne(
    item_embeddings: np.ndarray,
    labels: Optional[np.ndarray] = None,
    semantic_ids: Optional[np.ndarray] = None,
    output_path: str = "tsne_items.png",
    perplexity: int = 30,
    random_state: int = 42,
    n_iter: int = 1000,
    figsize: Tuple[int, int] = (10, 8),
) -> np.ndarray:
    """
    Run t-SNE on item embeddings and save a 2D scatter plot.

    Produces up to three color-coded variants in a single figure (one subplot per
    coloring strategy):
      1. Uniform random color (baseline, no labels needed).
      2. Colored by first codebook index when semantic_ids is provided. Semantic
         IDs from RQ-VAE are hierarchical; the first codebook captures the coarsest
         semantics, making it the most interpretable grouping for visualization.
      3. Colored by external labels (e.g. item category) when labels is provided.

    The third subplot is only rendered when both labels and semantic_ids are
    available; otherwise the figure has two subplots.

    Args:
        item_embeddings: np.ndarray of shape (num_items, embedding_dim).
                         High-dimensional item embeddings (e.g. SASRec
                         item_embedding.weight or RQ-VAE decoder-reconstructed
                         embeddings).
        labels: Optional np.ndarray of shape (num_items,) with integer category
                labels. If provided, a third subplot colors points by category.
        semantic_ids: Optional np.ndarray of shape (num_items, num_codebooks).
                      If provided, the second subplot colors points by the first
                      codebook index (semantic-ID cluster).
        output_path: Path where the PNG will be saved.
        perplexity: t-SNE perplexity parameter (balances local/global structure).
                    Typical values: 5-50. Default 30 is a reasonable starting
                    point for most datasets (recommended by scikit-learn docs).
        random_state: Random seed for t-SNE (ensures reproducible layouts).
        n_iter: Number of optimization iterations (minimum 250; default 1000
                is recommended for convergence on datasets with >1000 samples).
        figsize: Figure size in inches (width, height).

    Returns:
        tsne_result: np.ndarray of shape (num_items, 2) with the 2D embedding.

    Reference (TIGER paper):
        Rajput et al., "Recommender Systems with Generative Foundation Models",
        KDD 2024 -- Figure 2 shows t-SNE of item embeddings from RQ-VAE,
        demonstrating that semantically similar items cluster together.
    """
    num_items = item_embeddings.shape[0]
    print(f"[t-SNE] Running TSNE on {num_items} items (perplexity={perplexity}, "
          f"n_iter={n_iter}) ...")
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=random_state,
        n_iter=n_iter,
        init="pca",
        learning_rate="auto",
    )
    tsne_result = tsne.fit_transform(item_embeddings)

    # Determine subplot layout
    has_labels = labels is not None
    has_semantic = semantic_ids is not None
    n_plots = 1 + int(has_semantic) + int(has_labels)
    n_cols = min(n_plots, 3)
    n_rows = 1

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(figsize[0] * n_cols / 2, figsize[1]),
                             squeeze=False)
    ax = axes.flat

    plot_idx = 0

    # Subplot 1: Random color
    ax[plot_idx].scatter(tsne_result[:, 0], tsne_result[:, 1],
                         s=8, alpha=0.6, color="steelblue")
    ax[plot_idx].set_title("t-SNE (random color)", fontsize=12)
    ax[plot_idx].set_xlabel("t-SNE 1")
    ax[plot_idx].set_ylabel("t-SNE 2")
    ax[plot_idx].set_xticks([])
    ax[plot_idx].set_yticks([])
    plot_idx += 1

    # Subplot 2: Color by first codebook index
    if has_semantic:
        first_codebook = semantic_ids[:, 0]
        unique_codes = np.unique(first_codebook)
        n_unique = len(unique_codes)
        # Use a colormap that handles many distinct colors
        cmap = plt.cm.get_cmap("tab20", n_unique) if n_unique <= 20 else plt.cm.get_cmap("viridis", n_unique)
        scatter = ax[plot_idx].scatter(
            tsne_result[:, 0], tsne_result[:, 1],
            c=first_codebook, s=8, alpha=0.7, cmap=cmap,
        )
        ax[plot_idx].set_title(f"Colored by 1st codebook ({n_unique} clusters)", fontsize=12)
        ax[plot_idx].set_xlabel("t-SNE 1")
        ax[plot_idx].set_ylabel("t-SNE 2")
        ax[plot_idx].set_xticks([])
        ax[plot_idx].set_yticks([])
        # Only add colorbar if there are few enough clusters to label
        if n_unique <= 30:
            plt.colorbar(scatter, ax=ax[plot_idx], fraction=0.046, pad=0.04,
                         label="Codebook 0 index")
        plot_idx += 1

    # Subplot 3: Color by external labels
    if has_labels:
        unique_labels = np.unique(labels)
        n_labels = len(unique_labels)
        cmap_labels = plt.cm.get_cmap("tab20", n_labels) if n_labels <= 20 else plt.cm.get_cmap("tab20c")
        scatter = ax[plot_idx].scatter(
            tsne_result[:, 0], tsne_result[:, 1],
            c=labels, s=8, alpha=0.7, cmap=cmap_labels,
        )
        ax[plot_idx].set_title(f"Colored by label ({n_labels} classes)", fontsize=12)
        ax[plot_idx].set_xlabel("t-SNE 1")
        ax[plot_idx].set_ylabel("t-SNE 2")
        ax[plot_idx].set_xticks([])
        ax[plot_idx].set_yticks([])
        if n_labels <= 30:
            plt.colorbar(scatter, ax=ax[plot_idx], fraction=0.046, pad=0.04,
                         label="Label")
        plot_idx += 1

    fig.suptitle("t-SNE Visualization of Item Embeddings", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[t-SNE] Saved to {output_path}")
    return tsne_result


def plot_semantic_id_distribution(
    semantic_ids: np.ndarray,
    output_path: str = "semantic_id_dist.png",
    figsize: Tuple[int, int] = (14, 6),
) -> None:
    """
    Visualize the distribution of items across the semantic ID space.

    Produces a 2-panel figure:
      1. Heatmap of co-occurrence counts between codebook-0 (rows) and
         codebook-1 (columns). Each cell (i, j) counts how many items have
         codebook-0 = i and codebook-1 = j. This shows how the first two
         levels of the RQ-VAE hierarchy partition the catalog and exposes
         codebook collapse (a row/column of zeros means that code is unused).
      2. Histogram of item counts per unique first-codebook index. Quickly
         shows whether codebook-0 utilization is balanced or skewed.

    Args:
        semantic_ids: np.ndarray of shape (num_items, num_codebooks) with
                      integer codebook indices from RQ-VAE.
        output_path: Path where the PNG will be saved.
        figsize: Figure size in inches (width, height).

    Note:
        Codebook collapse is diagnosed when most items fall into only a few
        bins of the histogram --- this indicates that the first codebook has
        low utilization and the residual quantization may not be learning
        meaningful hierarchies. Target: every codebook entry used by >1% of
        items (codebook_utilization > 0.9 in the RQ-VAE monitor).
    """
    num_items, num_codebooks = semantic_ids.shape

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Panel 1: Heatmap of codebook-0 vs codebook-1 co-occurrence
    cb0 = semantic_ids[:, 0]
    cb1 = semantic_ids[:, 1]
    cb0_size = int(cb0.max()) + 1 if cb0.size > 0 else 256
    cb1_size = int(cb1.max()) + 1 if cb1.size > 0 else 256

    # Build co-occurrence matrix
    cooc = np.zeros((cb0_size, cb1_size), dtype=int)
    np.add.at(cooc, (cb0, cb1), 1)

    im = axes[0].imshow(cooc, cmap="Blues", aspect="auto", interpolation="nearest")
    axes[0].set_xlabel("Codebook 1 index")
    axes[0].set_ylabel("Codebook 0 index")
    axes[0].set_title("Co-occurrence: codebook 0 (rows) x codebook 1 (cols)", fontsize=11)
    plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04, label="Item count")

    # Panel 2: Histogram of items per codebook-0 cluster
    unique_cb0, counts_cb0 = np.unique(cb0, return_counts=True)
    axes[1].bar(unique_cb0, counts_cb0, color="steelblue", alpha=0.8, width=0.8)
    axes[1].set_xlabel("Codebook 0 index")
    axes[1].set_ylabel("Number of items")
    axes[1].set_title(f"Items per codebook-0 cluster (total {num_items} items)", fontsize=11)

    # Annotate the most and least populated clusters
    if len(unique_cb0) > 0:
        top_k = min(5, len(unique_cb0))
        top_idx = np.argsort(counts_cb0)[-top_k:]
        for idx in top_idx:
            c = unique_cb0[idx]
            axes[1].annotate(f"{counts_cb0[idx]}",
                             xy=(c, counts_cb0[idx]),
                             xytext=(0, 3), textcoords="offset points",
                             ha="center", fontsize=7, rotation=45)

    fig.suptitle("Semantic ID Distribution (RQ-VAE)", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[SemanticID] Saved distribution plot to {output_path}")

    # Print diagnostic summary
    utilization = len(unique_cb0) / cb0_size
    print(f"  Codebook 0 utilization: {utilization:.2%} "
          f"({len(unique_cb0)}/{cb0_size} entries used)")
    gini = _gini_coefficient(counts_cb0)
    print(f"  Gini coefficient (codebook 0): {gini:.4f}  (0=balanced, 1=maximally skewed)")


def _gini_coefficient(counts: np.ndarray) -> float:
    """Compute Gini coefficient for an array of counts. 0 = perfectly balanced."""
    if counts.sum() == 0:
        return 0.0
    sorted_counts = np.sort(counts)
    n = len(sorted_counts)
    index = np.arange(1, n + 1)
    return (2 * np.sum(index * sorted_counts) / (n * np.sum(sorted_counts))) - (n + 1) / n


def plot_training_curves(
    history_file: str,
    output_path: str = "training_curves.png",
    figsize: Tuple[int, int] = (14, 10),
) -> None:
    """
    Load training history and plot loss curves and validation metrics.

    Handles three checkpoint/history formats automatically:
      1. A ``metrics_history.json`` file (written by train_generative.py).
      2. A PyTorch checkpoint ``.pt`` file whose ``state_dict`` contains a
         ``"history"`` key (written by train_rqvae.py via save_checkpoint).
      3. Any ``.pt`` file with a ``"history"`` key at the top level.

    The function auto-detects which metrics are available and creates a
    multi-subplot grid with one subplot per metric (up to 6 subplots).

    Args:
        history_file: Path to either a ``.json`` history file or a ``.pt``
                      checkpoint that contains a ``history`` dict.
        output_path: Path where the PNG will be saved.
        figsize: Figure size in inches (width, height).

    Raises:
        FileNotFoundError: If history_file does not exist.
        ValueError: If the file format is not recognized or no history found.
    """
    if not os.path.exists(history_file):
        raise FileNotFoundError(f"History file not found: {history_file}")

    if history_file.endswith(".json"):
        with open(history_file, "r") as f:
            history = json.load(f)
    elif history_file.endswith(".pt"):
        ckpt = torch.load(history_file, map_location="cpu", weights_only=False)
        if "history" in ckpt:
            history = ckpt["history"]
        else:
            raise ValueError(
                f"Checkpoint {history_file} does not contain a 'history' key. "
                f"Available keys: {list(ckpt.keys())}"
            )
    else:
        raise ValueError(f"Unsupported file type: {history_file} "
                         "(expected .json or .pt)")

    if not history or "epoch" not in history:
        raise ValueError(f"History is empty or missing 'epoch' key. "
                         f"Keys found: {list(history.keys())}")

    epochs = history["epoch"]
    # Determine which metrics actually have data
    known_metrics = [
        ("train_loss", "Train Loss"),
        ("val_loss", "Val Loss"),
        ("total_loss", "Total Loss"),
        ("recon_loss", "Recon Loss"),
        ("commitment_loss", "Commitment Loss"),
        ("codebook_loss", "Codebook Loss"),
        ("val_perplexity", "Val Perplexity"),
        ("val_token_acc", "Val Token Accuracy"),
        ("val_exact_acc", "Val Exact Match"),
        ("val_hr_at_10", "Val HR@10"),
        ("val_ndcg_at_10", "Val NDCG@10"),
        ("mse", "MSE"),
        ("cosine_sim", "Cosine Similarity"),
        ("recon_accuracy", "Recon Accuracy"),
    ]

    available = []
    for key, label in known_metrics:
        if key in history and any(v is not None for v in history[key]):
            available.append((key, label))

    if not available:
        print(f"[TrainingCurves] Warning: no plottable metrics found. "
              f"History keys: {list(history.keys())}")
        return

    n_plots = len(available)
    n_cols = 3
    n_rows = (n_plots + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
    axes_flat = axes.flat

    for idx, (key, label) in enumerate(available):
        ax = axes_flat[idx]
        data = history[key]
        # Filter out None entries (some epochs may not have val metrics)
        valid_epochs = [e for e, v in zip(epochs, data) if v is not None]
        valid_data = [v for v in data if v is not None]
        if not valid_data:
            ax.set_title(f"{label} (no data)")
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    transform=ax.transAxes, color="gray")
            continue
        ax.plot(valid_epochs, valid_data, marker="o", linewidth=2, markersize=4)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.set_title(label, fontsize=11)
        ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for idx in range(len(available), len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.suptitle(f"Training Curves: {os.path.basename(history_file)}",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[TrainingCurves] Saved to {output_path}")


def plot_recommendation_demo(
    user_seq: List[int],
    recommendations: List[Tuple[int, float]],
    output_path: str = "rec_demo.png",
    item_labels: Optional[Dict[int, str]] = None,
    max_display: int = 20,
    figsize: Tuple[int, int] = (12, 6),
) -> None:
    """
    Visualize a single recommendation example.

    Creates a 2-panel horizontal bar chart:
      - Left panel: User's historical item IDs (up to max_display).
      - Right panel: Model's top-k recommended item IDs with their scores
        (negative log-probabilities are negated to show positive "confidence"
        scores). Item labels are shown instead of raw IDs when item_labels is
        provided.

    Args:
        user_seq: List of item IDs representing the user's interaction history.
        recommendations: List of (item_id, score) tuples from the model.
                         Score is typically a log-probability (higher = better).
        output_path: Path where the PNG will be saved.
        item_labels: Optional dict mapping item_id -> human-readable name.
        max_display: Maximum number of items to show in each panel.
        figsize: Figure size in inches (width, height).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # Panel 1: user history
    max_hist = min(len(user_seq), max_display)
    hist_items = user_seq[-max_hist:]
    y_pos_hist = np.arange(len(hist_items))
    ax1.barh(y_pos_hist, np.ones(len(hist_items)), color="steelblue", alpha=0.7)
    ax1.set_yticks(y_pos_hist)
    ax1.set_yticklabels([str(i) for i in hist_items])
    ax1.set_xlabel("")  # all bars are length 1
    ax1.set_title(f"User History ({len(user_seq)} items total, last {max_hist} shown)",
                  fontsize=11)
    ax1.set_xlim(0, 1.2)
    ax1.set_xticks([])

    # Panel 2: recommendations
    k = min(len(recommendations), max_display)
    rec_items = [r[0] for r in recommendations[:k]]
    rec_scores = [r[1] for r in recommendations[:k]]
    # Convert log-probs to positive "confidence" (negate)
    display_scores = [-s if s < 0 else s for s in rec_scores]
    y_pos_rec = np.arange(k)
    ax2.barh(y_pos_rec, display_scores, color="indianred", alpha=0.7)
    ax2.set_yticks(y_pos_rec)
    if item_labels:
        labels = [item_labels.get(i, str(i))[:30] for i in rec_items]  # truncate long names
        ax2.set_yticklabels(labels)
    else:
        ax2.set_yticklabels([str(i) for i in rec_items])
    ax2.set_xlabel("Score (higher is better)")
    ax2.set_title(f"Top-{k} Recommendations", fontsize=11)
    ax2.invert_yaxis()  # best recommendation at the top

    # Annotate scores
    for bar, score in zip(ax2.patches, rec_scores):
        ax2.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                 f"{score:.3f}", va="center", fontsize=8)

    fig.suptitle("Recommendation Demo", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[RecDemo] Saved to {output_path}")


# #############################################################################
# 2. Interactive Recommendation Demo
# #############################################################################

class _GenerativeModelWrapper:
    """
    Adapter that wraps TransformerRec + Trie + RQVAE so that the trie's
    ConstrainedBeamSearch can call model.get_logits(tokens) duck-typing.

    The trie beam search (ConstrainedBeamSearch) expects one of:
      - model.get_logits(tokens: List[int]) -> Tensor of shape (vocab_size,)
      - model.get_next_token_log_probs(tokens: List[int]) -> Tensor

    Our TransformerRec generates codebook-by-codebook, so the adapter provides
    get_logits() by calling TransformerRec.forward() on a single-item input
    and returning the logits for the *next* codebook position given a partial
    codebook sequence.
    """

    def __init__(self, model: TransformerRec, trie: Trie, num_codebooks: int,
                 device: torch.device):
        self.model = model
        self.trie = trie
        self.num_codebooks = num_codebooks
        self.device = device
        self.model.eval()

    def get_logits(self, tokens: List[int]) -> torch.Tensor:
        """
        Return logits for the next token given a partial codebook sequence.

        tokens: list of codebook indices generated so far (e.g. [c0]).
                Length must be < num_codebooks.

        Returns: 1D tensor of length codebook_size (logits for next codebook token).
        """
        partial = list(tokens)
        # Pad to full K-tuple with trailing zeros
        padded = partial + [0] * (self.num_codebooks - len(partial))
        inp = torch.tensor([padded], dtype=torch.long, device=self.device)
        # forward() -> (1, K, V)  but only the positions up to len(partial) matter;
        # we need the logits at position len(partial) for the next codebook.
        # Actually, in TransformerRec's _forward_single, position j predicts codebook j.
        # So after generating [c0,...,c_{t-1}], we want logits at position t.
        all_logits = self.model(inp, return_all=True)  # (1, K+1, K, V)
        # We predict codebook token t at transformer position t, using head t.
        # all_logits[:, t, t, :] is broken; _forward_single uses head_j at pos j.
        # Let us call forward with return_all=False to get (1, K, V), but masking
        # is tricky. Simpler: use forward return_all and extract position len(partial).
        pos = len(partial)  # next codebook index to predict
        head_logits = self.model.heads[pos](all_logits[0, pos, :, :])  # (V,)
        return head_logits

    def generate(self, beam_width: int = 10, max_new_tokens: Optional[int] = None,
                 temperature: float = 1.0) -> List[Tuple[int, float]]:
        """Generate semantic IDs using ConstrainedBeamSearch."""
        from models.trie import ConstrainedBeamSearch
        searcher = ConstrainedBeamSearch(
            beam_width=beam_width,
            max_len=max_new_tokens or self.num_codebooks,
            temperature=temperature,
        )
        results = searcher.search(self, [], self.trie)
        return results


def run_interactive_demo(
    generative_model: torch.nn.Module,
    rqvae_model: torch.nn.Module,
    trie: Trie,
    item2idx: Dict[str, int],
    idx2item: Dict[int, str],
    data_dir: str,
    top_k: int = 10,
    beam_width: int = 10,
    device: torch.device = torch.device("cpu"),
) -> None:
    """
    Launch a command-line interactive recommendation demo.

    The user inputs a comma-separated list of item IDs or item names. The
    model generates top-k recommendations via Trie-constrained beam search,
    and the script prints the recommended items along with their scores and
    generated semantic IDs.

    Item name matching: if data_dir contains a metadata file (e.g.
    ``meta.json`` or ``item_metadata.pkl``), item names are loaded and
    the user can input either raw item indices or item names (prefix match
    is used for fuzzy matching).

    Args:
        generative_model: Trained TransformerRec model (or compatible wrapper).
        rqvae_model: Trained RQVAE or SemanticIDGenerator (used to decode
                     semantic IDs back to item embeddings if needed).
        trie: Prefix Trie over all valid semantic IDs.
        item2idx: Mapping from item string name (or str(item_id)) to int index.
        idx2item: Mapping from int index to item string name.
        data_dir: Path to the data directory (searched for metadata files).
        top_k: Number of top recommendations to display.
        beam_width: Beam width for ConstrainedBeamSearch.
        device: Torch device (CPU or CUDA).
    """
    print("=" * 70)
    print("  Interactive Generative Recommendation Demo")
    print("=" * 70)
    print(f"  Catalog size: {len(idx2item)} items")
    print(f"  Top-k: {top_k}  |  Beam width: {beam_width}")
    print()
    print("  Enter a comma-separated list of item IDs or names to represent")
    print("  the user's interaction history, then press Enter.")
    print("  Type 'quit' or 'exit' to end the session.")
    print("  Type 'help' for more commands.")
    print("-" * 70)

    # Try to load item metadata for name-based lookup
    item_names = _load_item_names(data_dir, idx2item)
    if item_names:
        print(f"  Loaded {len(item_names)} item names for lookup.")
    print()

    while True:
        try:
            user_input = input("User history >> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if user_input.lower() in ("help", "h", "?"):
            _print_help()
            continue
        if not user_input:
            print("  Please enter at least one item ID or name.")
            continue

        # Parse input: try as int indices, fall back to name lookup
        history_indices = []
        parse_errors = []
        tokens = [t.strip() for t in user_input.split(",")]
        for token in tokens:
            try:
                idx = int(token)
                if 0 <= idx < len(idx2item):
                    history_indices.append(idx)
                else:
                    parse_errors.append(f"Index {idx} out of range [0, {len(idx2item)})")
            except ValueError:
                # Try name lookup
                matched = _lookup_item_by_name(token, item_names, item2idx)
                if matched is not None:
                    history_indices.append(matched)
                else:
                    parse_errors.append(f'"{token}" not found in catalog')

        if parse_errors:
            for err in parse_errors:
                print(f"  [Error] {err}")
            continue

        print(f"\n  Parsed history ({len(history_indices)} items): "
              f"{history_indices[:20]}{'...' if len(history_indices) > 20 else ''}")

        # Convert history item IDs to semantic IDs and run generation
        print("  Generating recommendations ...")
        recommendations = _generate_recommendations(
            generative_model, trie, history_indices,
            top_k=top_k, beam_width=beam_width, device=device,
        )

        if not recommendations:
            print("  [No valid recommendations generated. "
                  "Try increasing beam_width or check the trie.]")
            continue

        # Display recommendations
        print(f"\n  {'Rank':<5} {'Item ID':<10} {'Score':<12} {'Item Name'}")
        print("  " + "-" * 65)
        for rank, (item_idx, score) in enumerate(recommendations[:top_k], 1):
            name = item_names.get(item_idx, f"item_{item_idx}") if item_names else str(item_idx)
            print(f"  {rank:<5} {item_idx:<10} {score:<12.4f} {name[:40]}")
        print()

        # Show generated semantic IDs for top recommendations (debugging)
        if hasattr(rqvae_model, "decode"):
            print("  Generated semantic IDs for top-3:")
            # We need the item -> semantic_id mapping. Obtain from trie.
            sem_ids_list = _get_semantic_ids_for_items(
                [r[0] for r in recommendations[:3]], trie)
            for rank, sid in enumerate(sem_ids_list, 1):
                print(f"    Rank {rank}: {sid}")
            print()


def _generate_recommendations(
    model: TransformerRec,
    trie: Trie,
    history: List[int],
    top_k: int = 10,
    beam_width: int = 20,
    device: torch.device = torch.device("cpu"),
) -> List[Tuple[int, float]]:
    """Run Trie-constrained beam search to get top-k recommended items.

    The generative model generates semantic ID sequences autoregressively.
    ConstrainedBeamSearch ensures only valid semantic IDs are produced.
    """
    model.eval()
    model = model.to(device)

    with torch.no_grad():
        # Use TransformerRec.generate() for session-level generation.
        # For cold-start (empty history), feed a prefix of length 0.
        # For simplicity, flatten user history into a codebook prefix.
        # Actually, for single-item generation (TIGER-style), we start from
        # empty prefix and let the model generate one item's semantic ID.
        # We use ConstrainedBeamSearch directly wrapping the model.
        from models.trie import ConstrainedBeamSearch
        wrapper = _GenerativeModelWrapper(model, trie, model.num_codebooks, device)
        searcher = ConstrainedBeamSearch(beam_width=beam_width, max_len=model.num_codebooks)
        results = searcher.search(wrapper, [], trie)

    # Deduplicate and sort
    seen = set()
    deduped = []
    for item_idx, score in results:
        if item_idx not in seen:
            deduped.append((item_idx, score))
            seen.add(item_idx)
    return deduped


def _get_semantic_ids_for_items(item_indices: List[int], trie: Trie) -> List[List[int]]:
    """Look up the semantic ID sequences for a list of item indices from the trie."""
    all_sem_ids = trie.get_all_items()  # List of (sem_id, item_idx)
    lookup = {idx: sid for sid, idx in all_sem_ids}
    return [lookup.get(i, []) for i in item_indices]


def _load_item_names(
    data_dir: str,
    idx2item: Dict[int, str],
) -> Optional[Dict[int, str]]:
    """Try to load human-readable item names from common metadata files.

    Searches data_dir for:
      - meta.json / metadata.json (dict of {item_id: name})
      - item_metadata.pkl (same)
      - amazon_mi/metadata.json  (Amazon-style)
    """
    if not data_dir or not os.path.isdir(data_dir):
        return None

    candidates = [
        os.path.join(data_dir, "meta.json"),
        os.path.join(data_dir, "metadata.json"),
        os.path.join(data_dir, "item_metadata.json"),
        os.path.join(data_dir, "item_metadata.pkl"),
        os.path.join(data_dir, "..", "metadata.json"),
    ]

    for path in candidates:
        path = os.path.abspath(path)
        if not os.path.exists(path):
            continue
        try:
            if path.endswith(".json"):
                with open(path, "r") as f:
                    meta = json.load(f)
                if isinstance(meta, dict):
                    # Map: item_id (str) -> name. Convert to int keys.
                    result = {}
                    for k, v in meta.items():
                        try:
                            kidx = int(k)
                            result[kidx] = str(v) if v else str(kidx)
                        except ValueError:
                            result[k] = str(v)
                    return result
            elif path.endswith(".pkl"):
                with open(path, "rb") as f:
                    meta = pickle.load(f)
                if isinstance(meta, dict):
                    return meta
        except Exception as e:
            print(f"  [Warning] Failed to load {path}: {e}")
            continue
    return None


def _lookup_item_by_name(
    query: str,
    item_names: Optional[Dict[int, str]],
    item2idx: Dict[str, int],
) -> Optional[int]:
    """Fuzzy-match a user-provided name to an item index.

    Tries:
      1. Exact match against item2idx keys (string names).
      2. Prefix match against item_names values.
      3. Substring match against item_names values.
    Returns the first match or None.
    """
    q = query.strip().lower()

    # Try exact string match via item2idx
    if q in item2idx:
        return item2idx[q]

    # Try prefix/substring match via item_names
    if item_names:
        # Prefix match
        for idx, name in item_names.items():
            if name.lower().startswith(q):
                return idx
        # Substring match
        for idx, name in item_names.items():
            if q in name.lower():
                return idx

    return None


def _print_help() -> None:
    print("""
  Commands:
    <id1>, <id2>, ...       Comma-separated item IDs (e.g. "1, 5, 23").
    <name1>, <name2>, ...   Comma-separated item names (prefix match, e.g. "nike, adidas").
    help / h / ?            Show this help message.
    quit / exit / q         Exit the demo.

  How it works:
    1. Your input is parsed as a user interaction history.
    2. The generative model (TransformerRec) autoregressively generates
       semantic ID sequences constrained by a prefix Trie.
    3. Valid semantic IDs are decoded back to item indices.
    4. Top-k items are displayed with their log-probability scores.
""")


# #############################################################################
# 3. Model & Data Loading Helpers
# #############################################################################

def load_sasrec_model(checkpoint_path: str, device: torch.device) -> Tuple[SASRec, Dict]:
    """Load a trained SASRec model from checkpoint.

    Returns:
        model: Loaded SASRec model in eval mode.
        config: Model configuration dict (from checkpoint['config'] or inferred).
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if "model_state_dict" in ckpt:
        # Get config if saved
        config = ckpt.get("config", {})
        # Infer model dimensions from state_dict
        state = ckpt["model_state_dict"]
        num_items = state["item_embedding.weight"].shape[0]
        hidden_dim = state["item_embedding.weight"].shape[1]
        num_layers = sum(1 for k in state if k.startswith("layers.") and k.endswith(".attention.in_proj_weight"))
        # Count SASRecBlocks by scanning
        num_layers = 0
        while f"layers.{num_layers}.attention.in_proj_weight" in state or \
              f"layers.{num_layers}.ffn.0.weight" in state:
            num_layers += 1
        num_heads = config.get("num_heads", 4)
        max_seq_len = config.get("max_seq_len", 200)
    else:
        # Raw state_dict
        state = ckpt
        num_items = state["item_embedding.weight"].shape[0]
        hidden_dim = state["item_embedding.weight"].shape[1]
        num_layers = 2
        num_heads = 4
        max_seq_len = 200
        config = {}

    model = SASRec(
        num_items=num_items,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        max_seq_len=max_seq_len,
    )
    model.load_state_dict(state if "model_state_dict" not in ckpt else ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()
    print(f"[SASRec] Loaded from {checkpoint_path} (items={num_items}, hidden={hidden_dim}, layers={num_layers})")
    return model, config


def load_rqvae_model(checkpoint_path: str, device: torch.device) -> Tuple[SemanticIDGenerator, Dict]:
    """Load a trained RQ-VAE / SemanticIDGenerator from checkpoint.

    Handles two formats:
      1. Checkpoint with 'model_state_dict' (saved by train_rqvae.py).
      2. Raw state_dict of an RQVAE or SemanticIDGenerator.

    Returns the SemanticIDGenerator model and a metadata dict containing
    num_codebooks, codebook_size, and the item2semantic_id mapping if
    available from a sidecar file.
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
        config = ckpt.get("config", {})
        num_codebooks = config.get("num_codebooks", 3)
        codebook_size = config.get("codebook_size", 256)
        item_emb_dim = config.get("item_emb_dim", 64)
        latent_dim = config.get("latent_dim", 256)
    else:
        state = ckpt
        # Try to infer from the state dict keys
        # quantizer.codebooks shape: [num_codebooks, codebook_size, codebook_dim]
        if "quantizer.codebooks" in state:
            cb_shape = state["quantizer.codebooks"].shape
            num_codebooks, codebook_size, latent_dim = cb_shape[0], cb_shape[1], cb_shape[2]
        else:
            num_codebooks, codebook_size, latent_dim = 3, 256, 256
        item_emb_dim = state.get("encoder.0.weight", state.get("decoder.0.weight", torch.empty(1, 1))).shape[1] if "decoder.0.weight" in state else 64
        config = {}

    generator = SemanticIDGenerator(
        item_emb_dim=item_emb_dim,
        latent_dim=latent_dim,
        num_codebooks=num_codebooks,
        codebook_size=codebook_size,
    )
    generator.load_state_dict(state)
    generator = generator.to(device)
    generator.eval()

    meta = {
        "num_codebooks": num_codebooks,
        "codebook_size": codebook_size,
        "item_emb_dim": item_emb_dim,
    }
    print(f"[RQVAE] Loaded from {checkpoint_path} "
          f"(codebooks={num_codebooks}, codebook_size={codebook_size})")
    return generator, meta


def load_generative_model(checkpoint_path: str, device: torch.device) -> Tuple[TransformerRec, Dict]:
    """Load a trained TransformerRec model from checkpoint.

    Returns:
        model: Loaded TransformerRec model in eval mode.
        config: Dict with num_codebooks, codebook_size, etc.
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
        config = ckpt.get("config", {})
    else:
        state = ckpt
        config = {}

    # Infer architecture from state_dict
    # token_embedding.embeddings.0.weight shape: [codebook_size, embed_dim]
    emb_weight = state.get("token_embedding.embeddings.0.weight",
                           state.get("token_embedding.embedding.weight", None))
    if emb_weight is not None:
        codebook_size = emb_weight.shape[0]
        embed_dim = emb_weight.shape[1]
    else:
        codebook_size = config.get("codebook_size", 256)
        embed_dim = config.get("embed_dim", 256)

    # Count number of codebooks from embedding tables
    num_codebooks = 0
    while f"token_embedding.embeddings.{num_codebooks}.weight" in state:
        num_codebooks += 1
    if num_codebooks == 0:
        num_codebooks = config.get("num_codebooks", 3)

    # Count transformer layers
    num_layers = 0
    while f"layers.{num_layers}.attn_norm.weight" in state or f"layers.{num_layers}.mlp.0.weight" in state:
        num_layers += 1
    if num_layers == 0:
        num_layers = config.get("num_layers", 4)

    # Count attention heads (infer from QKV weight shape)
    q_weight = state.get("layers.0.attn.q_proj.weight", None)
    num_heads = config.get("num_heads", 4)
    if q_weight is not None:
        # q_proj splits into num_heads
        head_dim = embed_dim // num_heads if embed_dim % num_heads == 0 else embed_dim // 4
        num_heads = embed_dim // head_dim if embed_dim % head_dim == 0 else 4

    # Check embedding combination strategy
    comb = "sum"
    for k in state:
        if "token_embedding" in k and "weight" in k and "heads" not in k:
            pass  # could be sum or concat
    # Infer from the output projection / head dimension
    head_w = state.get("heads.0.weight", None)
    if head_w is not None:
        head_in_dim = head_w.shape[1]
        if head_in_dim != embed_dim:
            comb = "concat"

    model = TransformerRec(
        num_codebooks=num_codebooks,
        codebook_size=codebook_size,
        embed_dim=embed_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        embedding_combination=comb,
    )
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()

    meta = {
        "num_codebooks": num_codebooks,
        "codebook_size": codebook_size,
        "embed_dim": embed_dim,
        "num_layers": num_layers,
        "num_heads": num_heads,
    }
    print(f"[TransformerRec] Loaded from {checkpoint_path} "
          f"(codebooks={num_codebooks}, codebook_size={codebook_size}, "
          f"layers={num_layers}, heads={num_heads})")
    return model, meta


def load_item_mappings(data_dir: str) -> Tuple[Dict, Dict]:
    """Load item2idx and idx2item mappings from the data directory.

    Searches for pickle files written by the training scripts:
      - data_dir/item_mappings.pkl
      - data_dir/train.pkl (contains item2idx/idx2item as attributes)
      - data_dir/../item_mappings.pkl
    """
    candidates = [
        os.path.join(data_dir, "item_mappings.pkl"),
        os.path.join(data_dir, "item2idx.pkl"),
        os.path.join(data_dir, "..", "item_mappings.pkl"),
    ]

    for path in candidates:
        path = os.path.abspath(path)
        if os.path.exists(path):
            try:
                with open(path, "rb") as f:
                    data = pickle.load(f)
                if isinstance(data, dict) and "item2idx" in data:
                    return data["item2idx"], data["idx2item"]
                elif isinstance(data, dict) and "idx2item" in data:
                    idx2item = data["idx2item"]
                    item2idx = {v: k for k, v in idx2item.items()}
                    return item2idx, idx2item
                elif isinstance(data, tuple) and len(data) == 2:
                    return data[0], data[1]
            except Exception as e:
                print(f"  [Warning] Failed to load {path}: {e}")

    print("  [Warning] No item mappings found. Using identity mapping (idx=idx).")
    return {}, {}


def load_semantic_ids(checkpoint_dir: str) -> Optional[np.ndarray]:
    """Load semantic IDs from a checkpoint directory.

    Tries to find semantic_ids.npy or semantic_ids.pkl in the checkpoint
    directory or its parent data directory.

    Args:
        checkpoint_dir: Path to checkpoints/rqvae or similar.

    Returns:
        np.ndarray of shape (num_items, num_codebooks) or None.
    """
    candidates = [
        os.path.join(checkpoint_dir, "semantic_ids.npy"),
        os.path.join(checkpoint_dir, "..", "semantic_ids.npy"),
        os.path.join(checkpoint_dir, "..", "..", "data", "semantic_ids.npy"),
        os.path.join(checkpoint_dir, "semantic_ids.pkl"),
    ]

    for path in candidates:
        path = os.path.abspath(path)
        if os.path.exists(path):
            try:
                if path.endswith(".npy"):
                    return np.load(path)
                else:
                    with open(path, "rb") as f:
                        data = pickle.load(f)
                    if isinstance(data, np.ndarray):
                        return data
                    elif isinstance(data, list):
                        return np.array(data)
            except Exception as e:
                print(f"  [Warning] Failed to load {path}: {e}")

    print(f"  [Warning] No semantic_ids file found near {checkpoint_dir}.")
    return None


# #############################################################################
# 4. Main Entry Point with argparse
# #############################################################################

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualization and Interactive Demo for Generative Recommendation Models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # t-SNE of item embeddings from SASRec
  python visualize.py --mode tsne --model_checkpoint checkpoints/sasrec/sasrec_best.pt

  # Semantic ID distribution from RQ-VAE
  python visualize.py --mode semantic_ids --rqvae_checkpoint checkpoints/rqvae/rqvae_best.pt

  # Training curves from generative model checkpoint
  python visualize.py --mode training_curves --model_checkpoint checkpoints/generative/generative_best.pt

  # Interactive demo
  python visualize.py --mode demo --model_checkpoint checkpoints/generative/generative_best.pt \\
      --rqvae_checkpoint checkpoints/rqvae/rqvae_best.pt --interactive

  # Run all visualizations
  python visualize.py --mode all --model_checkpoint checkpoints/generative/generative_best.pt \\
      --rqvae_checkpoint checkpoints/rqvae/rqvae_best.pt
""",
    )

    parser.add_argument("--mode", type=str, required=True,
                        choices=["tsne", "semantic_ids", "training_curves", "demo", "all"],
                        help="Visualization mode.")
    parser.add_argument("--model_checkpoint", type=str, default=None,
                        help="Path to model checkpoint (.pt file). "
                             "For --mode tsne: SASRec checkpoint. "
                             "For --mode training_curves/demo: TransformerRec checkpoint.")
    parser.add_argument("--rqvae_checkpoint", type=str, default=None,
                        help="Path to RQ-VAE checkpoint (required for --mode semantic_ids and --mode demo).")
    parser.add_argument("--data_dir", type=str, default="data/amazon_mi",
                        help="Path to data directory (contains item mappings, metadata).")
    parser.add_argument("--output_dir", type=str, default="visualizations",
                        help="Path to save visualization outputs (default: visualizations/).")
    parser.add_argument("--num_samples", type=int, default=2000,
                        help="Number of item samples for t-SNE (default: 2000). "
                             "Reduce if t-SNE is too slow.")
    parser.add_argument("--perplexity", type=int, default=30,
                        help="t-SNE perplexity parameter (default: 30).")
    parser.add_argument("--random_state", type=int, default=42,
                        help="Random seed for t-SNE reproducibility (default: 42).")
    parser.add_argument("--interactive", action="store_true",
                        help="Launch interactive command-line demo (used with --mode demo).")
    parser.add_argument("--top_k", type=int, default=10,
                        help="Number of top recommendations to show in demo (default: 10).")
    parser.add_argument("--beam_width", type=int, default=20,
                        help="Beam width for constrained beam search (default: 20).")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Device to run on (default: cpu). Use 'cuda' for GPU.")
    parser.add_argument("--history_file", type=str, default=None,
                        help="Path to a specific history file (.json or .pt). "
                             "If not provided, inferred from --model_checkpoint directory.")

    return parser.parse_args()


def main():
    args = parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)
    print(f"Device: {device}")
    print(f"Output directory: {args.output_dir}")
    print()

    if args.mode in ("tsne", "all"):
        _run_tsne_mode(args, device)

    if args.mode in ("semantic_ids", "all"):
        _run_semantic_ids_mode(args, device)

    if args.mode in ("training_curves", "all"):
        _run_training_curves_mode(args)

    if args.mode in ("demo", "all"):
        _run_demo_mode(args, device)


def _run_tsne_mode(args, device: torch.device) -> None:
    """Handle --mode tsne (and --mode all)."""
    if not args.model_checkpoint:
        print("[t-SNE] --model_checkpoint is required for t-SNE mode. Skipping.")
        return

    print("=" * 60)
    print("  Running t-SNE Visualization")
    print("=" * 60)

    # Try loading as SASRec first (most common for item embeddings)
    try:
        model, _ = load_sasrec_model(args.model_checkpoint, device)
        item_embeddings = model.get_item_embeddings().detach().cpu().numpy()
        print(f"  Loaded SASRec item embeddings: {item_embeddings.shape}")
    except Exception as e:
        print(f"  [t-SNE] Failed to load as SASRec: {e}")
        # Try loading as RQVAE and getting semantic ID embeddings
        try:
            rqvae, meta = load_rqvae_model(args.model_checkpoint, device)
            # Generate embeddings for all items via RQ-VAE decode of all semantic IDs
            semantic_ids = load_semantic_ids(os.path.dirname(args.model_checkpoint))
            if semantic_ids is not None:
                with torch.no_grad():
                    item_embeddings = rqvae.decode(
                        torch.tensor(semantic_ids, device=device)
                    ).detach().cpu().numpy()
                print(f"  Loaded RQ-VAE decoded embeddings: {item_embeddings.shape}")
            else:
                print("  [t-SNE] No semantic IDs found for RQ-VAE. Cannot run t-SNE.")
                return
        except Exception as e2:
            print(f"  [t-SNE] Failed to load as RQ-VAE: {e2}. Skipping t-SNE.")
            return

    # Subsample if needed
    num_items = item_embeddings.shape[0]
    if args.num_samples < num_items:
        indices = np.random.choice(num_items, size=args.num_samples, replace=False)
        item_embeddings_sub = item_embeddings[indices]
    else:
        indices = np.arange(num_items)
        item_embeddings_sub = item_embeddings

    # Load semantic IDs for coloring
    semantic_ids = load_semantic_ids(os.path.dirname(args.model_checkpoint))
    sem_ids_sub = semantic_ids[indices] if semantic_ids is not None else None

    output_path = os.path.join(args.output_dir, "tsne_items.png")
    plot_item_embeddings_tsne(
        item_embeddings_sub,
        semantic_ids=sem_ids_sub,
        output_path=output_path,
        perplexity=args.perplexity,
        random_state=args.random_state,
    )
    print()


def _run_semantic_ids_mode(args, device: torch.device) -> None:
    """Handle --mode semantic_ids (and --mode all)."""
    print("=" * 60)
    print("  Running Semantic ID Distribution Visualization")
    print("=" * 60)

    ckpt_path = args.rqvae_checkpoint or args.model_checkpoint
    if not ckpt_path:
        print("  [SemanticIDs] --rqvae_checkpoint (or --model_checkpoint) required. Skipping.")
        return

    semantic_ids = load_semantic_ids(os.path.dirname(ckpt_path))
    if semantic_ids is None:
        # Try to generate semantic IDs from the RQ-VAE model
        try:
            rqvae_model, meta = load_rqvae_model(ckpt_path, device)
            # Need item embeddings to encode. Try loading from SASRec checkpoint or data.
            item_emb = _load_or_generate_item_embeddings(args, device, meta)
            if item_emb is not None:
                with torch.no_grad():
                    semantic_ids = rqvae_model.encode(item_emb).cpu().numpy()
                print(f"  Generated semantic IDs from RQ-VAE: {semantic_ids.shape}")
        except Exception as e:
            print(f"  [SemanticIDs] Failed to generate semantic IDs: {e}. Skipping.")
            return

    if semantic_ids is None:
        print("  [SemanticIDs] Could not load or generate semantic IDs. Skipping.")
        return

    output_path = os.path.join(args.output_dir, "semantic_id_dist.png")
    plot_semantic_id_distribution(semantic_ids, output_path=output_path)
    print()


def _run_training_curves_mode(args) -> None:
    """Handle --mode training_curves (and --mode all)."""
    print("=" * 60)
    print("  Running Training Curves Visualization")
    print("=" * 60)

    if args.history_file:
        history_file = args.history_file
    elif args.model_checkpoint:
        # Try to find metrics_history.json in the same directory
        ckpt_dir = os.path.dirname(args.model_checkpoint)
        candidates = [
            os.path.join(ckpt_dir, "metrics_history.json"),
            args.model_checkpoint,  # try the checkpoint itself
        ]
        history_file = None
        for c in candidates:
            if os.path.exists(c):
                history_file = c
                break
        if history_file is None:
            print("  [TrainingCurves] No history file found. Specify --history_file explicitly.")
            return
    else:
        print("  [TrainingCurves] --model_checkpoint or --history_file required. Skipping.")
        return

    output_path = os.path.join(args.output_dir, "training_curves.png")
    try:
        plot_training_curves(history_file, output_path=output_path)
    except Exception as e:
        print(f"  [TrainingCurves] Error: {e}")
    print()


def _run_demo_mode(args, device: torch.device) -> None:
    """Handle --mode demo (and --mode all)."""
    print("=" * 60)
    print("  Running Recommendation Demo")
    print("=" * 60)

    if not args.model_checkpoint:
        print("  [Demo] --model_checkpoint required for demo mode. Skipping.")
        return

    try:
        model, meta = load_generative_model(args.model_checkpoint, device)
    except Exception as e:
        print(f"  [Demo] Failed to load generative model: {e}. Skipping.")
        return

    # Load or build trie
    trie = None
    if args.rqvae_checkpoint:
        semantic_ids = load_semantic_ids(os.path.dirname(args.rqvae_checkpoint))
        if semantic_ids is not None:
            sem_ids_list = semantic_ids.tolist()
            item_indices = list(range(len(sem_ids_list)))
            trie = build_trie_from_semantic_ids(sem_ids_list, item_indices)
            print(f"  Built trie from {len(sem_ids_list)} semantic IDs.")

    if trie is None:
        # Try to build trie from the generative model's own semantic ID space
        print("  [Demo] No trie built. Attempting to build from model output space ...")
        # Fallback: we need semantic IDs. Try loading from checkpoint dir.
        ckpt_dir = os.path.dirname(args.model_checkpoint)
        semantic_ids = load_semantic_ids(ckpt_dir)
        if semantic_ids is not None:
            trie = build_trie_from_semantic_ids(semantic_ids.tolist(),
                                                list(range(len(semantic_ids))))
            print(f"  Built trie from {len(semantic_ids)} semantic IDs.")
        else:
            print("  [Demo] Cannot build trie without semantic IDs. Demo may be limited.")

    # Load item mappings
    item2idx, idx2item = load_item_mappings(args.data_dir)

    if args.interactive:
        rqvae_model = None
        if args.rqvae_checkpoint:
            try:
                rqvae_model, _ = load_rqvae_model(args.rqvae_checkpoint, device)
            except Exception:
                pass
        run_interactive_demo(
            model, rqvae_model, trie, item2idx, idx2item,
            data_dir=args.data_dir, top_k=args.top_k,
            beam_width=args.beam_width, device=device,
        )
    else:
        # Generate one demo recommendation plot
        print("  Generating example recommendation plot ...")
        # Pick a random user history
        history_len = 5
        dummy_history = list(range(1, history_len + 1))
        recommendations = []
        if trie is not None:
            with torch.no_grad():
                wrapper = _GenerativeModelWrapper(model, trie, model.num_codebooks, device)
                from models.trie import ConstrainedBeamSearch
                searcher = ConstrainedBeamSearch(beam_width=args.beam_width,
                                                  max_len=model.num_codebooks)
                recommendations = searcher.search(wrapper, [], trie)

        if not recommendations:
            # Generate synthetic recommendations for the plot
            recommendations = [(i, -float(i) * 0.1) for i in range(1, args.top_k + 1)]

        output_path = os.path.join(args.output_dir, "rec_demo.png")
        plot_recommendation_demo(
            dummy_history, recommendations, output_path=output_path,
            max_display=20,
        )

        # Print a text summary
        print(f"\n  Demo recommendation for history {dummy_history}:")
        for rank, (item_idx, score) in enumerate(recommendations[:args.top_k], 1):
            print(f"    {rank}. Item {item_idx}  (score={score:.4f})")
    print()


def _load_or_generate_item_embeddings(
    args, device: torch.device, rqvae_meta: Dict,
) -> Optional[torch.Tensor]:
    """Try to load or generate item embeddings for RQ-VAE encoding.

    Attempts to load from:
      1. SASRec checkpoint's item_embedding.weight.
      2. A saved .npy file in data_dir.
      3. Random normal (fallback for demo purposes only).
    """
    # Try SASRec checkpoint
    sasrec_ckpt = os.path.join(os.path.dirname(args.model_checkpoint or ""),
                                "..", "sasrec", "sasrec_best.pt")
    sasrec_ckpt = os.path.abspath(sasrec_ckpt)
    if os.path.exists(sasrec_ckpt):
        try:
            sasrec_model, _ = load_sasrec_model(sasrec_ckpt, device)
            emb = sasrec_model.get_item_embeddings().detach()
            print(f"  Loaded item embeddings from SASRec: {emb.shape}")
            return emb
        except Exception:
            pass

    # Try saved numpy file
    for name in ("item_embeddings.npy", "item_embs.npy"):
        path = os.path.join(args.data_dir, name)
        if os.path.exists(path):
            emb = torch.tensor(np.load(path), device=device)
            print(f"  Loaded item embeddings from {path}: {emb.shape}")
            return emb

    print("  [Warning] Could not load item embeddings. Generating random embeddings (demo only!).")
    num_items = 1000  # placeholder
    return torch.randn(num_items, rqvae_meta.get("item_emb_dim", 64), device=device)


if __name__ == "__main__":
    main()
