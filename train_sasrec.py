"""
Step 1: Train SASRec (Self-Attentive Sequential Recommendation) Model

This script trains a SASRec model on the Amazon dataset (or similar sequential data).
It serves as the backbone sequential encoder for downstream generative recommendation
models such as ETEGRec, OneRec, and TIGER.

Usage:
    python train_sasrec.py --data_dir data/amazon_mi
    python train_sasrec.py --data_dir data/amazon_mi --hidden_dim 256 --num_epochs 50
    python train_sasrec.py --data_dir none  # generates and trains on dummy data

Output:
    checkpoints/sasrec/sasrec_best.pt       - Best model (by validation NDCG@10)
    checkpoints/sasrec/sasrec_epoch_{e}.pt  - Periodic checkpoints (every 5 epochs)
    checkpoints/sasrec/loss_curve.png       - Loss curve plot
"""

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend (no display required)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import ndcg_score
from torch.utils.data import DataLoader, Dataset
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

# Add project root to path so `models` can be imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.sasrec import SASRec


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PAD_TOKEN = 0
SOS_TOKEN = 1
EOS_TOKEN = 2
MASK_TOKEN = 3
NUM_SPECIAL_TOKENS = 4  # PAD, SOS, EOS, MASK


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class AmazonSeqDataset(Dataset):
    """
    PyTorch Dataset for Amazon-style sequential recommendation data.

    Each sample returns (input_seq, target_seq, mask) where:
      - input_seq:  item indices including SOS, max_len entries (padded with PAD)
      - target_seq: item indices including EOS, shifted by 1 relative to input
      - mask:       1 for valid positions, 0 for padding

    The target at position t is the true next item; the model is trained with
    cross-entropy ignoring PAD positions.
    """

    def __init__(
        self,
        data_path: str,
        split: str = "train",
        max_seq_len: int = 200,
        item2idx: Optional[Dict] = None,
        min_user_len: int = 3,
    ):
        """
        Args:
            data_path:     path to directory containing train.csv / valid.csv / test.csv
                           or a single ratings.dat / ratings.csv file
            split:         'train', 'valid', or 'test'
            max_seq_len:   maximum sequence length (including SOS/EOS)
            item2idx:      existing item mapping (required for valid/test)
            min_user_len:  minimum number of interactions per user to keep
        """
        self.max_seq_len = max_seq_len
        self.split = split
        self.data_path = data_path

        # Load raw interactions
        df = self._load_split(data_path, split)

        # Build vocabulary (train split only) or use provided mapping
        if item2idx is None:
            assert split == "train", "item2idx must be provided for non-train splits"
            self.item2idx, self.idx2item = self._build_vocab(df)
        else:
            self.item2idx = item2idx
            self.idx2item = {v: k for k, v in item2idx.items()}

        # Build sequences per user
        self.sequences = self._build_sequences(df, min_user_len)

        print(f"[{split.upper()}] Loaded {len(self.sequences)} sequences, "
              f"num_items={len(self.item2idx)} (+{NUM_SPECIAL_TOKENS} special tokens)")

    def _load_split(self, data_path: str, split: str) -> pd.DataFrame:
        """
        Load a single data split. Tries various file formats in order:
          1. {split}.csv  (columns: user_id, item_id, timestamp)
          2. ratings.csv / ratings.dat (all splits in one file)
        """
        path = Path(data_path)

        # Try split-specific CSV
        split_file = path / f"{split}.csv"
        if split_file.exists():
            df = pd.read_csv(split_file)
            return df

        # Try ratings.csv / ratings.dat with a 'split' column
        for fname in ["ratings.csv", "ratings.dat"]:
            full_file = path / fname
            if full_file.exists():
                df = pd.read_csv(full_file)
                if "split" in df.columns:
                    sub = df[df["split"] == split].reset_index(drop=True)
                    if len(sub) > 0:
                        return sub
                else:
                    # No split column -- just return full data with a warning
                    print(f"  [WARN] {fname} has no 'split' column; using all rows for '{split}'")
                    return df

        raise FileNotFoundError(
            f"No data found for split='{split}' in {data_path}. "
            f"Expected files: train.csv / valid.csv / test.csv, or ratings.csv with 'split' column."
        )

    def _build_vocab(self, df: pd.DataFrame) -> Tuple[Dict, Dict]:
        """Build item-to-index mapping. Assigns indices >= NUM_SPECIAL_TOKENS."""
        unique_items = sorted(df["item_id"].astype(str).unique())
        item2idx = {item: idx + NUM_SPECIAL_TOKENS for idx, item in enumerate(unique_items)}
        idx2item = {idx: item for item, idx in item2idx.items()}

        # Add special tokens
        item2idx["<PAD>"] = PAD_TOKEN
        item2idx["<SOS>"] = SOS_TOKEN
        item2idx["<EOS>"] = EOS_TOKEN
        item2idx["<MASK>"] = MASK_TOKEN
        idx2item[PAD_TOKEN] = "<PAD>"
        idx2item[SOS_TOKEN] = "<SOS>"
        idx2item[EOS_TOKEN] = "<EOS>"
        idx2item[MASK_TOKEN] = "<MASK>"

        return item2idx, idx2item

    def _build_sequences(self, df: pd.DataFrame, min_user_len: int) -> List[List[int]]:
        """
        Group by user, sort by timestamp, and convert to item index sequences.
        Each sequence is truncated/padded to max_seq_len.
        """
        # Sort by timestamp within each user
        df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

        sequences: List[List[int]] = []
        for user_id, group in df.groupby("user_id"):
            # Map items to indices
            item_seq = [
                self.item2idx.get(str(i), self.item2idx.get(i))
                for i in group["item_id"].tolist()
            ]
            # Only keep users with enough interactions
            if len(item_seq) < min_user_len:
                continue

            # Truncate to max_seq_len - 2 (reserve room for SOS/EOS)
            max_items = self.max_seq_len - 2
            if len(item_seq) > max_items:
                item_seq = item_seq[-max_items:]

            # Wrap with SOS / EOS
            full_seq = [SOS_TOKEN] + item_seq + [EOS_TOKEN]
            # Pad to max_seq_len
            pad_len = self.max_seq_len - len(full_seq)
            padded = full_seq + [PAD_TOKEN] * pad_len
            sequences.append(padded)

        return sequences

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            input_seq:  (max_seq_len,) item indices  (target is shifted by 1)
            target_seq: (max_seq_len,) item indices  (what we want to predict)
            mask:       (max_seq_len,) 1=valid, 0=padding
        """
        seq = self.sequences[idx]

        input_seq = torch.tensor(seq[:-1], dtype=torch.long)   # without last EOS
        target_seq = torch.tensor(seq[1:], dtype=torch.long)    # shifted by 1
        mask = (target_seq != PAD_TOKEN).long()                 # exclude PAD from loss

        # For train, input_seq and target_seq are both max_seq_len - 1;
        # but we want to keep max_seq_len for compatibility with the model.
        # Pad input and target to max_seq_len with PAD_TOKEN.
        if len(input_seq) < self.max_seq_len:
            diff = self.max_seq_len - len(input_seq)
            input_seq = torch.cat([input_seq, torch.full((diff,), PAD_TOKEN, dtype=torch.long)])
            target_seq = torch.cat([target_seq, torch.full((diff,), PAD_TOKEN, dtype=torch.long)])
            mask = torch.cat([mask, torch.zeros(diff, dtype=torch.long)])

        return input_seq, target_seq, mask


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_metrics(
    model: SASRec,
    dataloader: DataLoader,
    k: int = 10,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, float]:
    """
    Compute Hit@k, NDCG@k, and MRR on the given DataLoader.

    For each sequence, predicts the next item at each position and computes
    ranking-based metrics.  Uses full softmax over all items for accuracy
    (note: O(num_items) per sample -- fine for medium-sized catalogs).

    Returns dict with keys: hit@k, ndcg@k, mrr
    """
    model.eval()
    hit_total = 0.0
    ndcg_total = 0.0
    mrr_total = 0.0
    n_samples = 0

    for input_seq, target_seq, mask in dataloader:
        input_seq = input_seq.to(device)
        target_seq = target_seq.to(device)
        mask = mask.to(device)
        batch_size, seq_len = input_seq.shape

        # Get logits for all positions: (B, T, num_items)
        logits = model(input_seq, mask)  # may raise CUDA OOM for large catalogs

        # Compute metrics per valid position (average over positions as well)
        for b in range(batch_size):
            valid_lens = mask[b].sum().item()
            if valid_lens == 0:
                continue

            # Only consider valid (non-padded) positions
            b_logits = logits[b, :valid_lens]       # (T_valid, num_items)
            b_targets = target_seq[b, :valid_lens]   # (T_valid,)

            # Top-k predictions at each position
            _, topk = torch.topk(b_logits, k=k, dim=-1)  # (T_valid, k)

            for t in range(valid_lens):
                target = b_targets[t].item()
                preds = topk[t].tolist()  # k predictions

                # Hit@k
                if target in preds:
                    hit_total += 1.0
                    # MRR
                    rank = preds.index(target) + 1
                    mrr_total += 1.0 / rank
                    # NDCG (for a single relevant item, ndcg = 1/log2(rank+1))
                    ndcg_total += 1.0 / np.log2(rank + 1)
                else:
                    # Hit, MRR, NDCG are all 0
                    pass

            n_samples += valid_lens

    hit = hit_total / n_samples if n_samples > 0 else 0.0
    ndcg = ndcg_total / n_samples if n_samples > 0 else 0.0
    mrr = mrr_total / n_samples if n_samples > 0 else 0.0

    return {"hit": hit, "ndcg": ndcg, "mrr": mrr}


# ---------------------------------------------------------------------------
# Dummy Data Generator
# ---------------------------------------------------------------------------
def create_dummy_data(output_dir: str, num_users: int = 500, num_items: int = 1000):
    """
    Create a small dummy Amazon-style dataset for quick testing.

    Generates random sequential interactions and writes train/valid/test splits
    as CSV files to output_dir.

    Files written:
        {output_dir}/train.csv  (70%)
        {output_dir}/valid.csv  (15%)
        {output_dir}/test.csv   (15%)

    CSV columns: user_id, item_id, timestamp
    """
    np.random.seed(42)
    os.makedirs(output_dir, exist_ok=True)

    rows = []
    for uid in range(num_users):
        # Each user has a random number of interactions
        n_interactions = np.random.randint(5, 40)
        # Generate a sequence of items (some repeated to simulate realistic sequences)
        item_seq = np.random.randint(0, num_items, size=n_interactions).tolist()
        # Timestamps: start from a random base and increment
        base_ts = np.random.randint(1000000000, 1100000000)
        for i, iid in enumerate(item_seq):
            rows.append({
                "user_id": uid,
                "item_id": iid,
                "timestamp": base_ts + i * 86400,  # one day apart
            })

    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Split
    n = len(df)
    train_end = int(0.7 * n)
    valid_end = int(0.85 * n)

    df.iloc[:train_end].to_csv(os.path.join(output_dir, "train.csv"), index=False)
    df.iloc[train_end:valid_end].to_csv(os.path.join(output_dir, "valid.csv"), index=False)
    df.iloc[valid_end:].to_csv(os.path.join(output_dir, "test.csv"), index=False)

    print(f"Dummy data written to {output_dir}  (train={train_end}, "
          f"valid={valid_end - train_end}, test={n - valid_end})")
    return output_dir


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_loss_curve(
    train_losses: List[float],
    val_losses: List[float],
    output_path: str,
):
    """
    Save a matplotlib loss curve showing train and validation losses per epoch.
    """
    epochs = list(range(1, len(train_losses) + 1))
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, label="Train Loss", marker="o", linewidth=2)
    if val_losses:
        val_epochs = [e for e, _ in val_losses]
        val_vals = [v for _, v in val_losses]
        plt.plot(val_epochs, val_vals, label="Val Loss", marker="s", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("SASRec Training Loss Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  [SAVED] Loss curve: {output_path}")


# ---------------------------------------------------------------------------
# Checkpoint Helpers
# ---------------------------------------------------------------------------
def save_checkpoint(
    path: str,
    epoch: int,
    model: SASRec,
    optimizer: torch.optim.Optimizer,
    item2idx: Dict,
    idx2item: Dict,
    num_items: int,
    metrics: Optional[Dict] = None,
):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "item2idx": item2idx,
        "idx2item": idx2item,
        "num_items": num_items,
        "metrics": metrics,
    }, path)
    print(f"  [SAVED] Checkpoint: {path}")


def load_checkpoint(
    path: str,
    model: SASRec,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> int:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt.get("epoch", 0)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Train SASRec (Self-Attentive Sequential Recommendation) model. "
                    "See models/sasrec.py for model details."
    )
    # Data
    parser.add_argument("--data_dir", type=str, default="data/amazon_mi",
                        help="Path to data directory. Use 'none' or 'dummy' to generate synthetic data.")
    parser.add_argument("--output_dir", type=str, default="checkpoints/sasrec",
                        help="Directory to save checkpoints and plots.")
    # Model
    parser.add_argument("--hidden_dim", type=int, default=256,
                        help="Hidden dimension (embedding size).")
    parser.add_argument("--num_layers", type=int, default=2,
                        help="Number of transformer layers.")
    parser.add_argument("--num_heads", type=int, default=4,
                        help="Number of attention heads.")
    parser.add_argument("--dropout", type=float, default=0.2,
                        help="Dropout rate.")
    parser.add_argument("--max_seq_len", type=int, default=200,
                        help="Maximum sequence length (including SOS/EOS).")
    # Training
    parser.add_argument("--batch_size", type=int, default=128,
                        help="Batch size.")
    parser.add_argument("--lr", type=float, default=0.001,
                        help="Learning rate.")
    parser.add_argument("--num_epochs", type=int, default=50,
                        help="Number of training epochs.")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="DataLoader workers (0 for Windows compatibility).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed.")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device: 'auto', 'cpu', 'cuda', 'cuda:0', etc.")
    parser.add_argument("--resume", type=str, default="",
                        help="Path to checkpoint to resume from.")

    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device}")
    print(f"Args: {json.dumps(vars(args), indent=2)}")

    # Output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Data: generate dummy or load real
    # ------------------------------------------------------------------
    data_dir = args.data_dir
    if data_dir.lower() in ("none", "dummy", "null"):
        data_dir = os.path.join(args.output_dir, "_dummy_data")
        print("\nGenerating dummy data for testing ...")
        create_dummy_data(data_dir)

    # Datasets
    print("\nLoading data ...")
    train_dataset = AmazonSeqDataset(data_dir, split="train", max_seq_len=args.max_seq_len)
    valid_dataset = AmazonSeqDataset(
        data_dir, split="valid", max_seq_len=args.max_seq_len,
        item2idx=train_dataset.item2idx,
    )
    test_dataset = AmazonSeqDataset(
        data_dir, split="test", max_seq_len=args.max_seq_len,
        item2idx=train_dataset.item2idx,
    )

    num_items = len(train_dataset.item2idx)

    # Persist mappings
    mappings_path = os.path.join(args.output_dir, "item_mappings.pkl")
    with open(mappings_path, "wb") as f:
        pickle.dump({"item2idx": train_dataset.item2idx, "idx2item": train_dataset.idx2item}, f)
    print(f"  [SAVED] Item mappings: {mappings_path}")

    # DataLoaders
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )

    # ------------------------------------------------------------------
    # Model, optimizer, scheduler
    # ------------------------------------------------------------------
    model = SASRec(
        num_items=num_items,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        max_seq_len=args.max_seq_len,
        padding_idx=PAD_TOKEN,
    ).to(device)

    print(f"\nModel: {sum(p.numel() for p in model.parameters()):,} parameters "
          f"(num_items={num_items}, hidden_dim={args.hidden_dim})")

    optimizer = Adam(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.num_epochs)

    # Optionally resume
    start_epoch = 0
    best_ndcg = 0.0
    if args.resume and os.path.isfile(args.resume):
        start_epoch = load_checkpoint(args.resume, model, optimizer)
        print(f"Resumed from {args.resume} (epoch {start_epoch})")

    # Loss: CrossEntropy ignoring PAD
    ce_loss = nn.CrossEntropyLoss(ignore_index=PAD_TOKEN, reduction="mean")

    # Tracking
    train_losses: List[float] = []
    val_losses: List[Tuple[int, float]] = []

    # ------------------------------------------------------------------
    # Training Loop
    # ------------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print(f"Starting training: {args.num_epochs} epochs, {len(train_dataset)} sequences")
    print(f"{'=' * 60}")

    for epoch in range(start_epoch, args.num_epochs):
        epoch_start = time.time()
        model.train()

        epoch_loss = 0.0
        n_batches = 0

        for batch_idx, (input_seq, target_seq, mask) in enumerate(train_loader):
            input_seq = input_seq.to(device)
            target_seq = target_seq.to(device)
            mask = mask.to(device)

            optimizer.zero_grad()

            # Forward: logits (B, T, num_items)
            logits = model(input_seq, mask)

            # Reshape for cross-entropy: (B*T, num_items) vs (B*T,)
            logits_flat = logits.reshape(-1, num_items)
            targets_flat = target_seq.reshape(-1)

            # Mask: only compute loss on non-PAD positions
            loss_mask = mask.reshape(-1).bool()
            loss = ce_loss(logits_flat[loss_mask], targets_flat[loss_mask])

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        train_losses.append(avg_loss)
        epoch_time = time.time() - epoch_start

        print(f"Epoch {epoch + 1}/{args.num_epochs} | "
              f"Train Loss: {avg_loss:.4f} | Time: {epoch_time:.2f}s")

        # Save periodic checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0 or epoch == args.num_epochs - 1:
            ckpt_path = os.path.join(args.output_dir, f"sasrec_epoch_{epoch + 1}.pt")
            save_checkpoint(
                ckpt_path, epoch + 1, model, optimizer,
                train_dataset.item2idx, train_dataset.idx2item, num_items,
                metrics=None,
            )

        # Validation every 5 epochs
        if (epoch + 1) % 5 == 0 or epoch == args.num_epochs - 1:
            model.eval()
            val_loss = 0.0
            val_batches = 0
            with torch.no_grad():
                for input_seq, target_seq, mask in valid_loader:
                    input_seq = input_seq.to(device)
                    target_seq = target_seq.to(device)
                    mask = mask.to(device)
                    logits = model(input_seq, mask)
                    logits_flat = logits.reshape(-1, num_items)
                    targets_flat = target_seq.reshape(-1)
                    loss_mask = mask.reshape(-1).bool()
                    val_loss += ce_loss(logits_flat[loss_mask], targets_flat[loss_mask]).item()
                    val_batches += 1
            avg_val_loss = val_loss / val_batches if val_batches > 0 else 0.0
            val_losses.append((epoch + 1, avg_val_loss))

            # Compute ranking metrics
            metrics = compute_metrics(model, valid_loader, k=10, device=device)
            print(f"  Validation | Hit@10: {metrics['hit']:.4f} | "
                  f"NDCG@10: {metrics['ndcg']:.4f} | MRR: {metrics['mrr']:.4f} | "
                  f"Val Loss: {avg_val_loss:.4f}")

            # Save best model
            if metrics["ndcg"] > best_ndcg:
                best_ndcg = metrics["ndcg"]
                best_path = os.path.join(args.output_dir, "sasrec_best.pt")
                save_checkpoint(
                    best_path, epoch + 1, model, optimizer,
                    train_dataset.item2idx, train_dataset.idx2item, num_items,
                    metrics=metrics,
                )
                print(f"  [*] New best NDCG@10: {best_ndcg:.4f}")

        scheduler.step()

    # ------------------------------------------------------------------
    # Save loss curve
    # ------------------------------------------------------------------
    plot_path = os.path.join(args.output_dir, "loss_curve.png")
    plot_loss_curve(train_losses, val_losses, plot_path)

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print(f"Training complete.")
    print(f"  Best validation NDCG@10: {best_ndcg:.4f}")
    print(f"  Checkpoints saved to: {args.output_dir}")
    print(f"  Loss curve: {plot_path}")
    print(f"  Item mappings: {mappings_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
