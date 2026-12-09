# Generative Recommendation Pipeline

A four-stage pipeline implementing generative retrieval and recommendation using semantic IDs and transformer models. This project combines ideas from **ETEGRec**, **OneRec**, and **TIGER** papers to build a state-of-the-art generative recommendation system.

## Table of Contents

1. [Paper Correspondence](#paper-correspondence)
2. [Pipeline Overview](#pipeline-overview)
3. [Installation](#installation)
4. [Data Preparation](#data-preparation)
5. [Usage](#usage)
6. [Model Architecture](#model-architecture)
7. [Configuration](#configuration)
8. [Output Files](#output-files)
9. [Evaluation Metrics](#evaluation-metrics)
10. [Troubleshooting](#troubleshooting)
11. [Project Structure](#project-structure)

---

## Paper Correspondence

| Component | Paper Reference | Description |
|-----------|----------------|-------------|
| **SASRec** | SASRec (Kang & McAuley, 2018) | Baseline sequential recommender using self-attention |
| **RQ-VAE** | TIGER (Rajput et al., 2023) | Residual Vector Quantization for semantic ID generation |
| **TransformerRec** | TIGER, OneRec | Autoregressive transformer for semantic ID generation |
| **Trie + Beam Search** | TIGER | Constrained decoding using prefix tree |
| **Preference Alignment** | DPO (Rafailov et al., 2023) | Direct Preference Optimization for RLHF |

---

## Pipeline Overview

The pipeline consists of four sequential stages, each building upon the previous stage's outputs:

```
Stage 1: Train SASRec
    └─> Produces item embeddings (continuous representations)
    │
Stage 2: Train RQ-VAE
    └─> Converts item embeddings to discrete semantic IDs
    │
Stage 3: Train Generative Model (TransformerRec)
    └─> Autoregressively generates semantic IDs given user history
    │
Stage 4: Preference Alignment (DPO)
    └─> Aligns generated recommendations with user preferences
```

### Data Flow Diagram

```
Amazon Dataset (CSV)
    │
    ├─> train.csv ─────────────────────────┐
    ├─> valid.csv ─────────────────────────┤
    └─> test.csv ──────────────────────────┤
                                          │
    ┌──────────────────────────────────────┘
    │
    ▼
[Stage 1] SASRec Training
    │  Input:  User interaction sequences
    │  Output: Item embeddings (checkpoints/sasrec/sasrec_best.pt)
    ▼
[Stage 2] RQ-VAE Training
    │  Input:  Item embeddings from Stage 1
    │  Output: Semantic IDs (checkpoints/rqvae/semantic_ids.npy)
    ▼
[Stage 3] TransformerRec Training
    │  Input:  Semantic IDs + user sequences
    │  Output: Generative model (checkpoints/generative/generative_best.pt)
    ▼
[Stage 4] DPO Alignment
    │  Input:  Pre-trained generative model + preference pairs
    │  Output: Aligned model (checkpoints/alignment/alignment_best.pt)
    ▼
[Evaluation] Metrics: Hit@k, NDCG@k, MRR, Precision@k, Recall@k
```

---

## Installation

### Prerequisites

- Python 3.8+
- CPU-only PyTorch (this project is designed for CPU training)

### Step 1: Install PyTorch (CPU-only)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Step 2: Install Dependencies

```bash
cd D:/claude-code-internal/model5/generative_rec
pip install -r requirements.txt
```

### Requirements Details

| Package | Version | Purpose |
|---------|---------|---------|
| torch | >=2.0.0 | Deep learning framework (CPU-only) |
| numpy | >=1.24.0 | Numerical operations |
| pandas | >=2.0.0 | Data loading and manipulation |
| scikit-learn | >=1.3.0 | Metrics (NDCG, Hit Rate), t-SNE |
| tqdm | >=4.65.0 | Progress bars |
| matplotlib | >=3.7.0 | Visualization and plotting |
| faiss-cpu | >=1.7.4 | Efficient similarity search (optional) |
| seaborn | >=0.12.0 | Enhanced visualization (optional) |

---

## Data Preparation

### Expected Data Format

The pipeline expects CSV files in the following format:

**Files:**
- `train.csv` - Training data
- `valid.csv` - Validation data
- `test.csv` - Test data

**Required Columns:**
| Column | Type | Description |
|--------|------|-------------|
| `user_id` | string/int | Unique user identifier |
| `item_id` | string/int | Unique item identifier |
| `timestamp` | int/float | Unix timestamp of interaction |

**Optional Columns:**
| Column | Type | Description |
|--------|------|-------------|
| `rating` | float | User rating (if available) |

### Example Data

```csv
user_id,item_id,timestamp
user_001,item_523,1546300800
user_001,item_104,1546304460
user_002,item_892,1546308120
```

### Downloading Amazon Dataset

```bash
# Create data directory
mkdir -p data/amazon_mi

# Download Amazon reviews dataset (example using Amazon Musical Instruments)
# Dataset source: http://jmcauley.ucsd.edu/data/amazon/
# Place the downloaded files in data/amazon_mi/
```

### Data Directory Structure

```
data/
└── amazon_mi/
    ├── train.csv      # Training interactions
    ├── valid.csv      # Validation interactions
    └── test.csv       # Test interactions
```

---

## Usage

### Step 1: Train SASRec Model

Trains the SASRec model to generate item embeddings.

```bash
python train_sasrec.py --data_dir data/amazon_mi
```

**Optional arguments:**
```bash
python train_sasrec.py \
    --data_dir data/amazon_mi \
    --hidden_dim 256 \
    --num_layers 2 \
    --num_heads 4 \
    --dropout 0.2 \
    --max_seq_len 200 \
    --batch_size 128 \
    --lr 0.001 \
    --num_epochs 50
```

**Output:**
- `checkpoints/sasrec/sasrec_best.pt` - Best model checkpoint
- `checkpoints/sasrec/loss_curve.png` - Training loss visualization

---

### Step 2: Train RQ-VAE Model

Trains the RQ-VAE model to convert item embeddings into discrete semantic IDs.

```bash
python train_rqvae.py --sasrec_checkpoint checkpoints/sasrec/sasrec_best.pt
```

**Optional arguments:**
```bash
python train_rqvae.py \
    --sasrec_checkpoint checkpoints/sasrec/sasrec_best.pt \
    --num_codebooks 3 \
    --codebook_size 256 \
    --hidden_dim 256 \
    --batch_size 256 \
    --lr 0.001 \
    --num_epochs 100
```

**Output:**
- `checkpoints/rqvae/rqvae_best.pt` - Best model checkpoint
- `checkpoints/rqvae/semantic_ids.npy` - Generated semantic IDs for all items

---

### Step 3: Train Generative Model

Trains the TransformerRec model to autoregressively generate semantic IDs.

```bash
python train_generative.py --rqvae_checkpoint checkpoints/rqvae/rqvae_best.pt
```

**Optional arguments:**
```bash
python train_generative.py \
    --rqvae_checkpoint checkpoints/rqvae/rqvae_best.pt \
    --sasrec_checkpoint checkpoints/sasrec/sasrec_best.pt \
    --num_codebooks 3 \
    --codebook_size 256 \
    --embed_dim 256 \
    --num_layers 4 \
    --num_heads 4 \
    --dropout 0.1 \
    --max_seq_len 50 \
    --batch_size 64 \
    --lr 0.0005 \
    --num_epochs 50
```

**Output:**
- `checkpoints/generative/generative_best.pt` - Best model checkpoint

---

### Step 4: Preference Alignment (DPO)

Fine-tunes the generative model using Direct Preference Optimization.

```bash
python train_alignment.py --generative_checkpoint checkpoints/generative/generative_best.pt
```

**Optional arguments:**
```bash
python train_alignment.py \
    --generative_checkpoint checkpoints/generative/generative_best.pt \
    --rqvae_checkpoint checkpoints/rqvae/rqvae_best.pt \
    --dpo_beta 0.1 \
    --learning_rate 0.0001 \
    --num_epochs 10 \
    --batch_size 32
```

**Output:**
- `checkpoints/alignment/alignment_best.pt` - Aligned model checkpoint

---

### Step 5: Evaluate Models

```bash
python evaluate.py --model_type all --checkpoint checkpoints/generative/generative_best.pt
```

---

### Step 6: Visualize Results

```bash
python visualize.py --mode all --model_checkpoint checkpoints/generative/generative_best.pt
```

---

## Model Architecture

### 1. SASRec Architecture (Self-Attentive Sequential Recommendation)

```
Input: User interaction sequence [item_1, item_2, ..., item_t]
    │
    ▼
[Item Embedding Layer]
    │  (Add positional encodings)
    ▼
[Self-Attention Blocks] × N layers
    ├─> Multi-Head Attention (causal mask)
    ├─> Add & Norm
    ├─> Feed-Forward Network
    └─> Add & Norm
    │
    ▼
[Output: Item Embeddings]  →  Shape: (num_items, hidden_dim)
```

**Architecture Details:**
- **Embedding Dimension**: 256 (default)
- **Number of Layers**: 2 (default)
- **Number of Heads**: 4 (default)
- **Dropout**: 0.2 (default)
- **Max Sequence Length**: 200 (default)

---

### 2. RQ-VAE Architecture (Residual Quantization VAE)

```
Input: Item Embedding (from SASRec)  →  Shape: (batch, hidden_dim)
    │
    ▼
[Encoder Network]
    │  (MLP: hidden_dim → hidden_dim → hidden_dim)
    ▼
[Residual Quantization]
    │
    ├─> Codebook 1: Quantize(encoder_output)
    ├─> Residual 1: encoder_output - quantized_1
    │
    ├─> Codebook 2: Quantize(residual_1)
    ├─> Residual 2: residual_1 - quantized_2
    │
    ├─> Codebook 3: Quantize(residual_2)
    └─> ... (repeat for K codebooks)
    │
    ▼
[Semantic ID]  →  Shape: (K,)  e.g., [c_1, c_2, c_3]
    │
    ▼
[Decoder Network]
    │  (Reconstruct original embedding)
    ▼
Output: Reconstructed Item Embedding
```

**Residual Quantization Process:**

```
Original Embedding: e
    │
    ▼
Codebook 1: q_1 = argmin_c ||e - c||²
Residual: r_1 = e - q_1
    │
    ▼
Codebook 2: q_2 = argmin_c ||r_1 - c||²
Residual: r_2 = r_1 - q_2
    │
    ▼
Codebook 3: q_3 = argmin_c ||r_2 - c||²
Residual: r_3 = r_2 - q_3
    │
    ▼
Semantic ID: [index(q_1), index(q_2), index(q_3)]
```

**Architecture Details:**
- **Number of Codebooks (K)**: 3 (default)
- **Codebook Size (M)**: 256 (default)
- **Hidden Dimension**: 256 (default)
- **Commitment Cost**: 0.25 (default)
- **Quantization Loss Weight**: 1.0 (default)

---

### 3. TransformerRec Architecture (Autoregressive Generation)

```
Input: User History [sem_id_1, sem_id_2, ..., sem_id_t]
    │  (Each sem_id is a sequence of K codebook indices)
    ▼
[Token Embedding]
    │  (Embed each codebook index separately)
    ▼
[Transformer Decoder] × N layers
    ├─> Masked Self-Attention (causal)
    ├─> Cross-Attention (optional)
    ├─> Feed-Forward Network
    └─> Layer Norm
    │
    ▼
[Output Head] per codebook position
    │
    ├─> Codebook 1 Logits: (batch, seq_len, codebook_size)
    ├─> Codebook 2 Logits: (batch, seq_len, codebook_size)
    └─> Codebook K Logits: (batch, seq_len, codebook_size)
    │
    ▼
[Autoregressive Generation]
    │  Generate: c_1 → c_2 → c_3 → ... → c_K
    ▼
Output: Predicted Semantic ID [c_1, c_2, ..., c_K]
```

**Generation Process:**

```
Given: User history = [item_1, item_2, ..., item_{t-1}]
    │
    ▼
Step 1: Predict first codebook index c_1
    P(c_1 | history)
    │
    ▼
Step 2: Predict second codebook index c_2
    P(c_2 | history, c_1)
    │
    ▼
Step 3: Predict third codebook index c_3
    P(c_3 | history, c_1, c_2)
    │
    ▼
Output: Semantic ID = [c_1, c_2, c_3]
    │
    ▼
[Optional] Trie-constrained Beam Search
    │  Ensure generated ID exists in catalog
    ▼
Final: Recommended Item
```

**Architecture Details:**
- **Embedding Dimension**: 256 (default)
- **Number of Layers**: 4 (default)
- **Number of Heads**: 4 (default)
- **Dropout**: 0.1 (default)
- **Max Sequence Length**: 50 (default)
- **Temperature**: 1.0 (default, for generation)

---

### 4. Trie + Beam Search (Constrained Decoding)

```
Trie Structure (Prefix Tree of all Semantic IDs in Catalog)
    │
    ▼
Root
    ├─> 12 (codebook 1, index 12)
    │   ├─> 45 (codebook 2, index 45)
    │   │   ├─> 78 (codebook 3, index 78) → [12, 45, 78] ✓
    │   │   └─> 92 (codebook 3, index 92) → [12, 45, 92] ✓
    │   └─> 67 (codebook 2, index 67)
    │       └─> 34 (codebook 3, index 34) → [12, 67, 34] ✓
    └─> 15 (codebook 1, index 15)
        └─> ...

Beam Search with Trie Constraints:
    │
    ▼
Step 1: Generate top-K candidates for codebook 1
    Only keep candidates that exist in trie as valid prefixes
    │
    ▼
Step 2: For each candidate, generate top-K for codebook 2
    Only keep if prefix [c_1, c_2] exists in trie
    │
    ▼
Step 3: Continue until codebook K
    Return top-K complete semantic IDs
```

---

### 5. Preference Alignment (DPO)

```
Reference Model (frozen): π_ref
    │
    ▼
Policy Model (trainable): π_θ
    │
    ▼
DPO Loss:
    L_DPO = -log σ(β * log(π_θ(y_w|x)/π_ref(y_w|x))
                   - β * log(π_θ(y_l|x)/π_ref(y_l|x)))
    │
    ├─> y_w: preferred item (semantic ID)
    └─> y_l: rejected item (semantic ID)
    │
    ▼
Aligned Policy Model: π_θ*
```

---

## Configuration

### Hyperparameters Table

| Model | Parameter | Default | Description |
|-------|-----------|---------|-------------|
| **SASRec** | `hidden_dim` | 256 | Hidden dimension of transformer |
| | `num_layers` | 2 | Number of transformer layers |
| | `num_heads` | 4 | Number of attention heads |
| | `dropout` | 0.2 | Dropout rate |
| | `max_seq_len` | 200 | Maximum sequence length |
| | `batch_size` | 128 | Training batch size |
| | `lr` | 0.001 | Learning rate |
| | `num_epochs` | 50 | Number of training epochs |
| **RQ-VAE** | `num_codebooks` | 3 | Number of residual codebooks (K) |
| | `codebook_size` | 256 | Size of each codebook (M) |
| | `hidden_dim` | 256 | Hidden dimension |
| | `batch_size` | 256 | Training batch size |
| | `lr` | 0.001 | Learning rate |
| | `num_epochs` | 100 | Number of training epochs |
| | `commitment_cost` | 0.25 | VQ-VAE commitment loss weight |
| **TransformerRec** | `embed_dim` | 256 | Embedding dimension |
| | `num_layers` | 4 | Number of transformer layers |
| | `num_heads` | 4 | Number of attention heads |
| | `dropout` | 0.1 | Dropout rate |
| | `max_seq_len` | 50 | Maximum sequence length |
| | `batch_size` | 64 | Training batch size |
| | `lr` | 0.0005 | Learning rate |
| | `num_epochs` | 50 | Number of training epochs |
| | `temperature` | 1.0 | Generation temperature |
| **DPO** | `dpo_beta` | 0.1 | DPO temperature parameter |
| | `learning_rate` | 0.0001 | Learning rate for alignment |
| | `num_epochs` | 10 | Number of training epochs |
| | `batch_size` | 32 | Training batch size |

### Semantic ID Configuration

The semantic ID system uses K codebooks, each with M codes:

| Parameter | Symbol | Default | Effect |
|-----------|--------|---------|--------|
| Number of Codebooks | K | 3 | Depth of hierarchical ID |
| Codebook Size | M | 256 | Number of unique codes per level |
| **Total Unique IDs** | M^K | 256³ = 16,777,216 | Theoretical capacity |

**Example:**
- K=3 codebooks, M=256 codes per codebook
- Semantic ID: `[12, 45, 78]`
- Total unique items: 256³ = 16,777,216 (sufficient for most catalogs)

---

## Output Files

### Checkpoint Files

| File | Model | Format | Description |
|------|-------|--------|-------------|
| `checkpoints/sasrec/sasrec_best.pt` | SASRec | PyTorch | Best SASRec model with item embeddings |
| `checkpoints/sasrec/sasrec_epoch_{e}.pt` | SASRec | PyTorch | Periodic checkpoints (every 5 epochs) |
| `checkpoints/sasrec/loss_curve.png` | SASRec | PNG | Training loss visualization |
| `checkpoints/rqvae/rqvae_best.pt` | RQ-VAE | PyTorch | Best RQ-VAE model |
| `checkpoints/rqvae/semantic_ids.npy` | RQ-VAE | NumPy | Semantic IDs for all items (num_items, K) |
| `checkpoints/generative/generative_best.pt` | TransformerRec | PyTorch | Best generative model |
| `checkpoints/alignment/alignment_best.pt` | DPO | PyTorch | Best aligned model |

### Results Files

| File | Format | Description |
|------|--------|-------------|
| `results/evaluation_results.json` | JSON | Evaluation metrics for all models |
| `results/visualization/*.png` | PNG | Visualization plots |

### Checkpoint Format

```python
# SASRec checkpoint structure
{
    'epoch': int,
    'model_state_dict': dict,  # Model parameters
    'optimizer_state_dict': dict,
    'train_loss': float,
    'val_ndcg': float,
    'config': dict,  # Model configuration
    'item2idx': dict,  # Item to index mapping
    'idx2item': dict,  # Index to item mapping
}

# RQ-VAE checkpoint structure
{
    'epoch': int,
    'model_state_dict': dict,
    'optimizer_state_dict': dict,
    'train_loss': float,
    'val_recon_loss': float,
    'val_quant_loss': float,
    'config': dict,
}

# TransformerRec checkpoint structure
{
    'epoch': int,
    'model_state_dict': dict,
    'optimizer_state_dict': dict,
    'train_loss': float,
    'val_perplexity': float,
    'config': dict,
}
```

---

## Evaluation Metrics

The pipeline uses the following metrics to evaluate recommendation quality:

| Metric | Formula | Description | Range |
|--------|---------|-------------|-------|
| **Hit@k** | 1 if relevant in top-k | Whether the correct item is in top-k recommendations | [0, 1] |
| **NDCG@k** | DCG@k / IDCG@k | Normalized Discounted Cumulative Gain | [0, 1] |
| **MRR** | 1 / rank of first relevant | Mean Reciprocal Rank | [0, 1] |
| **Precision@k** | #relevant in top-k / k | Precision at k | [0, 1] |
| **Recall@k** | #relevant in top-k / #relevant | Recall at k | [0, 1] |

### Metric Definitions

**Hit@k:**
```
Hit@k = 1 if rank(item) ≤ k else 0
```

**NDCG@k:**
```
DCG@k = Σ_{i=1}^k (2^{rel_i} - 1) / log_2(i + 1)
IDCG@k = DCG@k for ideal ranking
NDCG@k = DCG@k / IDCG@k
```

**MRR (Mean Reciprocal Rank):**
```
MRR = (1/|Q|) * Σ_{i=1}^{|Q|} 1/rank_i
```

**Precision@k:**
```
Precision@k = |Relevant Items ∩ Recommended Items| / k
```

**Recall@k:**
```
Recall@k = |Relevant Items ∩ Recommended Items| / |Relevant Items|
```

---

## Troubleshooting

### Common Issues

#### 1. CUDA Out of Memory

**Problem:** Getting CUDA OOM errors during training.

**Solution:**
- Reduce `batch_size`
- Reduce `hidden_dim` or `embed_dim`
- Reduce `max_seq_len`
- Use CPU-only mode (already default)

```bash
python train_sasrec.py --batch_size 64 --hidden_dim 128
```

---

#### 2. "No data found" Error

**Problem:** Script cannot find training data.

**Solution:**
- Ensure data files are in the correct directory
- Check file naming: `train.csv`, `valid.csv`, `test.csv`
- Verify CSV has required columns: `user_id`, `item_id`, `timestamp`

```python
# Debug: Check data loading
import pandas as pd
df = pd.read_csv('data/amazon_mi/train.csv')
print(df.columns)
print(df.head())
```

---

#### 3. CPU Memory Issues

**Problem:** High CPU memory usage during training.

**Solution:**
- Use smaller `num_workers=0` (default)
- Reduce `max_seq_len` to truncate sequences
- Process data in smaller chunks

```bash
python train_sasrec.py --num_workers 0 --max_seq_len 100
```

---

#### 4. Slow Training

**Problem:** Training is very slow on CPU.

**Solution:**
- Reduce model size (`hidden_dim`, `num_layers`)
- Use fewer epochs for prototyping
- Use synthetic data for testing

```bash
# Quick test with synthetic data
python train_sasrec.py --data_dir none --num_epochs 2
```

---

#### 5. Model Not Converging

**Problem:** Loss is not decreasing or metrics are poor.

**Solutions:**
- Increase `num_epochs`
- Adjust `learning_rate` (try 0.0001, 0.001, 0.01)
- Check data quality (minimum user length, enough interactions)
- Use pre-trained embeddings

```bash
python train_sasrec.py --lr 0.0001 --num_epochs 100
```

---

#### 6. Semantic ID Collisions

**Problem:** Multiple items mapped to the same semantic ID.

**Solution:**
- Increase `codebook_size` (e.g., 512 or 1024)
- Increase `num_codebooks` (e.g., 4 or 5)
- Ensure RQ-VAE is properly trained

```bash
python train_rqvae.py --codebook_size 512 --num_codebooks 4
```

---

#### 7. Import Errors

**Problem:** `ModuleNotFoundError` for local modules.

**Solution:**
- Ensure you're running from the `generative_rec/` directory
- Check PYTHONPATH includes project root

```bash
cd D:/claude-code-internal/model5/generative_rec
python train_sasrec.py
```

---

### Debug Mode

Enable verbose logging by setting environment variable:

```bash
export DEBUG=1  # Linux/Mac
set DEBUG=1     # Windows
```

---

## Project Structure

```
generative_rec/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── __init__.py                        # Package initialization
│
├── models/                            # Model architectures
│   ├── __init__.py
│   ├── sasrec.py                      # SASRec model (self-attention)
│   ├── rqvae.py                       # RQ-VAE model (semantic ID generation)
│   ├── transformer_rec.py             # TransformerRec (autoregressive generation)
│   └── trie.py                        # Trie for constrained decoding
│
├── train_sasrec.py                    # Stage 1: Train SASRec
├── train_rqvae.py                     # Stage 2: Train RQ-VAE
├── train_generative.py                # Stage 3: Train TransformerRec
├── train_alignment.py                 # Stage 4: DPO alignment
│
├── evaluate.py                        # Evaluation script
├── visualize.py                       # Visualization script
│
├── data/                              # Data directory
│   └── amazon_mi/                     # Amazon Musical Instruments dataset
│       ├── train.csv
│       ├── valid.csv
│       └── test.csv
│
├── checkpoints/                       # Model checkpoints
│   ├── sasrec/                        # SASRec checkpoints
│   │   ├── sasrec_best.pt
│   │   └── loss_curve.png
│   ├── rqvae/                         # RQ-VAE checkpoints
│   │   ├── rqvae_best.pt
│   │   └── semantic_ids.npy
│   ├── generative/                    # TransformerRec checkpoints
│   │   └── generative_best.pt
│   └── alignment/                     # DPO-aligned checkpoints
│       └── alignment_best.pt
│
└── results/                           # Evaluation results
    ├── evaluation_results.json
    └── visualization/
        ├── loss_curves.png
        └── metrics_comparison.png
```

---

## Paper References

1. **SASRec** - Kang, W. C., & McAuley, J. (2018). *Self-attentive sequential recommendation.* ICDE.
2. **TIGER** - Rajput, S., et al. (2023). *Recommender systems with generative foundation models.* arXiv:2307.02000.
3. **OneRec** - ByteDance (2024). *OneRec: Unifying sequential recommendation with generative foundation models.*
4. **ETEGRec** - *Generative retrieval for recommendation systems.*
5. **DPO** - Rafailov, R., et al. (2023). *Direct preference optimization: Your language model is secretly a reward model.* NeurIPS.

---

## License

[Specify your license here]

---

## Contact

For questions or issues, please contact [your contact information].

---

## Acknowledgments

This project implements ideas from the following research papers:
- TIGER (arXiv:2307.02000)
- OneRec (ByteDance, 2024)
- ETEGRec
- DPO (Rafailov et al., 2023)

Special thanks to the authors of these papers for their contributions to the field of generative recommendation.
