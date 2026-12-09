# LLM from Scratch (PyTorch)

A GPT-2 style decoder-only Transformer implemented from scratch in PyTorch while working through Sebastian Raschka's *Build a Large Language Model (From Scratch)*.

I built this to understand every piece of a causal language model without relying on high-level libraries for the architecture or training loop — from masked multi-head attention and learned positional embeddings to a working AdamW pretraining loop and greedy autoregressive generation.

## What is implemented

- **Attention (`src/llm_from_scratch/attention.py`):** vectorized causal `MultiHeadAttention` with an upper-triangular mask buffer.
- **Core layers (`src/llm_from_scratch/layers.py`):** custom `GELU`, `LayerNorm`, `FeedForward`, and pre-norm `TransformerBlock` (separate `norm1` / `norm2` and residual connections).
- **Model (`src/llm_from_scratch/model.py`):** `GPTModel` with token + learned positional embeddings, stacked transformer blocks, final layer norm, and language modeling head.
- **Data (`src/llm_from_scratch/data.py`):** sliding-window `GPTDataset`, `create_dataloader`, and token/text helpers using the GPT-2 tokenizer.
- **Training & generation (`src/llm_from_scratch/training.py`, `utils.py`):** cross-entropy loss over batches/loaders, periodic train/val evaluation, greedy autoregressive generation (`generate_text_simple`), and a runnable pretraining script on `notebooks/the-verdict.txt`.

## Repository layout

```text
.
├── docs/                  # Architecture diagram
├── notebooks/             # Step-by-step exploration (data, attention, model) + sample text
├── src/llm_from_scratch/  # PyTorch package (attention, layers, model, data, training, utils)
└── pyproject.toml
```

## Quick start

```bash
pip install -e .
pip install transformers  # used for the GPT-2 tokenizer in data.py / training.py

# Run the pretraining loop on notebooks/the-verdict.txt (uses CUDA if available, else CPU)
python -m llm_from_scratch.training
```

## Next steps

- Add unit tests with `pytest` (output shapes, causal mask leakage checks, and gradient flow).
- Extend beyond pretraining with supervised fine-tuning (SFT) / LoRA experiments.
