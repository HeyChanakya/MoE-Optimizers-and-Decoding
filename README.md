# ANLP Assignment 2 
---

## 📁 Repository Structure

```
HeyChanakya/MoE-Optimizers-and-Decoding
│
├── src/
│   ├── models/                  # Shared transformer backbone (used in Part 1 & 2)
│   │   ├── transformer.py       # DecoderOnlyTransformer model
│   │   ├── attention.py         # Multi-head self-attention
│   │   ├── positional.py        # Positional encodings (sinusoidal + learned)
│   │   ├── norm.py              # RMSNorm
│   │   └── blt.py               # Byte-level tokenizer model
│   │
│   ├── part1/                   # Part 1: FFN Variants / Mixture of Experts
│   │   ├── train.py             # Training script
│   │   ├── moe.py               # All 5 FFN variants (Dense, MoETop1, MoETop2, MoEShared, MoEMatchedActive)
│   │   ├── transformer.py       # Part 1 transformer wrapper
│   │   └── dataset.py           # WMT16 multi-lingual dataset loader
│   │
│   ├── part2/                   # Part 2: Custom Optimizers
│   │   ├── train.py             # Training script
│   │   └── optimizers.py        # All 5 optimizers (CustomAdamW, MARS, Lion, Muon, SophiaH)
│   │
│   └── part3/                   # Part 3: Decoding Strategies
│       ├── decoding.py          # Greedy, Top-K, Top-P, Beam Search
│       ├── evaluate.py          # Evaluation: perplexity, accuracy, BLEU
│       └── main.py              # Entry point for evaluation
│
└── pyproject.toml               # Project dependencies (managed via uv)
```

---

## Part 1: FFN Variants / Mixture of Experts

Trains a Decoder-only Transformer on [WMT16 multilingual](https://huggingface.co/datasets/wmt16) (EN/VI/JA) next-token prediction with 5 different FFN variants.

**Model:** 41.62M parameters (d_model=512, n_layers=8, n_heads=8)  
**Dataset:** browndw/human-ai-parallel-corpus

| Variant | Description | Total Params | Test Loss | Test PPL | Test BLEU |
|:---|:---|:---|:---|:---|:---|
| 1 | Standard Dense 2-layer MLP | 41.62M | 3.172 | 23.86 | 24.05 |
| 2 | MoE Top-1 (4 experts, 1 active) | 41.62M | 3.300 | 27.11 | 22.36 |
| 3 | MoE Top-2 (4 experts, 2 active) | 41.62M | 3.226 | 25.17 | 20.48 |
| 4 | MoE Shared+Routed (1 shared + 3 routed, 1 routed active) | 41.62M | 3.265 | 26.18 | 22.35 |
| 5 | MoE Iso-param (4 experts, 2 active, matched active params) | 58.41M | 3.140 | 23.11 | 26.93 |

**Run Part 1:**
```bash
python src/part1/train.py --variant [1-5]
```

---

## Part 2: Custom Optimizers

Trains the same Dense Transformer architecture on the Brown/AI parallel corpus using 5 custom optimizers (implemented from scratch in `src/part2/optimizers.py`).

| Optimizer | Category | Val Loss | Val PPL | BLEU |
|:---|:---|:---|:---|:---|
| **Muon** | Matrix-Based (Newton-Schulz orthogonalization) | 3.522 | 33.87 | 1.64 |
| **MARS** | Variance-Reduced (Scaled recursive momentum correction) | 3.611 | 37.02 | 2.97 |
| **CustomAdamW** | AdamW Variant (Decoupled weight decay) | 4.011 | 55.20 | 3.65 |
| **Lion** | Memory-Efficient (Sign-based momentum) | 4.359 | 78.25 | 4.81 |
| **SophiaH** *(Bonus)* | Hessian-Based (Diagonal Hessian proxy) | 7.177 | 1309.92 | 0.62 |

**Run Part 2:**
```bash
python src/part2/train.py --optimizer [adamw|mars|lion|muon|sophia]
```

---

## Part 3: Decoding Strategies

Uses GPT-2 (via HuggingFace) and the [ROCStories dataset](https://huggingface.co/datasets/Ximing_Lu/ROCStories) to evaluate 6 decoding strategies. **`model.generate()` is banned** — all strategies use `model.forward()` only.

| Strategy | Description |
|:---|:---|
| Greedy | Argmax at every step |
| Top-K (k=50) | Sample from top-50 tokens by probability |
| Top-P (p=0.9) | Nucleus sampling: smallest set of tokens with cumulative prob ≥ 0.9 |
| Beam (w=1) | Beam search with width 1 (equivalent to greedy) |
| Beam (w=2) | Beam search with width 2 |
| Beam (w=4) | Beam search with width 4 |

Metrics evaluated: Perplexity (on generated continuation), Token Accuracy, Precision, Recall, F1.

**Run Part 3:**
```bash
python src/part3/main.py
```

---

## Setup

```bash
# Install dependencies with uv
uv sync
```

**Requirements:** `torch`, `transformers`, `datasets`, `wandb`, `sacrebleu`, `tokenizers`
