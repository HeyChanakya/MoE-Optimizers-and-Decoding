"""
evaluate.py — Evaluation for Part 3 (Decoding Strategies)

Metrics:
  - Perplexity (exp of mean NLL on reference continuation)
  - Token-level accuracy, precision, recall, F1
  - Decode timing (for beam width complexity analysis)
"""

import math
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


# ── Perplexity ─────────────────────────────────────────────────────

@torch.no_grad()
def compute_perplexity(model, prompt_ids: List[int], 
                       continuation_ids: List[int], device: str) -> float:
    """
    Compute perplexity of reference continuation given prompt.
    Uses model.forward() to get logits — no generate().
    """
    full = torch.tensor([prompt_ids + continuation_ids], dtype=torch.long, device=device)
    out = model.forward(input_ids=full)
    logits = out.logits[0]

    # We want loss only on the continuation part
    start = len(prompt_ids) - 1
    end = start + len(continuation_ids)
    end = min(end, logits.size(0))

    if end <= start:
        return float("inf")  # empty continuation — skip in aggregation

    cont_logits = logits[start:end]
    cont_targets = full[0, start + 1:end + 1]

    min_len = min(cont_logits.size(0), cont_targets.size(0))
    if min_len == 0:
        return float("inf")  # empty slice — skip in aggregation

    nll = F.cross_entropy(cont_logits[:min_len], cont_targets[:min_len])
    return math.exp(min(nll.item(), 20.0))  # clamp: natural high nll → finite ppl


# ── Token-level classification metrics ─────────────────────────────

def compute_token_metrics(generated: List[int], reference: List[int],
                          prompt_len: int) -> Dict[str, float]:
    """
    Compare generated vs reference continuation token-by-token.
    Returns accuracy, macro-averaged precision, recall, F1.
    """
    gen_cont = generated[prompt_len:]
    ref_cont = reference[prompt_len:]

    length = min(len(gen_cont), len(ref_cont))
    if length == 0:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    gen_cont = gen_cont[:length]
    ref_cont = ref_cont[:length]

    # Accuracy
    matches = sum(g == r for g, r in zip(gen_cont, ref_cont))
    accuracy = matches / length

    # Per-class TP/FP/FN
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)

    for g, r in zip(gen_cont, ref_cont):
        if g == r:
            tp[r] += 1
        else:
            fp[g] += 1
            fn[r] += 1

    # Macro-average over token types in reference
    all_classes = set(ref_cont)
    precisions, recalls, f1s = [], [], []

    for cls in all_classes:
        p_den = tp[cls] + fp[cls]
        r_den = tp[cls] + fn[cls]
        prec = tp[cls] / p_den if p_den > 0 else 0.0
        rec = tp[cls] / r_den if r_den > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    return {
        "accuracy": accuracy,
        "precision": sum(precisions) / len(precisions) if precisions else 0.0,
        "recall": sum(recalls) / len(recalls) if recalls else 0.0,
        "f1": sum(f1s) / len(f1s) if f1s else 0.0,
    }


# ── Full evaluation loop ──────────────────────────────────────────

def evaluate_decoding(decode_fn, decode_kwargs: dict, model,
                      samples: List[Tuple[List[int], List[int]]],
                      device: str, max_new_tokens: int = 100,
                      label: str = "strategy") -> Dict[str, float]:
    """
    Run a decoding strategy over all samples and aggregate metrics.
    Returns dict with perplexity, accuracy, precision, recall, f1, avg_time_s.
    """
    agg = defaultdict(float)
    times = []
    all_generations = []

    for i, (prompt_ids, cont_ids) in enumerate(samples):
        prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

        # Generate
        t0 = time.perf_counter()
        generated = decode_fn(
            model=model, input_ids=prompt_tensor,
            max_new_tokens=max_new_tokens,
            **decode_kwargs,
        )
        times.append(time.perf_counter() - t0)
        all_generations.append(generated)

        # Extract the generated continuation ids
        gen_cont_ids = generated[len(prompt_ids):]
        # Compute perplexity on the GENERATED text, not the ground truth reference
        ppl = compute_perplexity(model, prompt_ids, gen_cont_ids, device)
        if math.isfinite(ppl):  # skip edge-case inf values
            agg["perplexity"] += ppl
            agg["ppl_count"] += 1

        # Token-level metrics
        reference = prompt_ids + cont_ids
        metrics = compute_token_metrics(generated, reference, len(prompt_ids))
        for k, v in metrics.items():
            agg[k] += v

        if (i + 1) % 100 == 0:
            print(f"  [{label}] {i+1}/{len(samples)} | "
                  f"ppl={agg['perplexity']/(i+1):.2f} | "
                  f"acc={agg['accuracy']/(i+1):.4f}")

    n = len(samples)
    result = {k: v / n for k, v in agg.items() if k != "ppl_count"}
    # Average perplexity only over finite samples
    ppl_count = agg["ppl_count"]
    result["perplexity"] = agg["perplexity"] / max(1, ppl_count)
    result["avg_time_s"] = sum(times) / len(times) if times else 0.0
    result["generations"] = all_generations
    return result


# ── Beam timing analysis ──────────────────────────────────────────

def beam_timing_analysis(model, prompt_ids: List[int], device: str,
                         beam_widths: List[int], max_new_tokens: int = 50,
                         n_repeats: int = 3) -> Dict[int, float]:
    """
    Measure decode time vs beam width for complexity analysis.
    """
    from .decoding import beam_search

    timing = {}
    prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    for bw in beam_widths:
        elapsed = []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            beam_search(model=model, input_ids=prompt,
                       max_new_tokens=max_new_tokens, eos_id=-1, beam_width=bw)
            elapsed.append(time.perf_counter() - t0)
        timing[bw] = sum(elapsed) / len(elapsed)
        print(f"  beam_width={bw} | mean_time={timing[bw]:.3f}s")

    return timing


# ── Plotting ──────────────────────────────────────────────────────

def plot_beam_timing(timing: Dict[int, float],
                     save_path: str = "assets/part3_beam_timing.png"):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping plot.")
        return
    from pathlib import Path

    bws = sorted(timing.keys())
    times = [timing[b] for b in bws]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(bws, times, marker="o", linewidth=2, color="#2196F3")
    ax.set_xlabel("Beam Width")
    ax.set_ylabel("Mean Decode Time (s)")
    ax.set_title("Beam Search: Time vs Width\n(Expected: O(B·T·V))")
    ax.set_xticks(bws)
    ax.grid(True, alpha=0.3)
    for bw, t in zip(bws, times):
        ax.annotate(f"{t:.2f}s", (bw, t), textcoords="offset points",
                    xytext=(0, 8), ha="center")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Beam timing plot saved: {save_path}")


def plot_metrics_comparison(results: Dict[str, Dict], 
                            save_path: str = "assets/part3_metrics.png"):
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return
    from pathlib import Path

    strategies = list(results.keys())
    x = np.arange(len(strategies))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Perplexity
    ppls = [results[s].get("perplexity", 0) for s in strategies]
    axes[0].bar(x, ppls, color="#2196F3", alpha=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(strategies, rotation=20, ha="right")
    axes[0].set_ylabel("Perplexity")
    axes[0].set_title("Perplexity by Strategy")
    axes[0].grid(axis="y", alpha=0.3)

    # Right: Acc / Prec / Rec / F1
    width = 0.2
    colors = ["#4CAF50", "#FF9800", "#F44336", "#9C27B0"]
    for i, (metric, color) in enumerate(zip(["accuracy", "precision", "recall", "f1"], colors)):
        vals = [results[s].get(metric, 0) for s in strategies]
        axes[1].bar(x + i * width, vals, width, label=metric.capitalize(), color=color, alpha=0.8)
    axes[1].set_xticks(x + width * 1.5)
    axes[1].set_xticklabels(strategies, rotation=20, ha="right")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Token-level Metrics")
    axes[1].legend(fontsize=9)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Metrics plot saved: {save_path}")
