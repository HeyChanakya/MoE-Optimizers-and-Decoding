"""
main.py — Entry point for Part 3 (Decoding Strategy Evaluation)

Model: EleutherAI/Pythia-160M (forward() only — generate() is banned)
Data:  hamishivi/ROCStories (min 1000 test samples)

Usage:
    uv run python -m src.part3.main
    uv run python -m src.part3.main --strategy greedy
    uv run python -m src.part3.main --n_samples 1000
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

from .decoding import greedy_decode, topk_decode, topp_decode, beam_search
from .evaluate import (
    evaluate_decoding, beam_timing_analysis,
    plot_beam_timing, plot_metrics_comparison,
)


# ── Data loading ───────────────────────────────────────────────────

def load_rocstories(split="test", max_samples=1000):
    ds = load_dataset("hamishivi/ROCStories")[split]
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))
    return list(ds)


def prepare_samples(examples, tokenizer, max_prompt_len=64, 
                    max_cont_len=128) -> List[Tuple[List[int], List[int]]]:
    pairs = []
    for ex in examples:
        prompt_ids = tokenizer.encode(ex["prompt"], return_tensors=None)
        cont_ids = tokenizer.encode(ex["continuation"], return_tensors=None)
        pairs.append((prompt_ids[:max_prompt_len], cont_ids[:max_cont_len]))
    return pairs


# ── Strategy registry ─────────────────────────────────────────────

STRATEGIES = {
    "greedy": {"fn": greedy_decode, "kwargs": {}, "label": "Greedy"},
    "topk_50": {"fn": topk_decode, "kwargs": {"k": 50, "temperature": 1.0}, "label": "Top-k (k=50)"},
    "topp_09": {"fn": topp_decode, "kwargs": {"p": 0.9, "temperature": 1.0}, "label": "Top-p (p=0.9)"},
    "beam_1": {"fn": beam_search, "kwargs": {"beam_width": 1}, "label": "Beam (w=1)"},
    "beam_2": {"fn": beam_search, "kwargs": {"beam_width": 2}, "label": "Beam (w=2)"},
    "beam_4": {"fn": beam_search, "kwargs": {"beam_width": 4}, "label": "Beam (w=4)"},
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", type=str, default="all",
                        choices=list(STRATEGIES.keys()) + ["all"])
    parser.add_argument("--model_name", type=str, default="EleutherAI/pythia-160m")
    parser.add_argument("--n_samples", type=int, default=1000)
    parser.add_argument("--max_new_tokens", type=int, default=80)
    parser.add_argument("--max_prompt_len", type=int, default=64)
    parser.add_argument("--results_dir", type=str, default="results/part3")
    parser.add_argument("--skip_beam_timing", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs("assets", exist_ok=True)

    # Load Pythia-160M
    print(f"\nLoading {args.model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device).eval()

    eos_id = tokenizer.eos_token_id
    print(f"EOS id: {eos_id}")
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    # Load data
    print(f"\nLoading ROCStories test ({args.n_samples} samples)...")
    examples = load_rocstories(split="test", max_samples=args.n_samples)
    samples = prepare_samples(examples, tokenizer,
                             max_prompt_len=args.max_prompt_len,
                             max_cont_len=args.max_new_tokens)
    print(f"Prepared {len(samples)} samples.")

    # Run strategies
    strat_names = list(STRATEGIES.keys()) if args.strategy == "all" else [args.strategy]
    all_results = {}
    all_raw_generations = {}

    for name in strat_names:
        cfg = STRATEGIES[name]
        label = cfg["label"]
        print(f"\n{'─'*60}")
        print(f"Strategy: {label}")
        print(f"{'─'*60}")

        kwargs = {**cfg["kwargs"], "eos_id": eos_id}
        metrics = evaluate_decoding(
            decode_fn=cfg["fn"], decode_kwargs=kwargs,
            model=model, samples=samples, device=device,
            max_new_tokens=args.max_new_tokens, label=label,
        )

        # Extract and save raw generations separately
        generations = metrics.pop("generations", [])
        all_raw_generations[name] = []
        for i, gen_ids in enumerate(generations):
            prompt_ids, cont_ids = samples[i]
            gen_text = tokenizer.decode(gen_ids[len(prompt_ids):], skip_special_tokens=True)
            ref_text = tokenizer.decode(cont_ids, skip_special_tokens=True)
            prompt_text = tokenizer.decode(prompt_ids, skip_special_tokens=True)
            all_raw_generations[name].append({
                "prompt": prompt_text,
                "reference": ref_text,
                "generated": gen_text,
            })

        all_results[label] = metrics

        print(f"  ppl={metrics['perplexity']:.2f} | "
              f"acc={metrics['accuracy']:.4f} | "
              f"prec={metrics['precision']:.4f} | "
              f"rec={metrics['recall']:.4f} | "
              f"f1={metrics['f1']:.4f} | "
              f"time={metrics['avg_time_s']:.3f}s")

        # Save per-strategy
        with open(Path(args.results_dir) / f"results_{name}.json", "w") as f:
            json.dump({"strategy": label, **metrics}, f, indent=2)

        # Save raw generations
        with open(Path(args.results_dir) / f"generations_{name}.jsonl", "w") as f:
            for entry in all_raw_generations[name]:
                f.write(json.dumps(entry) + "\n")

    # Beam timing analysis
    if not args.skip_beam_timing and args.strategy in ("all", "beam_1", "beam_2", "beam_4"):
        print(f"\n{'─'*60}")
        print("Beam timing analysis (widths 1, 2, 4)")
        print(f"{'─'*60}")
        timing = beam_timing_analysis(
            model=model, prompt_ids=samples[0][0], device=device,
            beam_widths=[1, 2, 4], max_new_tokens=30, n_repeats=3,
        )
        with open(Path(args.results_dir) / "beam_timing.json", "w") as f:
            json.dump({str(k): v for k, v in timing.items()}, f, indent=2)
        plot_beam_timing(timing, save_path="assets/part3_beam_timing.png")

    # Summary table
    if all_results:
        print(f"\n{'─'*90}")
        print(f"{'Strategy':<20} {'Perplexity':>12} {'Accuracy':>10} "
              f"{'Precision':>10} {'Recall':>8} {'F1':>8} {'Time(s)':>9}")
        print(f"{'─'*90}")
        for strat, m in all_results.items():
            print(f"{strat:<20} {m['perplexity']:>12.2f} {m['accuracy']:>10.4f} "
                  f"{m['precision']:>10.4f} {m['recall']:>8.4f} "
                  f"{m['f1']:>8.4f} {m['avg_time_s']:>9.3f}")

        # Save combined
        with open(Path(args.results_dir) / "all_results.json", "w") as f:
            json.dump(all_results, f, indent=2)

        plot_metrics_comparison(all_results, save_path="assets/part3_metrics.png")

        # WandB logging
        try:
            import wandb
            wandb.init(project="anlp-assignment2", name="Part3_Decoding")
            for strat, m in all_results.items():
                for k, v in m.items():
                    wandb.summary[f"{strat}/{k}"] = v
            wandb.finish()
        except Exception:
            pass

    print("\nPart 3 complete!")


if __name__ == "__main__":
    main()
