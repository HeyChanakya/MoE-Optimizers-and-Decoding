"""
train.py — Training + evaluation entry point for Part 2

Trains a dense MLP Transformer (Variant 1 from Part 1) on 
browndw/human-ai-parallel-corpus using each custom optimizer.

Usage:
    uv run python -m src.part2.train --optimizer adamw
    uv run python -m src.part2.train --optimizer all
"""

import os
import math
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

import wandb

from ..part1.dataset import train_or_load_tokenizer
from ..part1.moe import TransformerConfig
from ..part1.transformer import DecoderOnlyTransformer
from .optimizers import OPTIMIZER_REGISTRY


# ── Chunked LM Dataset ─────────────────────────────────────────────

class ChunkedLMDataset(torch.utils.data.Dataset):
    """Concatenate all text, tokenize, chunk into fixed-length windows for LM."""

    def __init__(self, texts, tokenizer, chunk_size=256):
        self.chunks = []
        for text in texts:
            ids = tokenizer.encode(text).ids
            for start in range(0, len(ids) - chunk_size, chunk_size):
                self.chunks.append(ids[start:start + chunk_size + 1])

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        return torch.tensor(self.chunks[idx], dtype=torch.long)

    @property
    def total_tokens(self):
        return len(self.chunks) * (len(self.chunks[0]) - 1) if self.chunks else 0


def get_part2_dataloaders(tokenizer, batch_size=32, chunk_size=256):
    from datasets import load_dataset
    raw = load_dataset("browndw/human-ai-parallel-corpus")
    texts = [ex["text"] for ex in raw["train"]]

    # 90/5/5 split
    n = len(texts)
    n_val = max(1, int(n * 0.05))
    n_test = max(1, int(n * 0.05))

    train_ds = ChunkedLMDataset(texts[:n - n_val - n_test], tokenizer, chunk_size)
    val_ds = ChunkedLMDataset(texts[n - n_val - n_test:n - n_test], tokenizer, chunk_size)
    test_ds = ChunkedLMDataset(texts[n - n_test:], tokenizer, chunk_size)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=4
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=4
    )
    return train_loader, val_loader, test_loader, train_ds.total_tokens


# ── LR Schedule ─────────────────────────────────────────────────────

def cosine_lr(step, warmup, total, peak_lr):
    if step < warmup:
        return peak_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


# ── Evaluation ──────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        input_ids = batch[:, :-1]
        targets = batch[:, 1:]
        logits, _ = model(input_ids)
        B, T, V = logits.shape
        loss = F.cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T), reduction="sum")
        total_loss += loss.item()
        total_tokens += B * T
    model.train()
    avg_loss = total_loss / max(1, total_tokens)
    return avg_loss, math.exp(avg_loss)


@torch.no_grad()
def eval_bleu(model, loader, tokenizer, device: str, max_samples: int = 100) -> float:
    try:
        import sacrebleu
    except ImportError:
        return 0.0

    model.eval()
    eos_id  = tokenizer.token_to_id("<eos>") if hasattr(tokenizer, "token_to_id") else tokenizer.encode("<eos>").ids[0]
    hyps, refs = [], []
    N_ctx = model.config.n_ctx if hasattr(model, "config") else 256

    for batch in loader:
        for row in batch:
            ids = row.tolist()
            split = len(ids) // 2
            prompt = torch.tensor([ids[:split]], dtype=torch.long, device=device)
            ref_ids = ids[split:]

            cur = prompt
            for _ in range(len(ref_ids)):
                if cur.size(1) >= N_ctx:
                    break
                logits, _ = model(cur)
                next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                cur = torch.cat([cur, next_id], dim=1)
                if next_id.item() == eos_id:
                    break

            hyp_ids = cur[0, split:].tolist()
            hyp = tokenizer.decode(hyp_ids, skip_special_tokens=True)
            ref = tokenizer.decode(ref_ids, skip_special_tokens=True)
            hyps.append(hyp)
            refs.append([ref])

            if len(hyps) >= max_samples:
                break
        if len(hyps) >= max_samples:
            break

    model.train()
    result = sacrebleu.corpus_bleu(hyps, refs)
    return result.score


# ── Optimizer defaults ──────────────────────────────────────────────

OPTIMIZER_CONFIGS = {
    "adamw": dict(lr=3e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1),
    "mars": dict(lr=3e-3, betas=(0.95, 0.99), eps=1e-8, weight_decay=0.01,
                 gamma=0.025, optimize_1d=False, lr_1d_factor=1.0, betas_1d=(0.9, 0.95)),
    "muon": dict(lr=0.02, momentum=0.95, nesterov=True, ns_iters=5,
                 fallback_lr=3e-4, fallback_betas=(0.9, 0.999), fallback_wd=0.0),
    "lion": dict(lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0),
    "sophia": dict(lr=1e-3, betas=(0.965, 0.99), rho=0.04, weight_decay=1e-1),
}


def build_optimizer(name, model):
    cls = OPTIMIZER_REGISTRY[name]
    kwargs = OPTIMIZER_CONFIGS[name].copy()

    if name == "muon":
        # Muon for weight matrices, AdamW fallback for embeddings/biases
        muon_params, fallback_params = [], []
        for n, p in model.named_parameters():
            if "embed" in n.lower() or "output_proj" in n.lower():
                fallback_params.append(p)
            else:
                muon_params.append(p)
        
        fb_lr = kwargs.pop("fallback_lr", 3e-4)
        return cls([
            {"params": muon_params}, 
            {"params": fallback_params, "use_muon": False, "lr": fb_lr}
        ], **kwargs)

    return cls(model.parameters(), **kwargs)


# ── Training loop ───────────────────────────────────────────────────

def train_one_optimizer(opt_name, model, optimizer, train_loader, val_loader, test_loader,
                        tokenizer, device, total_steps, warmup_steps=1000, grad_clip=1.0,
                        log_every=100, eval_every=1000):
    model.train()
    use_cuda = str(device) == "cuda" or (isinstance(device, torch.device) and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    initial_lrs = [pg["lr"] for pg in optimizer.param_groups]
    step = 0
    best_val_loss = float("inf")

    for batch in train_loader:
        if step >= total_steps:
            break

        batch = batch.to(device)
        input_ids = batch[:, :-1]
        targets = batch[:, 1:]

        optimizer.zero_grad()

        with torch.amp.autocast("cuda", enabled=(str(device) == "cuda"),
                                dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
            logits, expert_info = model(input_ids)
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T))

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        if opt_name != "adafactor":
            for pg, init_lr in zip(optimizer.param_groups, initial_lrs):
                pg["lr"] = cosine_lr(step, warmup_steps, total_steps, init_lr)

        scaler.step(optimizer)
        scaler.update()
        step += 1

        if step % log_every == 0:
            ppl = math.exp(min(loss.item(), 20))
            wandb.log({
                "train/loss": loss.item(),
                "train/ppl": ppl,
                "train/grad_norm": grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm,
                "train/step": step,
            })
            print(f"  [{opt_name}] step {step}/{total_steps} | loss={loss.item():.4f} | ppl={ppl:.1f}")

        if step % eval_every == 0:
            val_loss, val_ppl = evaluate(model, val_loader, device)
            
            bleu_score = eval_bleu(model, test_loader, tokenizer, device, max_samples=25)
            
            wandb.log({
                "val/loss": val_loss, 
                "val/ppl": val_ppl, 
                "val/bleu": bleu_score,
                "train/tokens_used": step * train_loader.batch_size * 256
            })
            print(f"  [{opt_name}] val_loss={val_loss:.4f} | val_ppl={val_ppl:.2f} | bleu={bleu_score:.2f}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
            model.train()

    # Final eval
    val_loss, val_ppl = evaluate(model, val_loader, device)
    final_bleu = eval_bleu(model, test_loader, tokenizer, device, max_samples=50)
    wandb.log({"val/final_loss": val_loss, "val/final_ppl": val_ppl, "val/final_bleu": final_bleu})
    
    return {"final_val_loss": val_loss, "final_val_ppl": val_ppl, "final_bleu": final_bleu, "steps": step}


# ── Main ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--optimizer", type=str, default="all",
                        choices=list(OPTIMIZER_REGISTRY.keys()) + ["all"])
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--n_layers", type=int, default=8)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Tokenizer (reuse from Part 1)
    tokenizer = train_or_load_tokenizer(save_path="tokenizer.json")

    config = TransformerConfig(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=args.d_model,
        n_ctx=args.max_length,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ffn_type=1,  # Dense MLP baseline
        aux_loss_weight=0.0,
    )

    # Data
    train_loader, val_loader, test_loader, total_tokens = get_part2_dataloaders(
        tokenizer, batch_size=args.batch_size, chunk_size=args.max_length
    )
    print(f"Total training tokens: {total_tokens:,}")

    opt_names = list(OPTIMIZER_REGISTRY.keys()) if args.optimizer == "all" else [args.optimizer]

    results = {}
    for opt_name in opt_names:
        print(f"\n{'='*60}")
        print(f"Training with: {opt_name}")
        print(f"{'='*60}")

        # Fresh model per optimizer
        model = DecoderOnlyTransformer(config).to(device)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Model params: {total_params / 1e6:.2f}M")

        optimizer = build_optimizer(opt_name, model)

        total_steps = len(train_loader) * args.epochs
        
        wandb.init(
            project="anlp-assignment2",
            name=f"Part2_{opt_name}",
            config={**vars(args), "optimizer": opt_name, "total_params": total_params},
            reinit=True,
        )

        result = train_one_optimizer(
            opt_name, model, optimizer, train_loader, val_loader, test_loader, tokenizer, device,
            total_steps=total_steps, warmup_steps=args.warmup_steps,
            eval_every=max(1, len(train_loader) // 10)
        )
        results[opt_name] = result

        # Save checkpoint
        os.makedirs("checkpoints", exist_ok=True)
        save_path = f"checkpoints/part2_{opt_name}.pt"
        torch.save(model.state_dict(), save_path)
        print(f"Saved: {save_path}")
        wandb.save(save_path)

        # Log final metrics
        wandb.log({"final/val_loss": result["final_val_loss"], "final/val_ppl": result["final_val_ppl"]})
        wandb.finish()

    # Summary
    print(f"\n{'='*60}")
    print("Part 2 Summary")
    print(f"{'='*60}")
    for name, r in results.items():
        print(f"  {name:12s} | val_loss={r['final_val_loss']:.4f} | val_ppl={r['final_val_ppl']:.2f}")


if __name__ == "__main__":
    main()
