import os
import math
import argparse
import wandb
import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

try:
    import sacrebleu
    SACREBLEU_AVAILABLE = True
except ImportError:
    SACREBLEU_AVAILABLE = False

from .dataset import get_dataloaders
from .moe import TransformerConfig
from .transformer import DecoderOnlyTransformer

VI_ID = 3
JA_ID = 4
EN_ID = 5
EOS_ID = 2

def calculate_perplexity(loss):
    return torch.exp(torch.tensor(loss)).item()

def get_lr(step, warmup_steps, total_steps, peak_lr):
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (0.1 + 0.9 * cosine)

@torch.no_grad()
def greedy_decode(model, prompt_ids, max_new_tokens, eos_id, device, n_ctx):
    model.eval()
    ids = prompt_ids.to(device)
    for _ in range(max_new_tokens):
        if ids.size(1) >= n_ctx:
            break
        logits, _ = model(ids)
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_id], dim=1)
        if next_id.item() == eos_id:
            break
    return ids[0].tolist()

@torch.no_grad()
def compute_bleu(model, test_loader, tokenizer, device, n_ctx, max_samples=50):
    if not SACREBLEU_AVAILABLE:
        print("sacrebleu not available, skipping BLEU.")
        return 0.0
        
    model.eval()
    hyps, refs = [], []
    
    for input_ids, labels in test_loader:
        for seq in input_ids:
            ids = seq.tolist()
            try:
                # Find the <en> token which acts as the boundary
                split_pos = ids.index(EN_ID) + 1
            except ValueError:
                continue
                
            src_prompt = torch.tensor([ids[:split_pos]], dtype=torch.long)
            
            try:
                ref_end = ids.index(EOS_ID, split_pos)
            except ValueError:
                ref_end = len(ids)
                
            ref_ids = ids[split_pos:ref_end]
            
            generated = greedy_decode(model, src_prompt, 128, EOS_ID, device, n_ctx)
            hyp_ids = generated[split_pos:]
            
            if hyp_ids and hyp_ids[-1] == EOS_ID:
                hyp_ids = hyp_ids[:-1]
                
            hyp = tokenizer.decode(hyp_ids).strip()
            ref = tokenizer.decode(ref_ids).strip()
            
            hyps.append(hyp)
            refs.append(ref)
            
            if len(hyps) >= max_samples:
                break
        if len(hyps) >= max_samples:
            break
            
    result = sacrebleu.corpus_bleu(hyps, [refs])
    return result.score

@torch.no_grad()
def evaluate(model, val_loader, device, variant, config, tokenizer):
    model.eval()
    total_loss = 0
    total_tokens = 0
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    
    num_experts = 4
    n_layers = config.n_layers
    
    counts_vi = np.zeros((n_layers, num_experts), dtype=np.float64)
    counts_ja = np.zeros((n_layers, num_experts), dtype=np.float64)
    
    with torch.no_grad():
        for input_ids, labels in tqdm(val_loader, desc="Evaluating"):
            input_ids, labels = input_ids.to(device), labels.to(device)
            logits, expert_info = model(input_ids)
            
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = criterion(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            
            num_tokens = (shift_labels != -100).sum().item()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens
            
            if variant != 1:
                # input_ids[:, 1] contains the language ID
                is_vi = (input_ids[:, 1] == VI_ID)
                is_ja = (input_ids[:, 1] == JA_ID)
                
                for layer_idx, info in enumerate(expert_info):
                    expert_idx = info.get("expert_idx") # (B, T, K)
                    if expert_idx is not None:
                        for b_idx in range(expert_idx.size(0)):
                            token_experts = expert_idx[b_idx].cpu().numpy().flatten()
                            
                            if is_vi[b_idx]:
                                for e in range(num_experts):
                                    counts_vi[layer_idx, e] += (token_experts == e).sum()
                            elif is_ja[b_idx]:
                                for e in range(num_experts):
                                    counts_ja[layer_idx, e] += (token_experts == e).sum()

    avg_loss = total_loss / max(1, total_tokens)
    perplexity = calculate_perplexity(avg_loss)
    
    heatmap_path = None
    if variant != 1 and MATPLOTLIB_AVAILABLE:
        sums_vi = counts_vi.sum(axis=1, keepdims=True).clip(min=1)
        usage_vi = counts_vi / sums_vi
        
        sums_ja = counts_ja.sum(axis=1, keepdims=True).clip(min=1)
        usage_ja = counts_ja / sums_ja
        
        fig, axes = plt.subplots(1, 2, figsize=(10, max(4, n_layers * 0.5)), squeeze=False)
        
        im0 = axes[0, 0].imshow(usage_vi, aspect="auto", cmap="Blues", vmin=0.0, vmax=1.0)
        axes[0, 0].set_title(f"VI - Variant {variant}")
        axes[0, 0].set_xlabel("Expert Index")
        axes[0, 0].set_ylabel("Layer")
        plt.colorbar(im0, ax=axes[0, 0])
        
        im1 = axes[0, 1].imshow(usage_ja, aspect="auto", cmap="Blues", vmin=0.0, vmax=1.0)
        axes[0, 1].set_title(f"JA - Variant {variant}")
        axes[0, 1].set_xlabel("Expert Index")
        plt.colorbar(im1, ax=axes[0, 1])
        
        plt.tight_layout()
        os.makedirs("assets", exist_ok=True)
        heatmap_path = f"assets/heatmap_variant_{variant}.png"
        plt.savefig(heatmap_path, bbox_inches="tight")
        plt.close(fig)
        
    return avg_loss, perplexity, heatmap_path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", type=int, required=True, choices=[1, 2, 3, 4, 5], 
                        help="FFN Variant: 1 (Dense), 2 (MoE Top1), 3 (MoE Top2), 4 (MoE Shared), 5 (MoE Matched Active)")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=1, help="Number of epochs to train")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    args = parser.parse_args()

    variant_names = {
        1: "Dense",
        2: "MoE_Top1",
        3: "MoE_Top2",
        4: "MoE_Shared",
        5: "MoE_MatchedActive"
    }
    run_name = f"Part1_{variant_names[args.variant]}"
    wandb.init(project="anlp-assignment2", name=run_name, config=vars(args))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, tokenizer = get_dataloaders(
        batch_size=args.batch_size, 
        max_length=args.max_length
    )

    config = TransformerConfig(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=args.d_model,
        n_ctx=args.max_length,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ffn_type=args.variant,
        aux_loss_weight=0.01
    )
    
    model = DecoderOnlyTransformer(config).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params / 1e6:.2f}M")
    wandb.config.update({"total_params": total_params})

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    model.train()
    tokens_processed = 0
    step = 0
    total_steps = len(train_loader) * args.epochs
    
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
    
    for epoch in range(args.epochs): 
        for input_ids, labels in train_loader:
            input_ids, labels = input_ids.to(device), labels.to(device)
            batch_tokens = (labels != -100).sum().item()
            
            optimizer.zero_grad()
            
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available(), dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
                logits, expert_info = model(input_ids)
                
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                
                ce_loss = criterion(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
                
                aux_loss = torch.tensor(0.0, device=device)
                if args.variant != 1:
                    for info in expert_info:
                        aux_loss += info.get("aux_loss", 0.0)
                
                loss = ce_loss + config.aux_loss_weight * aux_loss
                
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            lr = get_lr(step, args.warmup_steps, total_steps, args.lr)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
                
            scaler.step(optimizer)
            scaler.update()
            
            tokens_processed += batch_tokens
            step += 1
            
            if step % 100 == 0:
                wandb.log({
                    "train/ce_loss": ce_loss.item(),
                    "train/aux_loss": aux_loss.item(),
                    "train/loss": loss.item(), 
                    "train/grad_norm": grad_norm.item(),
                    "lr": lr,
                    "train/tokens_processed": tokens_processed,
                    "train/step": step
                })
                print(f"Step {step} | Loss: {loss.item():.4f} | Tokens: {tokens_processed / 1e6:.2f}M")
                
        val_loss, val_ppl, heatmap_path = evaluate(model, val_loader, device, args.variant, config, tokenizer)
        wandb.log({"val/loss": val_loss, "val/perplexity": val_ppl, "val/epoch": epoch})
        if heatmap_path and os.path.exists(heatmap_path):
            wandb.log({"val/expert_heatmap": wandb.Image(heatmap_path)})
            
        print(f"Epoch {epoch} | Val Loss: {val_loss:.4f} | Val PPL: {val_ppl:.4f}")
        model.train()

    print("Final evaluation...")
    val_loss, val_ppl, heatmap_path = evaluate(model, val_loader, device, args.variant, config, tokenizer)
    bleu_score = compute_bleu(model, val_loader, tokenizer, device, config.n_ctx, max_samples=50)
    
    wandb.log({
        "val/final_loss": val_loss, 
        "val/final_perplexity": val_ppl,
        "val/final_bleu": bleu_score
    })
    
    if heatmap_path and os.path.exists(heatmap_path):
        wandb.log({"val/final_expert_heatmap": wandb.Image(heatmap_path)})
        
    print(f"Final Val Loss: {val_loss:.4f} | Final Val PPL: {val_ppl:.4f} | Final BLEU: {bleu_score:.2f}")
    
    os.makedirs("checkpoints", exist_ok=True)
    save_path = f"checkpoints/model_variant_{args.variant}.pt"
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")
    wandb.save(save_path)
    
    wandb.finish()

if __name__ == "__main__":
    main()
