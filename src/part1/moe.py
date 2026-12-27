import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any

@dataclass
class TransformerConfig:
    vocab_size: int
    d_model: int
    n_ctx: int
    n_layers: int
    n_heads: int
    ffn_type: int  # 1 to 5
    dropout: float = 0.1
    aux_loss_weight: float = 0.01

def load_balance_loss(probs: torch.Tensor, expert_indices: torch.Tensor, num_experts: int) -> torch.Tensor:
    if probs.numel() == 0:
        return torch.tensor(0.0, device=probs.device)
    one_hot = torch.zeros_like(probs)
    weight = 1.0 / expert_indices.size(1)
    one_hot.scatter_(1, expert_indices, weight)
    f = one_hot.mean(0)
    p = probs.mean(0)
    return num_experts * (f * p).sum()

class MLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w2(self.act(self.w1(x))))

class StandardFFN(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        d_ff = 4 * config.d_model
        self.mlp = MLP(config.d_model, d_ff, config.dropout)
        
    def forward(self, x: torch.Tensor):
        return self.mlp(x), {"expert_idx": None, "aux_loss": torch.tensor(0.0, device=x.device)}

class MoETop1(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.num_experts = 4
        d_ff = config.d_model 
        
        self.router = nn.Linear(config.d_model, self.num_experts, bias=False)
        self.experts = nn.ModuleList([MLP(config.d_model, d_ff, config.dropout) for _ in range(self.num_experts)])
        
    def forward(self, x: torch.Tensor):
        B, T, D = x.shape
        x_flat = x.view(-1, D)
        
        logits = self.router(x_flat)
        probs = F.softmax(logits, dim=-1)
        
        top1_probs, top1_indices = probs.max(dim=-1, keepdim=True)
        
        out = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            mask = (top1_indices.squeeze(-1) == i)
            if mask.any():
                out[mask] = expert(x_flat[mask]) * top1_probs[mask]
                
        aux_loss = load_balance_loss(probs, top1_indices, self.num_experts)
        # Return top_indices of shape (B, T, 1) so train.py can calculate per-language usage
        return out.view(B, T, D), {"expert_idx": top1_indices.view(B, T, 1), "aux_loss": aux_loss}

class MoETop2(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.num_experts = 4
        d_ff = config.d_model
        
        self.router = nn.Linear(config.d_model, self.num_experts, bias=False)
        self.experts = nn.ModuleList([MLP(config.d_model, d_ff, config.dropout) for _ in range(self.num_experts)])
        
    def forward(self, x: torch.Tensor):
        B, T, D = x.shape
        x_flat = x.view(-1, D)
        
        logits = self.router(x_flat)
        probs = F.softmax(logits, dim=-1)
        
        top2_probs, top2_indices = torch.topk(probs, 2, dim=-1)
        top2_probs = top2_probs / top2_probs.sum(dim=-1, keepdim=True)
        
        out = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            mask1 = (top2_indices[:, 0] == i)
            mask2 = (top2_indices[:, 1] == i)
            mask = mask1 | mask2
            
            if mask.any():
                prob1 = torch.where(mask1, top2_probs[:, 0], torch.zeros_like(top2_probs[:, 0]))
                prob2 = torch.where(mask2, top2_probs[:, 1], torch.zeros_like(top2_probs[:, 1]))
                expert_prob = (prob1 + prob2)[mask].unsqueeze(-1)
                out[mask] += expert(x_flat[mask]) * expert_prob
                
        aux_loss = load_balance_loss(probs, top2_indices, self.num_experts)
        return out.view(B, T, D), {"expert_idx": top2_indices.view(B, T, 2), "aux_loss": aux_loss}

class MoEShared(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.num_routed = 3
        d_ff = config.d_model
        
        self.shared_expert = MLP(config.d_model, d_ff, config.dropout)
        self.router = nn.Linear(config.d_model, self.num_routed, bias=False)
        self.routed_experts = nn.ModuleList([MLP(config.d_model, d_ff, config.dropout) for _ in range(self.num_routed)])
        
    def forward(self, x: torch.Tensor):
        B, T, D = x.shape
        x_flat = x.view(-1, D)
        
        shared_out = self.shared_expert(x_flat)
        
        logits = self.router(x_flat)
        probs = F.softmax(logits, dim=-1)
        top1_probs, top1_indices = probs.max(dim=-1, keepdim=True)
        
        routed_out = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.routed_experts):
            mask = (top1_indices.squeeze(-1) == i)
            if mask.any():
                routed_out[mask] = expert(x_flat[mask]) * top1_probs[mask]
                
        out = shared_out + routed_out
        aux_loss = load_balance_loss(probs, top1_indices, self.num_routed)
        # Shift routed indices by 1 since expert 0 is shared
        shifted_indices = top1_indices + 1
        return out.view(B, T, D), {"expert_idx": shifted_indices.view(B, T, 1), "aux_loss": aux_loss}

class MoEMatchedActive(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.num_experts = 4
        d_ff = 2 * config.d_model
        
        self.router = nn.Linear(config.d_model, self.num_experts, bias=False)
        self.experts = nn.ModuleList([MLP(config.d_model, d_ff, config.dropout) for _ in range(self.num_experts)])
        
    def forward(self, x: torch.Tensor):
        B, T, D = x.shape
        x_flat = x.view(-1, D)
        
        logits = self.router(x_flat)
        probs = F.softmax(logits, dim=-1)
        
        top2_probs, top2_indices = torch.topk(probs, 2, dim=-1)
        top2_probs = top2_probs / top2_probs.sum(dim=-1, keepdim=True)
        
        out = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            mask1 = (top2_indices[:, 0] == i)
            mask2 = (top2_indices[:, 1] == i)
            mask = mask1 | mask2
            
            if mask.any():
                prob1 = torch.where(mask1, top2_probs[:, 0], torch.zeros_like(top2_probs[:, 0]))
                prob2 = torch.where(mask2, top2_probs[:, 1], torch.zeros_like(top2_probs[:, 1]))
                expert_prob = (prob1 + prob2)[mask].unsqueeze(-1)
                out[mask] += expert(x_flat[mask]) * expert_prob
                
        aux_loss = load_balance_loss(probs, top2_indices, self.num_experts)
        return out.view(B, T, D), {"expert_idx": top2_indices.view(B, T, 2), "aux_loss": aux_loss}

def get_ffn(config: TransformerConfig):
    if config.ffn_type == 1:
        return StandardFFN(config)
    elif config.ffn_type == 2:
        return MoETop1(config)
    elif config.ffn_type == 3:
        return MoETop2(config)
    elif config.ffn_type == 4:
        return MoEShared(config)
    elif config.ffn_type == 5:
        return MoEMatchedActive(config)
    else:
        raise ValueError(f"Unknown FFN type: {config.ffn_type}")
