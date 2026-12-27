import math
from typing import Optional, Tuple, Dict
import torch
import torch.nn as nn

from ..models.attention import MultiHeadAttention
from ..models.norm import CustomLayerNorm
from ..models.positional import SinusoidalPositionalEncoding

from .moe import get_ffn, TransformerConfig

class DecoderOnlyBlock(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.norm1 = CustomLayerNorm(config.d_model)
        self.self_attn = MultiHeadAttention(
            config.d_model, config.n_heads, dropout=config.dropout
        )
        self.norm2 = CustomLayerNorm(config.d_model)
        self.ffn = get_ffn(config)
        self.dropout = nn.Dropout(config.dropout)
        
    def forward(
        self, x: torch.Tensor, causal_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        # Pre-Norm causal self-attention
        normed_x = self.norm1(x)
        attn_out, _ = self.self_attn(normed_x, normed_x, normed_x, mask=causal_mask)
        x = x + self.dropout(attn_out)
        
        # Pre-Norm FFN
        normed_x = self.norm2(x)
        ffn_out, expert_info = self.ffn(normed_x)
        x = x + self.dropout(ffn_out)
        
        return x, expert_info

class DecoderOnlyTransformer(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model, padding_idx=0)
        self.pos_encoding = SinusoidalPositionalEncoding(
            config.d_model, max_len=config.n_ctx, dropout=config.dropout
        )
        self.embed_scale = math.sqrt(config.d_model)
        
        self.layers = nn.ModuleList([
            DecoderOnlyBlock(config) for _ in range(config.n_layers)
        ])
        self.final_norm = CustomLayerNorm(config.d_model)
        self.output_proj = nn.Linear(config.d_model, config.vocab_size, bias=False)
        
        # Weight tying: input embeddings <-> output projection
        self.output_proj.weight = self.embedding.weight
        
        # Initialize weights
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
                
    def forward(
        self, input_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, list]:
        """
        Returns:
            logits: (B, T, vocab_size)
            expert_usages: List of dicts containing expert usage stats per layer
        """
        B, T = input_ids.shape
        device = input_ids.device
        
        # Causal mask (B, 1, T, T)
        causal_mask = torch.triu(
            torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1
        ).unsqueeze(0).unsqueeze(0)
        
        x = self.embedding(input_ids) * self.embed_scale
        x = self.pos_encoding(x)
        
        all_expert_info = []
        for layer in self.layers:
            x, expert_info = layer(x, causal_mask)
            all_expert_info.append(expert_info)
            
        x = self.final_norm(x)
        logits = self.output_proj(x)
        
        return logits, all_expert_info
