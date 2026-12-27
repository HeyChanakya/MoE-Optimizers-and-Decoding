"""
Attention modules built from fundamental PyTorch operations.

Implements:
  - ScaledDotProductAttention: Q·K^T/√d_k with causal and padding masking
  - MultiHeadAttention (MHA): Standard multi-head attention with linear
    projections — NO for-loops over heads, NO nn.MultiheadAttention.
  - GroupedQueryAttention (GQA): Multi-head attention with fewer KV heads
    (H_Q > H_KV), repeating KV heads to match query heads.

All projections use nn.Linear; attention is computed via torch.matmul.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .positional import RotaryEmbedding


class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention.

    Computes:
        Attention(Q, K, V) = softmax(Q·K^T / √d_k + mask) · V

    Parameters
    ----------
    dropout : float
        Attention dropout rate.
    """

    def __init__(self, dropout: float = 0.0) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        q : (B, H, T_q, d_k)
        k : (B, H, T_k, d_k)
        v : (B, H, T_k, d_v)
        mask : Optional (B, 1, T_q, T_k) or (B, 1, 1, T_k)
            Boolean mask — True at positions to MASK (set to -inf).

        Returns
        -------
        output : (B, H, T_q, d_v)
        attn_weights : (B, H, T_q, T_k)
        """
        d_k = q.size(-1)
        # (B, H, T_q, d_k) @ (B, H, d_k, T_k) -> (B, H, T_q, T_k)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # (B, H, T_q, T_k) @ (B, H, T_k, d_v) -> (B, H, T_q, d_v)
        output = torch.matmul(attn_weights, v)

        return output, attn_weights


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention (MHA) from scratch.

    All H heads computed in parallel via reshape — no for-loops.

    Parameters
    ----------
    d_model : int
        Model dimension.
    num_heads : int
        Number of attention heads.
    dropout : float
        Attention dropout rate.
    rope : Optional[RotaryEmbedding]
        If provided, apply RoPE to Q and K before attention.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        rope: Optional[RotaryEmbedding] = None,
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0, (
            f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
        )

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Linear projections (all heads packed together)
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.attention = ScaledDotProductAttention(dropout=dropout)
        self.rope = rope

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Reshape (B, T, d_model) -> (B, H, T, d_k) for multi-head attention.
        """
        B, T, _ = x.shape
        return x.view(B, T, self.num_heads, self.d_k).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Reshape (B, H, T, d_k) -> (B, T, d_model) after attention.
        """
        B, H, T, d_k = x.shape
        return x.transpose(1, 2).contiguous().view(B, T, self.d_model)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        query : (B, T_q, d_model)
        key   : (B, T_k, d_model)
        value : (B, T_k, d_model)
        mask  : Optional, boolean mask for attention.

        Returns
        -------
        output : (B, T_q, d_model)
        attn_weights : (B, H, T_q, T_k)
        """
        # Project and split into heads
        q = self._split_heads(self.W_q(query))   # (B, H, T_q, d_k)
        k = self._split_heads(self.W_k(key))     # (B, H, T_k, d_k)
        v = self._split_heads(self.W_v(value))   # (B, H, T_k, d_v)

        # Apply RoPE if provided
        if self.rope is not None:
            q, k = self.rope(q, k)

        # Scaled dot-product attention
        attn_out, attn_weights = self.attention(q, k, v, mask=mask)

        # Merge heads and project output
        output = self.W_o(self._merge_heads(attn_out))  # (B, T_q, d_model)

        return output, attn_weights


class GroupedQueryAttention(nn.Module):
    """
    Grouped-Query Attention (GQA) — Ainslie et al., 2023.

    Uses fewer KV heads than query heads (H_Q > H_KV). Each group of
    (H_Q / H_KV) query heads shares the same key-value head.

    Parameters
    ----------
    d_model : int
        Model dimension.
    num_q_heads : int
        Number of query heads.
    num_kv_heads : int
        Number of key-value heads (must divide num_q_heads evenly).
    dropout : float
        Attention dropout rate.
    rope : Optional[RotaryEmbedding]
        If provided, apply RoPE to Q and K.
    """

    def __init__(
        self,
        d_model: int,
        num_q_heads: int,
        num_kv_heads: int,
        dropout: float = 0.0,
        rope: Optional[RotaryEmbedding] = None,
    ) -> None:
        super().__init__()
        assert d_model % num_q_heads == 0, (
            f"d_model ({d_model}) must be divisible by num_q_heads ({num_q_heads})"
        )
        assert num_q_heads % num_kv_heads == 0, (
            f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
        )

        self.d_model = d_model
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.d_k = d_model // num_q_heads
        self.groups = num_q_heads // num_kv_heads  # how many Q heads per KV head

        # Q projection: full num_q_heads
        self.W_q = nn.Linear(d_model, num_q_heads * self.d_k, bias=False)
        # K, V projections: reduced num_kv_heads
        self.W_k = nn.Linear(d_model, num_kv_heads * self.d_k, bias=False)
        self.W_v = nn.Linear(d_model, num_kv_heads * self.d_k, bias=False)
        # Output projection
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.attention = ScaledDotProductAttention(dropout=dropout)
        self.rope = rope

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        query : (B, T_q, d_model)
        key   : (B, T_k, d_model)
        value : (B, T_k, d_model)
        mask  : Optional boolean mask.

        Returns
        -------
        output : (B, T_q, d_model)
        attn_weights : (B, H_Q, T_q, T_k)
        """
        B, T_q, _ = query.shape
        T_k = key.size(1)

        # Project
        q = self.W_q(query).view(B, T_q, self.num_q_heads, self.d_k).transpose(1, 2)
        # (B, H_Q, T_q, d_k)

        k = self.W_k(key).view(B, T_k, self.num_kv_heads, self.d_k).transpose(1, 2)
        # (B, H_KV, T_k, d_k)

        v = self.W_v(value).view(B, T_k, self.num_kv_heads, self.d_k).transpose(1, 2)
        # (B, H_KV, T_k, d_k)

        # Expand KV heads to match Q heads via repeat_interleave
        k = k.repeat_interleave(self.groups, dim=1)  # (B, H_Q, T_k, d_k)
        v = v.repeat_interleave(self.groups, dim=1)  # (B, H_Q, T_k, d_k)

        # Apply RoPE if provided
        if self.rope is not None:
            q, k = self.rope(q, k)

        # Attention
        attn_out, attn_weights = self.attention(q, k, v, mask=mask)
        # attn_out: (B, H_Q, T_q, d_k)

        # Merge heads
        output = attn_out.transpose(1, 2).contiguous().view(B, T_q, self.d_model)
        output = self.W_o(output)

        return output, attn_weights
