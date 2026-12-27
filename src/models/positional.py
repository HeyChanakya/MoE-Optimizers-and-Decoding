"""
Positional encoding modules built from fundamental PyTorch operations.

Implements:
  - SinusoidalPositionalEncoding: Standard fixed sin/cos positional encoding
    (added to token embeddings for C1, C3, C4, C5).
  - RotaryEmbedding (RoPE): Rotary Position Embeddings applied as 2D
    coordinate rotations on Q/K before dot-product attention (C2).

No external positional encoding libraries used.
"""

import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """
    Fixed sinusoidal positional encoding (Vaswani et al., 2017).

    For each position *pos* and dimension *i*:
        PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Registered as a non-trainable buffer.

    Parameters
    ----------
    d_model : int
        Embedding dimension.
    max_len : int
        Maximum sequence length to pre-compute.
    dropout : float
        Dropout rate applied after adding positional encoding.
    """

    def __init__(
        self, d_model: int, max_len: int = 5000, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Pre-compute the full positional encoding table
        pe = torch.zeros(max_len, d_model)  # (max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )  # (d_model/2,)

        pe[:, 0::2] = torch.sin(position * div_term)  # even indices
        pe[:, 1::2] = torch.cos(position * div_term)  # odd indices

        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input embeddings.

        Parameters
        ----------
        x : (B, T, d_model)
            Token embeddings.

        Returns
        -------
        (B, T, d_model)
            Embeddings with positional information added.
        """
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embeddings (RoPE) — Su et al., 2021.

    Applies a 2D rotation on pairs of dimensions of Q and K vectors
    before computing dot-product attention. This injects *relative*
    positional information directly into the attention computation.

    For each dimension pair (2i, 2i+1) at position m:
        q'[2i]   = q[2i]   * cos(m·θ_i) - q[2i+1] * sin(m·θ_i)
        q'[2i+1] = q[2i]   * sin(m·θ_i) + q[2i+1] * cos(m·θ_i)

    where θ_i = 1 / 10000^(2i/d).

    Parameters
    ----------
    d_head : int
        Per-head dimension (must be even).
    max_len : int
        Maximum sequence length to pre-compute.
    base : float
        Base for the frequency computation.
    """

    def __init__(
        self, d_head: int, max_len: int = 5000, base: float = 10000.0
    ) -> None:
        super().__init__()
        assert d_head % 2 == 0, f"d_head must be even for RoPE, got {d_head}"
        self.d_head = d_head

        # Compute frequency bands: θ_i = 1 / base^(2i/d)
        inv_freq = 1.0 / (
            base ** (torch.arange(0, d_head, 2, dtype=torch.float) / d_head)
        )  # (d_head/2,)
        self.register_buffer("inv_freq", inv_freq)

        # Pre-compute cos and sin tables
        self._build_cache(max_len)

    def _build_cache(self, max_len: int) -> None:
        """Pre-compute cos/sin rotation matrices up to max_len."""
        positions = torch.arange(0, max_len, dtype=torch.float)  # (max_len,)
        # Outer product: (max_len, d_head/2)
        freqs = torch.einsum("i,j->ij", positions, self.inv_freq)
        # Double up for full d_head: (max_len, d_head)
        emb = torch.cat([freqs, freqs], dim=-1)

        cos_cache = emb.cos()  # (max_len, d_head)
        sin_cache = emb.sin()  # (max_len, d_head)

        self.register_buffer("cos_cache", cos_cache, persistent=False)
        self.register_buffer("sin_cache", sin_cache, persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        """
        Rearrange x from (..., d) to the 'rotated' form needed for RoPE.
        Splits last dim in half and swaps with sign flip:
            [x1, x2, ..., x_{d/2}, x_{d/2+1}, ..., x_d]
          → [-x_{d/2+1}, ..., -x_d, x1, x2, ..., x_{d/2}]
        """
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat([-x2, x1], dim=-1)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply rotary embeddings to query and key tensors.

        Parameters
        ----------
        q : (B, H, T, d_head)
            Query tensor.
        k : (B, H, T, d_head)
            Key tensor.

        Returns
        -------
        (q_rotated, k_rotated) : each (B, H, T, d_head)
        """
        T = q.size(2)

        # Slice pre-computed tables to sequence length
        cos = self.cos_cache[:T].unsqueeze(0).unsqueeze(0)  # (1, 1, T, d_head)
        sin = self.sin_cache[:T].unsqueeze(0).unsqueeze(0)  # (1, 1, T, d_head)

        # Apply rotation
        q_rotated = q * cos + self._rotate_half(q) * sin
        k_rotated = k * cos + self._rotate_half(k) * sin

        return q_rotated, k_rotated
