"""
Transformer Seq2Seq architecture with modular, swappable components.

Implements:
  - FeedForward: Two-layer MLP with GELU activation
  - EncoderBlock: Pre-Norm self-attention + FFN
  - DecoderBlock: Pre-Norm causal self-attention + cross-attention + FFN
  - TransformerEncoder: Embedding → PosEnc → N × EncoderBlock
  - TransformerDecoder: Embedding → PosEnc → N × DecoderBlock → Linear
  - Seq2SeqTransformer: Full encoder-decoder model with greedy_decode()
  - build_model(): Factory function for configs C1-C4

All built from scratch — no nn.Transformer* or nn.MultiheadAttention.
"""

import math
from typing import Optional, Tuple, Type

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import MultiHeadAttention, GroupedQueryAttention
from .norm import CustomLayerNorm, RMSNorm
from .positional import SinusoidalPositionalEncoding, RotaryEmbedding


# ---------------------------------------------------------------------------
# Feed-Forward Network
# ---------------------------------------------------------------------------
class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network.

    FFN(x) = Linear(GELU(Linear(x)))

    Parameters
    ----------
    d_model : int
        Model dimension.
    d_ff : int
        Inner feed-forward dimension (typically 4 * d_model).
    dropout : float
        Dropout rate.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.linear2(F.gelu(self.linear1(x))))


# ---------------------------------------------------------------------------
# Encoder Block
# ---------------------------------------------------------------------------
class EncoderBlock(nn.Module):
    """
    Single Transformer Encoder block with Pre-LayerNorm.

    Architecture:
        x = x + SelfAttention(Norm(x))
        x = x + FFN(Norm(x))

    Parameters
    ----------
    d_model : int
        Model dimension.
    attention : nn.Module
        Multi-head attention module (MHA or GQA).
    norm_class : Type[nn.Module]
        Normalization class (CustomLayerNorm or RMSNorm).
    d_ff : int
        Feed-forward inner dimension.
    dropout : float
        Dropout rate.
    """

    def __init__(
        self,
        d_model: int,
        attention: nn.Module,
        norm_class: Type[nn.Module],
        d_ff: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = norm_class(d_model)
        self.attn = attention
        self.norm2 = norm_class(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, S, d_model)
            Encoder input.
        src_mask : Optional (B, 1, 1, S)
            Padding mask.

        Returns
        -------
        (B, S, d_model)
        """
        # Pre-Norm self-attention
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, mask=src_mask)
        x = x + self.dropout(attn_out)

        # Pre-Norm FFN
        normed = self.norm2(x)
        ffn_out = self.ffn(normed)
        x = x + self.dropout(ffn_out)

        return x


# ---------------------------------------------------------------------------
# Decoder Block
# ---------------------------------------------------------------------------
class DecoderBlock(nn.Module):
    """
    Single Transformer Decoder block with Pre-LayerNorm.

    Architecture:
        x = x + CausalSelfAttention(Norm(x))
        x = x + CrossAttention(Norm(x), encoder_out)
        x = x + FFN(Norm(x))

    Parameters
    ----------
    d_model : int
        Model dimension.
    self_attention : nn.Module
        Self-attention module for causal attention.
    cross_attention : nn.Module
        Cross-attention module attending to encoder output.
    norm_class : Type[nn.Module]
        Normalization class.
    d_ff : int
        Feed-forward inner dimension.
    dropout : float
        Dropout rate.
    """

    def __init__(
        self,
        d_model: int,
        self_attention: nn.Module,
        cross_attention: nn.Module,
        norm_class: Type[nn.Module],
        d_ff: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = norm_class(d_model)
        self.self_attn = self_attention
        self.norm2 = norm_class(d_model)
        self.cross_attn = cross_attention
        self.norm3 = norm_class(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        encoder_out: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, T, d_model)
            Decoder input.
        encoder_out : (B, S, d_model)
            Encoder output.
        tgt_mask : Optional (B, 1, T, T)
            Causal + padding mask for self-attention.
        src_mask : Optional (B, 1, 1, S)
            Padding mask for cross-attention keys.

        Returns
        -------
        (B, T, d_model)
        """
        # Pre-Norm causal self-attention
        normed = self.norm1(x)
        self_attn_out, _ = self.self_attn(normed, normed, normed, mask=tgt_mask)
        x = x + self.dropout(self_attn_out)

        # Pre-Norm cross-attention
        normed = self.norm2(x)
        cross_attn_out, _ = self.cross_attn(normed, encoder_out, encoder_out, mask=src_mask)
        x = x + self.dropout(cross_attn_out)

        # Pre-Norm FFN
        normed = self.norm3(x)
        ffn_out = self.ffn(normed)
        x = x + self.dropout(ffn_out)

        return x


# ---------------------------------------------------------------------------
# Transformer Encoder
# ---------------------------------------------------------------------------
class TransformerEncoder(nn.Module):
    """
    Full Transformer Encoder stack.

    Embedding → Positional Encoding → N × EncoderBlock → Final Norm

    Parameters
    ----------
    vocab_size : int
        Source vocabulary size.
    d_model : int
        Model dimension.
    num_layers : int
        Number of encoder blocks.
    num_heads : int
        Number of attention heads.
    d_ff : int
        Feed-forward inner dimension.
    norm_class : Type[nn.Module]
        Normalization class.
    pos_encoding : Optional[nn.Module]
        Positional encoding module (SinusoidalPE or None for RoPE).
    rope : Optional[RotaryEmbedding]
        RoPE module (passed to attention if used).
    attention_class : str
        'mha' or 'gqa'.
    num_kv_heads : Optional[int]
        KV heads for GQA.
    dropout : float
        Dropout rate.
    max_len : int
        Max sequence length.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        norm_class: Type[nn.Module] = CustomLayerNorm,
        pos_encoding: Optional[nn.Module] = None,
        rope: Optional[RotaryEmbedding] = None,
        attention_class: str = "mha",
        num_kv_heads: Optional[int] = None,
        dropout: float = 0.1,
        max_len: int = 512,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoding = pos_encoding
        self.embed_scale = math.sqrt(d_model)

        # Build encoder layers
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            if attention_class == "gqa":
                attn = GroupedQueryAttention(
                    d_model, num_heads, num_kv_heads or 2,
                    dropout=dropout, rope=rope,
                )
            else:
                attn = MultiHeadAttention(
                    d_model, num_heads, dropout=dropout, rope=rope,
                )
            self.layers.append(
                EncoderBlock(d_model, attn, norm_class, d_ff, dropout)
            )

        self.final_norm = norm_class(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        src : (B, S) token IDs
        src_mask : Optional (B, 1, 1, S)

        Returns
        -------
        (B, S, d_model) encoder output
        """
        x = self.embedding(src) * self.embed_scale

        if self.pos_encoding is not None:
            x = self.pos_encoding(x)
        else:
            x = self.dropout(x)

        for layer in self.layers:
            x = layer(x, src_mask)

        return self.final_norm(x)


# ---------------------------------------------------------------------------
# Transformer Decoder
# ---------------------------------------------------------------------------
class TransformerDecoder(nn.Module):
    """
    Full Transformer Decoder stack.

    Embedding → Positional Encoding → N × DecoderBlock → Final Norm → Linear

    Parameters
    ----------
    vocab_size : int
        Target vocabulary size.
    d_model : int
        Model dimension.
    num_layers : int
        Number of decoder blocks.
    num_heads : int
        Number of attention heads.
    d_ff : int
        Feed-forward inner dimension.
    norm_class : Type[nn.Module]
        Normalization class.
    pos_encoding : Optional[nn.Module]
        Positional encoding module.
    rope : Optional[RotaryEmbedding]
        RoPE module.
    attention_class : str
        'mha' or 'gqa'.
    num_kv_heads : Optional[int]
        KV heads for GQA.
    dropout : float
        Dropout rate.
    max_len : int
        Max sequence length.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        norm_class: Type[nn.Module] = CustomLayerNorm,
        pos_encoding: Optional[nn.Module] = None,
        rope: Optional[RotaryEmbedding] = None,
        attention_class: str = "mha",
        num_kv_heads: Optional[int] = None,
        dropout: float = 0.1,
        max_len: int = 512,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoding = pos_encoding
        self.embed_scale = math.sqrt(d_model)

        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            # Self-attention
            if attention_class == "gqa":
                self_attn = GroupedQueryAttention(
                    d_model, num_heads, num_kv_heads or 2,
                    dropout=dropout, rope=rope,
                )
                cross_attn = GroupedQueryAttention(
                    d_model, num_heads, num_kv_heads or 2,
                    dropout=dropout,  # No RoPE for cross-attention
                )
            else:
                self_attn = MultiHeadAttention(
                    d_model, num_heads, dropout=dropout, rope=rope,
                )
                cross_attn = MultiHeadAttention(
                    d_model, num_heads, dropout=dropout,  # No RoPE for cross-attn
                )
            self.layers.append(
                DecoderBlock(d_model, self_attn, cross_attn, norm_class, d_ff, dropout)
            )

        self.final_norm = norm_class(d_model)
        self.output_proj = nn.Linear(d_model, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        tgt: torch.Tensor,
        encoder_out: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        tgt : (B, T) target token IDs
        encoder_out : (B, S, d_model)
        tgt_mask : Optional (B, 1, T, T)
        src_mask : Optional (B, 1, 1, S)

        Returns
        -------
        (B, T, vocab_size) logits
        """
        x = self.embedding(tgt) * self.embed_scale

        if self.pos_encoding is not None:
            x = self.pos_encoding(x)
        else:
            x = self.dropout(x)

        for layer in self.layers:
            x = layer(x, encoder_out, tgt_mask, src_mask)

        x = self.final_norm(x)
        logits = self.output_proj(x)  # (B, T, vocab_size)

        return logits


# ---------------------------------------------------------------------------
# Seq2Seq Transformer
# ---------------------------------------------------------------------------
class Seq2SeqTransformer(nn.Module):
    """
    Complete Encoder-Decoder Seq2Seq Transformer.

    Parameters
    ----------
    encoder : TransformerEncoder
    decoder : TransformerDecoder
    """

    def __init__(
        self, encoder: TransformerEncoder, decoder: TransformerDecoder
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(
        self,
        src: torch.Tensor,
        tgt_input: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Full forward pass for training.

        Parameters
        ----------
        src : (B, S) source token IDs
        tgt_input : (B, T) target input token IDs (teacher forcing)
        src_mask : Optional padding mask for encoder
        tgt_mask : Optional causal + padding mask for decoder

        Returns
        -------
        (B, T, tgt_vocab_size) logits
        """
        encoder_out = self.encoder(src, src_mask)
        logits = self.decoder(tgt_input, encoder_out, tgt_mask, src_mask)
        return logits

    @torch.no_grad()
    def greedy_decode(
        self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor],
        max_len: int,
        bos_id: int = 1,
        eos_id: int = 2,
    ) -> torch.Tensor:
        """
        Greedy decoding at inference time.

        Parameters
        ----------
        src : (B, S) source token IDs
        src_mask : Optional padding mask
        max_len : int
            Maximum decode length.
        bos_id : int
            BOS token ID.
        eos_id : int
            EOS token ID.

        Returns
        -------
        (B, T) decoded token IDs
        """
        B = src.size(0)
        device = src.device

        encoder_out = self.encoder(src, src_mask)

        # Start with BOS
        ys = torch.full((B, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        for _ in range(max_len - 1):
            T = ys.size(1)
            # Build causal mask for current decode length
            tgt_mask = torch.triu(
                torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1
            ).unsqueeze(0).unsqueeze(0)  # (1, 1, T, T)

            logits = self.decoder(ys, encoder_out, tgt_mask, src_mask)
            # Take last position prediction
            next_token = logits[:, -1, :].argmax(dim=-1)  # (B,)

            # Don't change finished sequences
            next_token = next_token.masked_fill(finished, eos_id)
            ys = torch.cat([ys, next_token.unsqueeze(1)], dim=1)

            # Mark finished
            finished = finished | (next_token == eos_id)
            if finished.all():
                break

        return ys


# ---------------------------------------------------------------------------
# Model Factory
# ---------------------------------------------------------------------------
def build_model(
    config: str,
    src_vocab_size: int,
    tgt_vocab_size: int,
    d_model: int = 256,
    num_layers: int = 4,
    num_heads: int = 8,
    d_ff: int = 1024,
    dropout: float = 0.1,
    max_len: int = 512,
    num_kv_heads: int = 2,
) -> Seq2SeqTransformer:
    """
    Factory function to build a Seq2SeqTransformer for a given config.

    Parameters
    ----------
    config : str
        One of 'c1', 'c2', 'c3', 'c4'.
        (C5/BLT uses a different architecture, see blt.py)
    src_vocab_size : int
        Source vocabulary size.
    tgt_vocab_size : int
        Target vocabulary size.
    d_model : int
        Model dimension.
    num_layers : int
        Number of encoder/decoder layers.
    num_heads : int
        Number of attention heads.
    d_ff : int
        Feed-forward inner dimension.
    dropout : float
        Dropout rate.
    max_len : int
        Max sequence length.
    num_kv_heads : int
        KV heads for GQA (only used in C3).

    Returns
    -------
    Seq2SeqTransformer
    """
    config = config.lower()
    d_head = d_model // num_heads

    # --- Determine components based on config ---

    # Normalization
    if config == "c4":
        norm_class = RMSNorm
    else:
        norm_class = CustomLayerNorm

    # Positional encoding & RoPE
    if config == "c2":
        # RoPE: no additive positional encoding
        enc_pos = None
        dec_pos = None
        rope = RotaryEmbedding(d_head, max_len=max_len)
    else:
        # Sinusoidal PE for C1, C3, C4
        enc_pos = SinusoidalPositionalEncoding(d_model, max_len=max_len, dropout=dropout)
        dec_pos = SinusoidalPositionalEncoding(d_model, max_len=max_len, dropout=dropout)
        rope = None

    # Attention type
    if config == "c3":
        attention_class = "gqa"
    else:
        attention_class = "mha"

    # --- Build encoder ---
    encoder = TransformerEncoder(
        vocab_size=src_vocab_size,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        d_ff=d_ff,
        norm_class=norm_class,
        pos_encoding=enc_pos,
        rope=rope,
        attention_class=attention_class,
        num_kv_heads=num_kv_heads if config == "c3" else None,
        dropout=dropout,
        max_len=max_len,
    )

    # --- Build decoder ---
    decoder = TransformerDecoder(
        vocab_size=tgt_vocab_size,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        d_ff=d_ff,
        norm_class=norm_class,
        pos_encoding=dec_pos,
        rope=rope,
        attention_class=attention_class,
        num_kv_heads=num_kv_heads if config == "c3" else None,
        dropout=dropout,
        max_len=max_len,
    )

    model = Seq2SeqTransformer(encoder, decoder)

    # Initialize weights (Xavier uniform for linear layers)
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    return model
