"""
Custom normalization layers built from fundamental PyTorch operations.

Implements:
  - CustomLayerNorm: Pre-Layer Normalization with learnable γ and β
  - RMSNorm: Root Mean Square Layer Normalization with learnable γ

No usage of nn.LayerNorm — all computed from torch primitives.
"""

import torch
import torch.nn as nn


class CustomLayerNorm(nn.Module):
    """
    Layer Normalization computed from scratch.

    Formula:
        y = γ · (x - μ) / √(σ² + ε) + β

    where μ and σ² are computed over the last dimension.

    Parameters
    ----------
    d_model : int
        Feature dimension (normalized over this axis).
    eps : float
        Small constant for numerical stability.
    """

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))   # learnable scale
        self.beta = nn.Parameter(torch.zeros(d_model))    # learnable shift

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (*, d_model)
            Input tensor.

        Returns
        -------
        (*, d_model)
            Normalized tensor.
        """
        # Mean and variance over last dimension
        mean = x.mean(dim=-1, keepdim=True)               # (*, 1)
        var = x.var(dim=-1, keepdim=True, unbiased=False)  # (*, 1)

        # Normalize
        x_norm = (x - mean) / torch.sqrt(var + self.eps)

        # Scale and shift
        return self.gamma * x_norm + self.beta


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.

    Formula:
        y = x / √(mean(x²) + ε) · γ

    No mean-centering (no β parameter), making it slightly faster and
    more parameter-efficient than standard LayerNorm.

    Parameters
    ----------
    d_model : int
        Feature dimension.
    eps : float
        Small constant for numerical stability.
    """

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))  # learnable scale only

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (*, d_model)
            Input tensor.

        Returns
        -------
        (*, d_model)
            RMS-normalized tensor.
        """
        # Root mean square
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

        # Normalize and scale
        return (x / rms) * self.gamma
