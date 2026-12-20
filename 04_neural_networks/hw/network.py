"""HW04 - Neural Networks.

Implement the spec in spec.pdf. The public API of this file is:

    Dropout    (custom nn.Module - inverted dropout)
    MLP        (configurable feedforward network)

Restrictions: no nn.Dropout, no sklearn.neural_network.

Run tests:   uv run pytest
Check score: uv run python score.py
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Dropout(nn.Module):
    """See spec.pdf."""
    
    def __init__(self, p: float) -> None:
        
        super().__init__()
        
        if not (0 <= p < 1):
            raise ValueError
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p <= 0 or not self.training:
            return x
        mask = torch.rand_like(x) > self.p
        y = x * mask
        return y / (1 - self.p)

# testing to see if it's my personal account that is committing stuff or if it's my school account (which it's supposed to be)
class MLP(nn.Module):
    """See spec.pdf."""

    def __init__(self,
        input_dim: int,
        hidden_dims: list[int],
        output_dim: int,
        dropout_p: float = 0.0,
        use_batchnorm: bool = False
    ) -> None:

        super().__init__()

        self.flatten = nn.Flatten()