"""HW04 - Neural Networks.

Implement the spec in spec.pdf. The public API of this file is:

    Dropout    (custom nn.Module - inverted dropout)
    MLP        (configurable feedforward network)

Restrictions: no nn.Dropout, no sklearn.neural_network.

Run tests:   uv run pytest
Check score: uv run python score.py
"""

from __future__ import annotations

from collections import OrderedDict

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


class MLP(nn.Module):
    """See spec.pdf."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        output_dim: int,
        dropout_p: float = 0.0,
        use_batchnorm: bool = False,
    ) -> None:
        super().__init__()

        layers_dict: OrderedDict[str, nn.Module] = OrderedDict(
            [("input layer: Flatten", nn.Flatten())]
        ) # yeah we've got cool names in our sequence.
        # I may not write comments but I do name my layers
        prev_dim = input_dim
        for index, h in enumerate(hidden_dims, start=1):
            layers_dict[f"hidden layer {index}: Linear"] = nn.Linear(prev_dim, h)
            if use_batchnorm:
                layers_dict[f"hidden layer {index}: BatchNorm1d"] = nn.BatchNorm1d(h)
            layers_dict[f"hidden layer {index}: ReLU"] = nn.ReLU()
            if dropout_p > 0:
                layers_dict[f"hidden layer {index}: Dropout"] = Dropout(dropout_p)
            prev_dim = h

        layers_dict["output layer: Linear"] = nn.Linear(prev_dim, output_dim)

        self.layers = nn.Sequential(layers_dict)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers.forward(x)