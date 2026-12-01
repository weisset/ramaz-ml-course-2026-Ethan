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


class MLP(nn.Module):
    """See spec.pdf."""
