"""Pytest configuration for HW04.

Sets deterministic seeds for reproducibility, and enforces that network.py
does not use torch.nn.Dropout (students must implement Dropout from scratch
as the lecture and spec describe).
"""

from __future__ import annotations

import ast
import random
from pathlib import Path

import pytest
import torch

# ── Deterministic seeds ────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def set_seed() -> None:
    """Set deterministic seeds before every test."""
    random.seed(42)
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic = True


# ── Source loading ─────────────────────────────────────────────────────────────


_NETWORK_SOURCE = (Path(__file__).parent / "network.py").read_text()


# ── Block torch.nn.Dropout in network.py (AST-based, not substring) ────────────
# Students implement Dropout from scratch; using nn.Dropout bypasses the
# learning goal in spec §2. AST walking means we don't trip on the literal
# string "nn.Dropout" appearing in a docstring or comment.


def _torch_import_aliases(tree: ast.AST) -> dict[str, str]:
    """Resolve ordinary import aliases to their qualified PyTorch names."""
    aliases = {"torch": "torch", "nn": "torch.nn"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "torch" or alias.name.startswith("torch."):
                    if alias.asname:
                        aliases[alias.asname] = alias.name
                    else:
                        aliases["torch"] = "torch"
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "torch" or node.module.startswith("torch."):
                for alias in node.names:
                    aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return aliases


def _qualified_torch_name(node: ast.AST, aliases: dict[str, str]) -> str | None:
    """Resolve an imported name or an attribute chain rooted at that name."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id not in aliases:
        return None
    return ".".join([aliases[node.id], *reversed(parts)])


def _uses_torch_nn_dropout(source: str) -> bool:
    """Detect built-in module and functional dropout, including import aliases."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False

    aliases = _torch_import_aliases(tree)
    forbidden = {
        "torch.nn.Dropout",
        "torch.nn.functional.dropout",
        "torch.nn.functional.dropout_",
        "torch.dropout",
        "torch.dropout_",
    }
    # Importing a built-in dropout directly is prohibited even before a call.
    if forbidden.intersection(aliases.values()):
        return True
    return any(
        _qualified_torch_name(node, aliases) in forbidden
        for node in ast.walk(tree)
        if isinstance(node, (ast.Name, ast.Attribute))
    )


@pytest.fixture(autouse=True)
def block_nn_dropout() -> None:
    """Fail if network.py uses PyTorch's built-in dropout anywhere."""
    if _uses_torch_nn_dropout(_NETWORK_SOURCE):
        pytest.fail(
            "network.py must NOT use PyTorch's built-in dropout - neither the "
            "module form (torch.nn.Dropout) nor the functional form "
            "(torch.nn.functional.dropout / F.dropout / torch.dropout). "
            "Implement Dropout from scratch as a subclass of nn.Module, "
            "using self.training and the inverted-dropout scaling derived "
            "in lecture (spec.pdf §2)."
        )


# ── Block sklearn.neural_network (would bypass the assignment) ─────────────────


def _uses_sklearn_neural_network(source: str) -> bool:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "sklearn.neural_network" or alias.name.startswith(
                    "sklearn.neural_network."
                ):
                    return True
        if isinstance(node, ast.ImportFrom):
            if node.module and (
                node.module == "sklearn.neural_network"
                or node.module.startswith("sklearn.neural_network.")
            ):
                return True
    return False


@pytest.fixture(autouse=True)
def block_sklearn_neural_network() -> None:
    """Fail if network.py imports sklearn.neural_network."""
    if _uses_sklearn_neural_network(_NETWORK_SOURCE):
        pytest.fail(
            "network.py must NOT import sklearn.neural_network. "
            "Implement MLP from scratch using torch.nn building blocks."
        )
