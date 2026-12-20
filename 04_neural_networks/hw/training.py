"""HW04 - Training utilities.

Implement the spec in spec.pdf. The public API of this file is:

    train_one_epoch(model, loader, criterion, optimizer, device)
    validate(model, loader, criterion, device)
    train(model, train_loader, val_loader, optimizer, criterion,
          max_epochs, patience, device, scheduler=None)

Run tests:   uv run pytest
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device | str,
) -> float:
    """See spec.pdf."""
    model.train()
    total_loss = 0
    total_samples = 0
    for data, labels in loader:
        data = data.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(data)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * data.size(0)
        total_samples += data.size(0)
    return total_loss / total_samples


def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device | str,
) -> tuple[float, float]:
    """See spec.pdf."""
    model.eval()
    torch.no_grad()
    total_loss = 0
    total_samples = 0
    total_correct_predictions = 0
    for data, labels in loader:
        data = data.to(device)
        labels = labels.to(device)
        logits = model(data)
        loss = criterion(logits, labels)
        total_correct_predictions += (logits.argmax(dim=1) == labels).sum().item()
        total_loss += loss.item() * data.size(0)
        total_samples += data.size(0)

    return (total_loss / total_samples, total_correct_predictions / total_samples)

def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    max_epochs: int,
    patience: int,
    device: torch.device | str,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> dict:
    """See spec.pdf."""
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "best_epoch": 0}
    best_loss = float('inf')
    best_snapshot = copy.deepcopy(model.state_dict())
    epochs_since_improvement = 0

    for current_epoch in range(max_epochs):
        one_epoch = train_one_epoch(model, train_loader, criterion, optimizer, device)
        history["train_loss"].append(one_epoch)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        if scheduler is not None:
            scheduler.step()
        if val_loss < best_loss:
            best_loss = val_loss
            best_snapshot = copy.deepcopy(model.state_dict())
            history["best_epoch"] = current_epoch
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1
            if epochs_since_improvement >= patience:
                break
    model.load_state_dict(best_snapshot)
    return history