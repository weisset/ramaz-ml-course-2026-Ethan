"""HW04 - Analysis: FashionMNIST ablation study.

Implement the two helper functions below (see spec.pdf section 7), then run
this script to generate the results you reference in writeup.md:

    uv run python analysis.py

The script trains two configurations of the same MLP on FashionMNIST, each on
three random seeds, and saves the comparison artifacts to the hw/ directory:

    ablation_curves.png   - one panel per config, all three seeds overlaid
    ablation_table.txt    - a per-run table (config x seed), a mean-and-spread
                            summary per config, and an epochs 1-5
                            convergence-speed table

The two configurations are:
    'baseline'           no regularization, constant learning rate
    'dropout_schedule'   + dropout (p=0.3) + StepLR schedule

Every run trains for all 40 epochs. The table's final_* columns describe the
last epoch; best_* columns and test accuracy describe the checkpoint restored
from the epoch with the lowest validation loss. The best epoch is indexed
from zero.

Running each configuration on several seeds is the point: a single run tells
you nothing about whether a difference between configurations is real or is
just the luck of the random initialization and batch order.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from fashion_data import load_raw_fashion_mnist
from network import MLP

INPUT_DIM: int = 28 * 28
HIDDEN_DIMS: list[int] = [256, 128]
OUTPUT_DIM: int = 10

CONFIGS: tuple[str, ...] = ("baseline", "dropout_schedule")
SEEDS: tuple[int, ...] = (0, 1, 2)


def load_fashion_mnist(
    batch_size: int = 128,
    data_dir: str = "./data",
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """See spec.pdf."""
    raw_images, raw_labels = load_raw_fashion_mnist(data_dir)
    images = ((raw_images.unsqueeze(1) / 255) - 0.2860) / 0.3530
    labels = raw_labels.long()
    tensor_dataset = torch.utils.data.TensorDataset(images, labels)
    N = len(tensor_dataset)
    n_train = N * 8 // 10
    n_val = N // 10
    n_test = N - n_train - n_val
    seed_gen = torch.Generator().manual_seed(42)
    train_split, val_split, test_split = random_split(tensor_dataset, [n_train, n_val, n_test], generator=seed_gen)
    train_loader = DataLoader(train_split, batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_split, batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_split, batch_size, shuffle=False, num_workers=0)
    return (train_loader, val_loader, test_loader)


def build_model(
    config: str,
) -> tuple[nn.Module, torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler | None]:
    """See spec.pdf."""
    if config == "dropout_schedule":
        model = MLP(INPUT_DIM, HIDDEN_DIMS, OUTPUT_DIM, 0.3, False)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.02, momentum=0.9)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
        return (model, optimizer, scheduler)
    elif config == "baseline":
        model = MLP(INPUT_DIM, HIDDEN_DIMS, OUTPUT_DIM, 0.0, False)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.02, momentum=0.9)
        return (model, optimizer, None)
    else:
        raise(ValueError)

# ════════════════════════════════════════════════════════════════════════════════
# Below this line is teacher-provided: orchestration, plotting, table generation.
# Do not modify. Run with `uv run python analysis.py`.
# ════════════════════════════════════════════════════════════════════════════════


if __name__ == "__main__":
    from typing import Sized, cast

    import matplotlib.pyplot as plt
    from torch.utils.data import Subset

    from training import train, validate

    torch.manual_seed(0)

    MAX_EPOCHS = 40
    # Early stopping is switched off for the ablation (patience can never be
    # reached in MAX_EPOCHS epochs), so every run shows its whole training
    # curve. train() still restores the best-validation checkpoint at the end,
    # which is why the table reports "best" and "final" numbers side by side.
    PATIENCE = MAX_EPOCHS
    BATCH_SIZE = 128
    # The ablation trains on a fixed subset of the training split. A small set
    # makes the baseline overfit, so the effect of each regularizer (and the
    # train/val gap) is large and easy to read off the curves and table.
    TRAIN_SUBSET = 2000
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    print("Loading FashionMNIST...")
    train_loader, val_loader, test_loader = load_fashion_mnist(batch_size=BATCH_SIZE)

    # Deterministically subsample the training split (val/test stay full).
    full_train = train_loader.dataset
    subset_gen = torch.Generator().manual_seed(123)
    subset_idx = torch.randperm(len(cast(Sized, full_train)), generator=subset_gen)[:TRAIN_SUBSET]
    train_subset = Subset(full_train, subset_idx.tolist())
    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    print(
        f"  train (subset): {len(train_subset)} examples, "
        f"val: {len(cast(Sized, val_loader.dataset))} examples, "
        f"test: {len(cast(Sized, test_loader.dataset))} examples\n"
    )

    criterion = nn.CrossEntropyLoss()
    histories: dict[tuple[str, int], dict] = {}
    test_accs: dict[tuple[str, int], float] = {}

    for cfg in CONFIGS:
        for seed in SEEDS:
            print(f"=== Training config: {cfg} (seed {seed}) ===")
            # The seed controls both the weight init and the batch order, so
            # the three runs of a config differ only by that random draw.
            torch.manual_seed(seed)
            model, optimizer, scheduler = build_model(cfg)
            model = model.to(device)

            history = train(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                optimizer=optimizer,
                criterion=criterion,
                max_epochs=MAX_EPOCHS,
                patience=PATIENCE,
                device=device,
                scheduler=scheduler,
            )
            _, test_acc = validate(model, test_loader, criterion, device)
            histories[(cfg, seed)] = history
            test_accs[(cfg, seed)] = test_acc
            gen_gap = history["val_loss"][-1] - history["train_loss"][-1]
            print(
                f"  best_epoch={history['best_epoch']}, "
                f"final_train_loss={history['train_loss'][-1]:.4f}, "
                f"final_val_loss={history['val_loss'][-1]:.4f}, "
                f"gen_gap={gen_gap:.4f}, "
                f"final_val_acc={history['val_acc'][-1]:.4f}, "
                f"test_acc={test_acc:.4f}\n"
            )

    # ── Plots: one panel per config, every seed overlaid ───────────────────────
    # Train and val loss share a panel (so the generalization gap is visible)
    # and the y-axis is shared across panels (so configs are comparable). The
    # three same-colored lines per panel are the run-to-run spread.
    fig, axes = plt.subplots(1, len(CONFIGS), figsize=(12, 5), sharex=False, sharey=True)
    for ax, cfg in zip(axes.flat, CONFIGS):
        for i, seed in enumerate(SEEDS):
            h = histories[(cfg, seed)]
            epochs = range(1, len(h["train_loss"]) + 1)
            alpha = 1.0 - 0.25 * i
            ax.plot(
                epochs,
                h["train_loss"],
                color="tab:blue",
                alpha=alpha,
                label="train loss" if i == 0 else None,
            )
            ax.plot(
                epochs,
                h["val_loss"],
                color="tab:red",
                alpha=alpha,
                label="val loss" if i == 0 else None,
            )
        ax.set_title(f"{cfg}\n({len(SEEDS)} seeds overlaid)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.suptitle("Train vs Validation Loss by Configuration")
    fig.tight_layout()
    fig.savefig("ablation_curves.png", dpi=150)
    print("Saved: ablation_curves.png")

    # ── Per-run table ─────────────────────────────────────────────────────────
    rows: list[str] = [f"Per-run results ({len(CONFIGS)} configs x {len(SEEDS)} seeds):"]
    rows.append(
        f"{'config':<18}{'seed':>5}{'best_ep':>9}{'final_train':>13}{'best_val':>10}{'final_val':>11}"
        f"{'gen_gap':>9}{'best_val_acc':>14}{'final_val_acc':>15}{'test_acc':>10}"
    )
    rows.append("-" * 114)
    for cfg in CONFIGS:
        for seed in SEEDS:
            h = histories[(cfg, seed)]
            gen_gap = h["val_loss"][-1] - h["train_loss"][-1]
            rows.append(
                f"{cfg:<18}"
                f"{seed:>5d}"
                f"{h['best_epoch']:>9d}"
                f"{h['train_loss'][-1]:>13.4f}"
                f"{h['val_loss'][h['best_epoch']]:>10.4f}"
                f"{h['val_loss'][-1]:>11.4f}"
                f"{gen_gap:>9.4f}"
                f"{h['val_acc'][h['best_epoch']]:>14.4f}"
                f"{h['val_acc'][-1]:>15.4f}"
                f"{test_accs[(cfg, seed)]:>10.4f}"
            )
    table = "\n".join(rows)
    metric_notes = (
        f"Metric definitions: every run trains all {MAX_EPOCHS} epochs (early stopping is off).\n"
        "final_* columns use the last epoch. best_* columns use the epoch with the lowest\n"
        "validation loss, the checkpoint train() restores; test_acc uses that checkpoint too.\n"
        "best_ep is zero-based. Training loss uses train mode (including dropout);\n"
        "validation loss uses eval mode. gen_gap = final_val loss - final_train loss.\n"
        "In the summary table each metric is a row; read its mean, spread, min and max across.\n"
    )

    # ── Mean and spread per config ────────────────────────────────────────────
    # Spread (max - min across seeds) is the yardstick: a difference between
    # two configs only means something if it is bigger than this.
    summary_rows: list[str] = [
        "",
        f"Summary over {len(SEEDS)} seeds (spread = max - min):",
        f"{'config':<18}{'metric':<17}{'mean':>10}{'spread':>10}{'min':>10}{'max':>10}",
        "-" * 75,
    ]
    for cfg in CONFIGS:
        runs = [histories[(cfg, s)] for s in SEEDS]
        metrics: dict[str, list[float]] = {
            "test_acc": [test_accs[(cfg, s)] for s in SEEDS],
            "best_val_acc": [h["val_acc"][h["best_epoch"]] for h in runs],
            "final_val_acc": [h["val_acc"][-1] for h in runs],
            "best_val_loss": [h["val_loss"][h["best_epoch"]] for h in runs],
            "final_val_loss": [h["val_loss"][-1] for h in runs],
            "final_train_loss": [h["train_loss"][-1] for h in runs],
            "gen_gap": [h["val_loss"][-1] - h["train_loss"][-1] for h in runs],
        }
        for name, values in metrics.items():
            summary_rows.append(
                f"{cfg:<18}{name:<17}"
                f"{sum(values) / len(values):>10.4f}"
                f"{max(values) - min(values):>10.4f}"
                f"{min(values):>10.4f}"
                f"{max(values):>10.4f}"
            )
    summary_table = "\n".join(summary_rows)

    # Early-epoch training loss, so convergence speed is readable as numbers.
    early_rows: list[str] = ["", "Mean training loss over seeds, epochs 1-5 (convergence speed):"]
    n_early = 5
    early_rows.append(
        f"{'config':<18}" + "".join(f"{'ep' + str(i):>9}" for i in range(1, n_early + 1))
    )
    early_rows.append("-" * 63)
    for cfg in CONFIGS:
        per_seed = [histories[(cfg, s)]["train_loss"][:n_early] for s in SEEDS]
        means = [sum(epoch_losses) / len(epoch_losses) for epoch_losses in zip(*per_seed)]
        early_rows.append(f"{cfg:<18}" + "".join(f"{v:>9.3f}" for v in means))
    early_table = "\n".join(early_rows)

    with open("ablation_table.txt", "w") as f:
        f.write(metric_notes + "\n" + table + "\n" + summary_table + "\n" + early_table + "\n")
    print("Saved: ablation_table.txt\n")
    print(metric_notes)
    print(table)
    print(summary_table)
    print(early_table)
    print("\nAll done. Use these results to answer the questions in writeup.md.")
