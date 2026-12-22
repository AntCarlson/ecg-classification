"""Train the CNN on folds 1-8, stopping early on fold 9. Fold 10 is not used.

Run with:
    python -m ecg.train --time-epoch   # time one epoch, save nothing
    python -m ecg.train                # full training with 3 seeds
"""

import argparse
import copy
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from ecg import config
from ecg.data import load_dataset
from ecg.evaluate import macro_auroc
from ecg.model import ECGNet

SEEDS = (config.SEED, config.SEED + 1, config.SEED + 2)
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2
MAX_EPOCHS = 40
PATIENCE = 7  # stop after this many epochs without a better validation score
CHECKPOINT_DIR = config.REPO_ROOT / "checkpoints"  # gitignored


def set_seed(seed: int) -> None:
    """Make weight initialisation, shuffling and dropout repeatable."""
    # Needed for deterministic results on a GPU; ignored on CPU.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def lead_statistics(signals: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and standard deviation of each lead over all records and time steps."""
    mean = signals.mean(axis=(0, 2), dtype=np.float64)
    std = signals.std(axis=(0, 2), dtype=np.float64)
    return torch.from_numpy(mean), torch.from_numpy(std)


def train_epoch(model, signals, labels, optimizer, order: torch.Generator, device) -> float:
    """One pass over the training data in random order. Returns the mean loss."""
    model.train()
    # Sigmoid + binary cross-entropy per class, because labels can co-occur.
    loss_function = nn.BCEWithLogitsLoss()
    total = 0.0
    for batch in torch.randperm(len(signals), generator=order).split(BATCH_SIZE):
        if len(batch) < 2:  # batch normalisation needs more than one record
            continue
        optimizer.zero_grad()
        loss = loss_function(model(signals[batch].to(device)), labels[batch].to(device))
        loss.backward()
        optimizer.step()
        total += loss.item() * len(batch)
    return total / len(signals)


@torch.no_grad()
def predict(model, signals, device) -> np.ndarray:
    """Probability of each class for each record."""
    model.eval()
    outputs = [torch.sigmoid(model(batch.to(device))).cpu() for batch in signals.split(512)]
    return torch.cat(outputs).numpy()


def fit(train, val, seed: int, device: str, max_epochs: int = MAX_EPOCHS):
    """Train one model and keep the weights from its best validation epoch.

    Returns (model, validation scores, history of loss and score per epoch).
    """
    set_seed(seed)
    model = ECGNet(*lead_statistics(train.signals)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    order = torch.Generator().manual_seed(seed)
    x, y = torch.from_numpy(train.signals), torch.from_numpy(train.labels)
    x_val = torch.from_numpy(val.signals)

    history, best_score, best_epoch = [], -1.0, 0
    for epoch in range(1, max_epochs + 1):
        start = time.perf_counter()
        loss = train_epoch(model, x, y, optimizer, order, device)
        scores = predict(model, x_val, device)
        score = macro_auroc(val.labels, scores)
        seconds = time.perf_counter() - start
        history.append({
            "epoch": epoch, "train_loss": loss, "val_macro_auroc": score,
            "val_macro_ap": average_precision_score(val.labels, scores, average="macro"),
        })
        print(f"  seed {seed} epoch {epoch:2}: loss {loss:.4f}, validation macro AUROC "
              f"{score:.4f}, {seconds:.0f} s", flush=True)
        if score > best_score:
            best_score, best_epoch, best_scores = score, epoch, scores
            best_weights = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= PATIENCE:
            break

    model.load_state_dict(best_weights)
    return model, best_scores, pd.DataFrame(history)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--time-epoch", action="store_true", help="run one epoch and stop")
    args = parser.parse_args()

    data = load_dataset()
    train, val = data.split("train"), data.split("val")

    if args.time_epoch:
        model, _, _ = fit(train, val, SEEDS[0], args.device, max_epochs=1)
        print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
        print(f"CPU threads: {torch.get_num_threads()}")
        return

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    config.REPORTS_DIR.mkdir(exist_ok=True)
    for seed in SEEDS:
        model, scores, history = fit(train, val, seed, args.device)
        torch.save(model.state_dict(), CHECKPOINT_DIR / f"cnn_seed{seed}.pt")
        np.save(CHECKPOINT_DIR / f"cnn_val_scores_seed{seed}.npy", scores)
        history.round(4).to_csv(config.REPORTS_DIR / f"cnn_history_seed{seed}.csv", index=False)


if __name__ == "__main__":
    main()
