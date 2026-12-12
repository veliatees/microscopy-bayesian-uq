import copy
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data import NucleiCropDataset, corrupt_image, download_bbbc038, load_all_samples, make_splits
from src.model import BayesianUNet
from src.uncertainty import (
    decompose_uncertainty,
    foreground_dice,
    foreground_ece,
    image_uncertainty_score,
    predict_ensemble,
    predict_mc_dropout,
    predict_single,
)


def train_one_model(
    samples: dict[str, dict],
    train_ids: list[str],
    val_ids: list[str],
    device: torch.device,
    seed: int = 0,
    epochs: int = 25,
    watch_id: str | None = None,
) -> tuple[BayesianUNet, list[dict], list[tuple[int, float, np.ndarray]]]:
    """Train one BayesianUNet and keep the checkpoint with the best validation Dice."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    loader = DataLoader(NucleiCropDataset(samples, train_ids), batch_size=8, shuffle=True)
    model = BayesianUNet(dropout_p=0.2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    # Boundary pixels (class 2) are thin and rare, so weight them 3x.
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.0, 3.0], device=device))

    best_dice = -1.0
    best_state = copy.deepcopy(model.state_dict())
    history, snapshots = [], []
    snap_epochs = {1, 5, 10, 15, epochs}

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(loader)

        val_dices = []
        for vid in val_ids:
            probs = predict_single(model, samples[vid]["x"], device)[0]
            val_dices.append(foreground_dice(probs, samples[vid]["y"]))
        mean_val_dice = float(np.mean(val_dices))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_dice": mean_val_dice})
        print(f"[seed={seed}] epoch {epoch:02d}/{epochs} | loss={train_loss:.4f} | val_dice={mean_val_dice:.3f}")

        if mean_val_dice > best_dice:
            best_dice = mean_val_dice
            best_state = copy.deepcopy(model.state_dict())

        if watch_id is not None and epoch in snap_epochs:
            w_probs = predict_single(model, samples[watch_id]["x"], device)[0]
            snapshots.append((epoch, foreground_dice(w_probs, samples[watch_id]["y"]), w_probs.argmax(axis=0)))

    model.load_state_dict(best_state)
    return model, history, snapshots