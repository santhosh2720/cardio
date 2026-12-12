"""Train and save the CardioGuard model and feature scaler."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .model import build_model

FEATURE_NAMES = [
    "age", "anaemia", "creatinine_phosphokinase", "diabetes",
    "ejection_fraction", "high_blood_pressure", "platelets",
    "serum_creatinine", "serum_sodium", "sex", "smoking", "time",
]
TARGET_NAME = "DEATH_EVENT"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(data_path: Path, artifact_dir: Path, epochs: int = 120, seed: int = 42) -> dict:
    set_seed(seed)
    frame = pd.read_csv(data_path)
    missing = sorted(set(FEATURE_NAMES + [TARGET_NAME]) - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")

    x = frame[FEATURE_NAMES].astype("float32").to_numpy()
    y = frame[TARGET_NAME].astype("float32").to_numpy()
    x_train, x_valid, y_train, y_valid = train_test_split(
        x, y, test_size=0.2, random_state=seed, stratify=y
    )
    scaler = StandardScaler().fit(x_train)
    x_train = scaler.transform(x_train).astype("float32")
    x_valid = scaler.transform(x_valid).astype("float32")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=32, shuffle=True,
    )
    model = build_model(len(FEATURE_NAMES))
    positives = max(float(y_train.sum()), 1.0)
    negatives = max(float(len(y_train) - y_train.sum()), 1.0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([negatives / positives]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    best_loss = float("inf")
    best_state = None
    patience = 18
    stale = 0
    for _ in range(epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            valid_loss = float(loss_fn(model(torch.from_numpy(x_valid)), torch.from_numpy(y_valid)))
        if valid_loss < best_loss:
            best_loss = valid_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "feature_names": FEATURE_NAMES}, artifact_dir / "cardioguard_model.pth")
    joblib.dump(scaler, artifact_dir / "scaler.joblib")
    metadata = {"features": FEATURE_NAMES, "target": TARGET_NAME, "validation_loss": best_loss, "seed": seed}
    (artifact_dir / "training_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/heart.csv"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=120)
    args = parser.parse_args()
    result = train(args.data, args.artifacts, args.epochs)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

