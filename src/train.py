import os
import joblib
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score

from src.model import CardioGuardNet

# Exact 12 input columns in strict order
FEATURE_COLUMNS = [
    "age", "anaemia", "creatinine_phosphokinase", "diabetes",
    "ejection_fraction", "high_blood_pressure", "platelets",
    "serum_creatinine", "serum_sodium", "sex", "smoking", "time"
]
TARGET_COLUMN = "DEATH_EVENT"


def train_model(data_path: str = "data/heart.csv", artifacts_dir: str = "artifacts"):
    # 1. Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    # 2. Load the clinical dataset
    df = pd.read_csv(data_path)
    X = df[FEATURE_COLUMNS].values.astype(np.float32)
    y = df[TARGET_COLUMN].values.astype(np.float32)

    # 3. Stratified Split (80% Train, 20% Validation) so risk ratios stay balanced
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 4. Normalize features (Crucial for neural networks!)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # 5. Create PyTorch DataLoaders
    train_dataset = TensorDataset(torch.tensor(X_train_scaled), torch.tensor(y_train).unsqueeze(1))
    val_dataset = TensorDataset(torch.tensor(X_val_scaled), torch.tensor(y_val).unsqueeze(1))

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=len(val_dataset), shuffle=False)

    # 6. Initialize our 4-Hidden-Layer Neural Network
    model = CardioGuardNet(input_features=len(FEATURE_COLUMNS)).to(device)

    # Handle class imbalance (more survivors than deaths in clinical data)
    pos_weight = torch.tensor([(y_train == 0).sum() / (y_train == 1).sum()], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # 7. Training Loop (150 Epochs)
    best_auc = 0.0
    os.makedirs(artifacts_dir, exist_ok=True)
    model_save_path = os.path.join(artifacts_dir, "cardioguard_model.pth")
    scaler_save_path = os.path.join(artifacts_dir, "scaler.joblib")

    for epoch in range(1, 151):
        model.train()
        train_loss = 0.0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            logits = model(batch_X)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Evaluate on unseen validation patients
        model.eval()
        with torch.no_grad():
            for val_X, val_y in val_loader:
                val_X = val_X.to(device)
                val_logits = model(val_X)
                val_probs = torch.sigmoid(val_logits).cpu().numpy().flatten()
                val_preds = (val_probs >= 0.5).astype(int)
                val_true = val_y.numpy().flatten()

                acc = accuracy_score(val_true, val_preds)
                auc = roc_auc_score(val_true, val_probs)

        # Save the best model checkpoint based on ROC-AUC score
        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), model_save_path)
            joblib.dump(scaler, scaler_save_path)

        if epoch % 30 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d}/150 | Loss: {train_loss/len(train_loader):.4f} | Val Acc: {acc*100:.1f}% | Val AUC: {auc:.4f}")

    print(f"\nTraining Complete! Best Validation ROC-AUC: {best_auc:.4f}")
    print(f"Saved trained weights to: {model_save_path}")
    print(f"Saved feature scaler to:  {scaler_save_path}")


if __name__ == "__main__":
    train_model()
