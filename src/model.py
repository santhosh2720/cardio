import torch
import torch.nn as nn

class CardioGuardNet(nn.Module):
    """
    A 4-Hidden-Layer Deep Neural Network built from scratch in PyTorch
    for clinical heart failure mortality risk prediction.
    """
    def __init__(self, input_features: int = 12):
        super().__init__()
        
        # Input (12 clinical features) -> Hidden Layer 1 (128 neurons)
        self.layer1 = nn.Sequential(
            nn.Linear(input_features, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.3)
        )
        
        # Hidden Layer 1 (128) -> Hidden Layer 2 (64 neurons)
        self.layer2 = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(0.25)
        )
        
        # Hidden Layer 2 (64) -> Hidden Layer 3 (32 neurons)
        self.layer3 = nn.Sequential(
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Dropout(0.2)
        )
        
        # Hidden Layer 3 (32) -> Hidden Layer 4 (16 neurons)
        self.layer4 = nn.Sequential(
            nn.Linear(32, 16),
            nn.BatchNorm1d(16),
            nn.SiLU()
        )
        
        # Output Layer (16 -> 1 raw logit score)
        self.output_layer = nn.Linear(16, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        logits = self.output_layer(x)
        return logits


# Quick local sanity check when running `python src/model.py`
if __name__ == "__main__":
    # Create dummy data for 4 fake patients, each with 12 clinical metrics
    dummy_patients = torch.randn(4, 12)
    model = CardioGuardNet(input_features=12)
    
    # Pass dummy patients through all 4 hidden layers
    raw_output = model(dummy_patients)
    probabilities = torch.sigmoid(raw_output)
    
    print("Model Architecture:\n", model)
    print("\nOutput Shape (Batch Size, Prediction):", probabilities.shape)
    print("Sample Risk Probabilities:", probabilities.detach().numpy().flatten())
