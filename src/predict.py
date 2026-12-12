import joblib
import numpy as np
import torch
from src.model import CardioGuardNet

# Exact 12 input columns in the same order used during training
FEATURE_COLUMNS = [
    "age", "anaemia", "creatinine_phosphokinase", "diabetes",
    "ejection_fraction", "high_blood_pressure", "platelets",
    "serum_creatinine", "serum_sodium", "sex", "smoking", "time"
]

class CardioGuardPredictor:
    def __init__(self, model_path: str = "artifacts/cardioguard_model.pth", scaler_path: str = "artifacts/scaler.joblib"):
        self.device = torch.device("cpu")
        
        # Load the saved StandardScaler
        self.scaler = joblib.load(scaler_path)
        
        # Initialize the 4-hidden-layer network and load trained weights
        self.model = CardioGuardNet(input_features=len(FEATURE_COLUMNS)).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
        self.model.eval()

    def _identify_risk_factors(self, metrics: dict) -> list[str]:
        factors = []
        if metrics.get("ejection_fraction", 60) <= 35:
            factors.append(f"Critically low Ejection Fraction ({metrics['ejection_fraction']}%)")
        if metrics.get("serum_creatinine", 1.0) >= 1.5:
            factors.append(f"Elevated Serum Creatinine ({metrics['serum_creatinine']} mg/dL)")
        if metrics.get("serum_sodium", 140) <= 134:
            factors.append(f"Low Serum Sodium ({metrics['serum_sodium']} mEq/L)")
        if metrics.get("age", 50) >= 70:
            factors.append(f"Advanced Patient Age ({int(metrics['age'])} yrs)")
        if metrics.get("high_blood_pressure", 0) == 1:
            factors.append("History of Hypertension (High Blood Pressure)")
        if metrics.get("anaemia", 0) == 1:
            factors.append("Clinical Anaemia Present")
        return factors if factors else ["All core biomarkers within stable reference ranges"]

    def predict(self, metrics: dict, patient_name: str = "Patient") -> dict:
        # Arrange inputs in exact training column order
        raw_features = np.array([[float(metrics[col]) for col in FEATURE_COLUMNS]], dtype=np.float32)
        
        # Normalize using the exact scaler from Kaggle training
        scaled_features = self.scaler.transform(raw_features)
        tensor_input = torch.tensor(scaled_features, dtype=torch.float32, device=self.device)
        
        # Pass through all 4 hidden layers (no gradient tracking needed for inference)
        with torch.no_grad():
            logit = self.model(tensor_input)
            prob = torch.sigmoid(logit).item()
            
        risk_percentage = round(prob * 100, 1)
        
        if risk_percentage < 35.0:
            risk_level = "Low Risk"
            pred_label = 0
        elif risk_percentage < 70.0:
            risk_level = "Moderate Risk"
            pred_label = 1
        else:
            risk_level = "High Risk"
            pred_label = 1
            
        return {
            "patient_name": patient_name,
            "risk_probability": risk_percentage,
            "risk_level": risk_level,
            "prediction_label": pred_label,
            "key_risk_factors": self._identify_risk_factors(metrics),
            "extracted_metrics": {
                name: metrics[name]
                for name in FEATURE_COLUMNS
                if name in metrics
            }
        }
