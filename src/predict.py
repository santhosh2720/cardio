"""Load CardioGuard artifacts and return explainable predictions."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import torch

from .model import build_model

FEATURE_NAMES = [
    "age", "anaemia", "creatinine_phosphokinase", "diabetes",
    "ejection_fraction", "high_blood_pressure", "platelets",
    "serum_creatinine", "serum_sodium", "sex", "smoking", "time",
]


class CardioGuardPredictor:
    def __init__(self, artifact_dir: Path | str = "artifacts") -> None:
        artifact_dir = Path(artifact_dir)
        model_path = artifact_dir / "cardioguard_model.pth"
        scaler_path = artifact_dir / "scaler.joblib"
        if not model_path.exists() or not scaler_path.exists():
            raise FileNotFoundError("Model artifacts are missing. Run `python -m src.train` first.")
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        self.feature_names = checkpoint.get("feature_names", FEATURE_NAMES)
        self.model = build_model(len(self.feature_names))
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.scaler = joblib.load(scaler_path)

    def predict(self, patient: dict) -> dict:
        values = [float(patient[name]) for name in self.feature_names]
        vector = self.scaler.transform(np.asarray([values], dtype=np.float32))
        with torch.no_grad():
            probability = float(torch.sigmoid(self.model(torch.from_numpy(vector).float())).item())
        percent = round(probability * 100, 1)
        label = int(probability >= 0.5)
        metrics = {name: patient[name] for name in self.feature_names if name in patient}
        return {
            "patient_name": patient.get("patient_name", "Unknown patient"),
            "risk_probability": percent,
            "risk_level": "High Risk" if label else "Low Risk",
            "prediction_label": label,
            "key_risk_factors": self._risk_factors(patient),
            "extracted_metrics": metrics,
        }

    @staticmethod
    def _risk_factors(patient: dict) -> list[str]:
        factors = []
        ef = float(patient.get("ejection_fraction", 99))
        creatinine = float(patient.get("serum_creatinine", 0))
        age = float(patient.get("age", 0))
        sodium = float(patient.get("serum_sodium", 999))
        if ef < 35:
            factors.append(f"Critically low Ejection Fraction ({ef:g}%)")
        if creatinine > 1.5:
            factors.append(f"Elevated Serum Creatinine ({creatinine:g} mg/dL)")
        if age >= 70:
            factors.append(f"Advanced age ({age:g} years)")
        if sodium < 135:
            factors.append(f"Low Serum Sodium ({sodium:g} mEq/L)")
        return factors[:4] or ["No dominant threshold-based risk factor detected"]


def predict_patient(patient: dict, artifact_dir: Path | str = "artifacts") -> dict:
    return CardioGuardPredictor(artifact_dir).predict(patient)

