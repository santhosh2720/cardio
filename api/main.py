"""CardioGuard FastAPI service."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from api.pdf_parser import parse_report
from src.predict import CardioGuardPredictor

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="CardioGuard AI API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)


class PatientMetrics(BaseModel):
    patient_name: str = Field(default="Unknown patient")
    age: float
    anaemia: int = 0
    creatinine_phosphokinase: float = 0
    diabetes: int = 0
    ejection_fraction: float
    high_blood_pressure: int = 0
    platelets: float = 0
    serum_creatinine: float
    serum_sodium: float = 0
    sex: int = 1
    smoking: int = 0
    time: float = 0


def get_predictor() -> CardioGuardPredictor:
    try:
        return CardioGuardPredictor(ROOT / "artifacts")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_ready": (ROOT / "artifacts/cardioguard_model.pth").exists()}


@app.post("/predict")
def predict(metrics: PatientMetrics) -> dict:
    return get_predictor().predict(metrics.model_dump())


@app.post("/predict-pdf")
async def predict_pdf(file: UploadFile = File(...)) -> dict:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Upload a PDF clinical report.")
    upload_dir = ROOT / "tmp"
    upload_dir.mkdir(exist_ok=True)
    destination = upload_dir / "uploaded_report.pdf"
    destination.write_bytes(await file.read())
    try:
        patient = parse_report(destination)
        return get_predictor().predict(patient)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        destination.unlink(missing_ok=True)

