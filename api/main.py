from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pathlib import Path

from src.predict import CardioGuardPredictor
from api.pdf_parser import parse_lab_report_pdf

ROOT = Path(__file__).resolve().parents[1]

app = FastAPI(
    title="CardioGuard AI API",
    description="4-Hidden-Layer PyTorch Clinical Mortality Risk Predictor",
    version="1.0.0"
)

# Allow your local frontend (index.html / React / Next.js) to talk to this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the trained PyTorch model & scaler once when the server starts
predictor = CardioGuardPredictor(
    model_path="artifacts/cardioguard_model.pth",
    scaler_path="artifacts/scaler.joblib"
)

class PatientMetrics(BaseModel):
    patient_name: str = Field(default="Manual Entry Patient", example="Arjun Nair")
    age: float = Field(..., example=65)
    anaemia: int = Field(0, ge=0, le=1, example=0)
    creatinine_phosphokinase: float = Field(0, example=582)
    diabetes: int = Field(0, ge=0, le=1, example=0)
    ejection_fraction: float = Field(..., example=38)
    high_blood_pressure: int = Field(0, ge=0, le=1, example=1)
    platelets: float = Field(0, example=265000)
    serum_creatinine: float = Field(..., example=1.9)
    serum_sodium: float = Field(137, example=135)
    sex: int = Field(1, ge=0, le=1, example=1)
    smoking: int = Field(0, ge=0, le=1, example=0)
    time: float = Field(0, example=120)

@app.get("/")
@app.get("/api/status")
def health_check():
    return {"status": "online", "model": "CardioGuardNet (4 Hidden Layers)"}

@app.post("/predict")
@app.post("/api/predict")
def predict_manual(patient: PatientMetrics):
    try:
        result = predictor.predict(patient.model_dump(), patient_name=patient.patient_name)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict-pdf")
@app.post("/api/predict-pdf")
async def predict_from_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    
    try:
        pdf_bytes = await file.read()
        patient_name, extracted_metrics = parse_lab_report_pdf(pdf_bytes)
        result = predictor.predict(extracted_metrics, patient_name=patient_name)
        return result
    except ValueError as ve:
        raise HTTPException(status_code=422, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {str(e)}")
