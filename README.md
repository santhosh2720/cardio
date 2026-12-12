# CardioGuard AI

CardioGuard AI is an explainable heart-failure risk screening prototype. It accepts a clinical report PDF or manually entered patient metrics, normalizes the 12 clinical features from the Heart Failure Clinical Records dataset, and returns a probability, risk level, and the dominant risk signals.

> Clinical safety: this is decision-support software for research and demonstration. It is not a diagnosis and must not replace a qualified clinician.

## Repository layout

```text
cardioguard-ai/
├── data/heart.csv
├── sample_pdfs/low_risk_patient.pdf
├── sample_pdfs/high_risk_patient.pdf
├── notebooks/train_on_kaggle.ipynb
├── src/{model.py,train.py,predict.py}
├── artifacts/{cardioguard_model.pth,scaler.joblib}
├── api/{pdf_parser.py,main.py}
└── frontend/{index.html,styles.css,app.js}
```

## Local setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Train the model from the supplied 299-row dataset:

```powershell
python -m src.train --data data/heart.csv --artifacts artifacts --epochs 120
```

Start the API on the port used by the frontend:

```powershell
uvicorn api.main:app --host 127.0.0.1 --port 8009 --reload
```

Open `frontend/index.html` in a browser. For a local static server, use:

```powershell
python -m http.server 5500 --directory frontend
```

## API contract

`POST /predict` accepts JSON containing the 12 feature names plus an optional `patient_name`.

`POST /predict-pdf` accepts a multipart form upload with the field name `file`. The parser reads the patient name and clinical values from a text-based PDF.

Both prediction endpoints return:

```json
{
  "patient_name": "Rajeshwari Devi",
  "risk_probability": 86.5,
  "risk_level": "High Risk",
  "prediction_label": 1,
  "key_risk_factors": [
    "Critically low Ejection Fraction (20%)",
    "Elevated Serum Creatinine (2.7 mg/dL)"
  ],
  "extracted_metrics": {
    "age": 75,
    "ejection_fraction": 20,
    "serum_creatinine": 2.7
  }
}
```

## Kaggle training

Upload the repository to Kaggle, enable a GPU if desired, and run `notebooks/train_on_kaggle.ipynb`. The notebook calls the same `src.train` pipeline and copies the resulting `cardioguard_model.pth` and `scaler.joblib` into `artifacts/`.

