import io
import re
import pdfplumber

def _extract_number(pattern: str, text: str, default: float) -> float:
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        # Remove commas in large numbers like 265,000
        cleaned = match.group(1).replace(",", "")
        try:
            return float(cleaned)
        except ValueError:
            return default
    return default

def _extract_binary(pattern: str, text: str, positive_words: tuple = ("yes", "male", "positive", "1")) -> int:
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        val = match.group(1).strip().lower()
        return 1 if any(word in val for word in positive_words) else 0
    return 0

def parse_lab_report_pdf(pdf_bytes: bytes) -> tuple[str, dict]:
    """
    Extracts patient name and the 12 clinical metrics from a PDF lab report.
    Returns (patient_name, metrics_dict).
    """
    full_text = ""
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            extracted = page.extract_text()
            if extracted:
                full_text += extracted + "\n"

    if not full_text.strip():
        raise ValueError("Could not extract any readable text from the uploaded PDF.")

    # Extract Patient Name
    name_match = re.search(r"Patient\s*Name\s*(?::|-)?\s*([^\n]+)", full_text, re.IGNORECASE)
    patient_name = name_match.group(1).strip().split("\n")[0] if name_match else "Uploaded PDF Patient"

    # Extract all 12 clinical metrics matching CardioGuardNet's training columns
    metrics = {
        "age": _extract_number(r"Age\s*(?::|-)?\s*(\d+(?:\.\d+)?)", full_text, 60.0),
        "anaemia": _extract_binary(r"Anaemia\s*(?::|-)?\s*([A-Za-z0-9]+)", full_text),
        "creatinine_phosphokinase": _extract_number(r"Creatinine\s*Phosphokinase\s*(?::|-)?\s*([\d,\.]+)", full_text, 250.0),
        "diabetes": _extract_binary(r"Diabetes\s*(?::|-)?\s*([A-Za-z0-9]+)", full_text),
        "ejection_fraction": _extract_number(r"Ejection\s*Fraction\s*(?::|-)?\s*(\d+(?:\.\d+)?)", full_text, 38.0),
        "high_blood_pressure": _extract_binary(r"High\s*Blood\s*Pressure\s*(?::|-)?\s*([A-Za-z0-9]+)", full_text),
        "platelets": _extract_number(r"Platelets\s*(?::|-)?\s*([\d,\.]+)", full_text, 250000.0),
        "serum_creatinine": _extract_number(r"Serum\s*Creatinine\s*(?::|-)?\s*(\d+(?:\.\d+)?)", full_text, 1.1),
        "serum_sodium": _extract_number(r"Serum\s*Sodium\s*(?::|-)?\s*(\d+(?:\.\d+)?)", full_text, 137.0),
        "sex": _extract_binary(r"Sex\s*(?::|-)?\s*([A-Za-z0-9]+)", full_text, positive_words=("male", "m", "1")),
        "smoking": _extract_binary(r"Smoking\s*(?::|-)?\s*([A-Za-z0-9]+)", full_text),
        "time": _extract_number(r"Follow[\-\s]*up\s*(?:Time|period)?\s*(?::|-)?\s*(\d+(?:\.\d+)?)", full_text, 120.0),
    }

    return patient_name, metrics
