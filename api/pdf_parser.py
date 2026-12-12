"""Extract CardioGuard fields from text-based clinical report PDFs."""

from __future__ import annotations

import re
from pathlib import Path

import pdfplumber

FIELD_PATTERNS = {
    "age": r"(?:age)\s*[:=-]?\s*(\d+(?:\.\d+)?)",
    "anaemia": r"(?:anaemia|anemia)\s*[:=-]?\s*(\d+|yes|no)",
    "creatinine_phosphokinase": r"(?:creatinine\s*phosphokinase|cpk)\s*[:=-]?\s*(\d+(?:\.\d+)?)",
    "diabetes": r"(?:diabetes)\s*[:=-]?\s*(\d+|yes|no)",
    "ejection_fraction": r"(?:ejection\s*fraction|ef)\s*[:=-]?\s*(\d+(?:\.\d+)?)",
    "high_blood_pressure": r"(?:high\s*blood\s*pressure|hypertension)\s*[:=-]?\s*(\d+|yes|no)",
    "platelets": r"(?:platelets?)\s*[:=-]?\s*(\d+(?:\.\d+)?)",
    "serum_creatinine": r"(?:serum\s*creatinine)\s*[:=-]?\s*(\d+(?:\.\d+)?)",
    "serum_sodium": r"(?:serum\s*sodium)\s*[:=-]?\s*(\d+(?:\.\d+)?)",
    "sex": r"(?:sex|gender)\s*[:=-]?\s*(\d+|male|female)",
    "smoking": r"(?:smoking)\s*[:=-]?\s*(\d+|yes|no)",
    "time": r"(?:follow[- ]?up(?:\s*period)?|time)\s*[:=-]?\s*(\d+(?:\.\d+)?)",
}


def _coerce(value: str):
    normalized = value.strip().lower()
    if normalized in {"yes", "male"}:
        return 1
    if normalized in {"no", "female"}:
        return 0
    number = float(normalized)
    return int(number) if number.is_integer() else number


def extract_text(pdf_path: Path | str) -> str:
    with pdfplumber.open(pdf_path) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


def parse_report(pdf_path: Path | str) -> dict:
    text = extract_text(pdf_path)
    result = {}
    name_match = re.search(r"(?:patient\s*name|name)\s*[:=-]\s*([^\n]+)", text, re.I)
    if name_match:
        result["patient_name"] = name_match.group(1).strip()
    for field, pattern in FIELD_PATTERNS.items():
        match = re.search(pattern, text, re.I)
        if match:
            result[field] = _coerce(match.group(1))
    missing = [field for field in FIELD_PATTERNS if field not in result]
    if missing:
        raise ValueError(f"Could not extract required clinical fields: {', '.join(missing)}")
    return result

