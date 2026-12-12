import gradio as gr
from src.predict import CardioGuardPredictor
from api.pdf_parser import parse_lab_report_pdf

predictor = CardioGuardPredictor(
    model_path="artifacts/cardioguard_model.pth",
    scaler_path="artifacts/scaler.joblib"
)

def analyze_pdf(pdf_file):
    if pdf_file is None:
        return {"error": "Please upload a PDF lab report."}
    with open(pdf_file, "rb") as f:
        patient_name, metrics = parse_lab_report_pdf(f.read())
    return predictor.predict(metrics, patient_name=patient_name)

def analyze_manual(age, sex, anaemia, diabetes, hbp, smoking, ef, creatinine, sodium, platelets, cpk, time):
    metrics = {
        "age": age, "sex": sex, "anaemia": anaemia, "diabetes": diabetes,
        "high_blood_pressure": hbp, "smoking": smoking, "ejection_fraction": ef,
        "serum_creatinine": creatinine, "serum_sodium": sodium,
        "platelets": platelets, "creatinine_phosphokinase": cpk, "time": time
    }
    return predictor.predict(metrics, patient_name="Manual Entry Patient")

with gr.Blocks(title="CardioGuard AI") as demo:
    gr.Markdown("# CardioGuard AI — 4-Hidden-Layer PyTorch Risk Predictor")
    with gr.Tab("Upload PDF Report"):
        pdf_in = gr.File(label="Clinical Lab Report (.pdf)", file_types=[".pdf"])
        pdf_btn = gr.Button("Analyze PDF", variant="primary")
        pdf_out = gr.JSON(label="Prediction Result")
        pdf_btn.click(fn=analyze_pdf, inputs=pdf_in, outputs=pdf_out, api_name="predict_pdf")

    with gr.Tab("Manual Entry"):
        inputs = [
            gr.Number(label="Age", value=40), gr.Number(label="Sex (1=M, 0=F)", value=1),
            gr.Number(label="Anaemia (1/0)", value=0), gr.Number(label="Diabetes (1/0)", value=0),
            gr.Number(label="High BP (1/0)", value=0), gr.Number(label="Smoking (1/0)", value=0),
            gr.Number(label="Ejection Fraction (%)", value=65), gr.Number(label="Serum Creatinine", value=0.7),
            gr.Number(label="Serum Sodium", value=142), gr.Number(label="Platelets", value=275000),
            gr.Number(label="CPK", value=60), gr.Number(label="Follow-up Days", value=285)
        ]
        man_btn = gr.Button("Calculate Risk", variant="primary")
        man_out = gr.JSON(label="Prediction Result")
        man_btn.click(fn=analyze_manual, inputs=inputs, outputs=man_out, api_name="predict")

demo.launch(server_name="0.0.0.0", server_port=7860, ssr_mode=False)

