import { Client, handle_file } from "https://jsdelivr.net";

const SPACE_ID = "Santhosh23mis0616/cardioguard-api";

const $ = (selector) => document.querySelector(selector);
const dropzone = $("#dropzone");
const fileInput = $("#pdf-file");
const pdfSubmit = $("#pdf-submit");
const manualForm = $("#manual-form");
const toast = $("#toast");
let selectedFile = null;

function showToast(message) {
  toast.textContent = message;
  toast.classList.add("show");
  window.clearTimeout(showToast.timer);
  showToast.timer = window.setTimeout(() => toast.classList.remove("show"), 3500);
}

function initials(name = "Patient") {
  return name.split(/\s+/).filter(Boolean).slice(0, 2).map((part) => part[0]).join("").toUpperCase();
}

function setFile(file) {
  if (!file) return;
  if (file.type !== "application/pdf" && !file.name.toLowerCase().endsWith(".pdf")) {
    showToast("Please select a PDF clinical report.");
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    showToast("That file is larger than the 10 MB limit.");
    return;
  }
  selectedFile = file;
  dropzone.classList.add("has-file");
  $("#upload-title").textContent = file.name;
  $("#upload-subtitle").textContent = "PDF ready for secure extraction";
  $("#file-state").textContent = `${(file.size / 1024 / 1024).toFixed(2)} MB · Click to replace`;
  pdfSubmit.disabled = false;
  showToast("Report attached. Run the assessment when ready.");
}

fileInput.addEventListener("change", (event) => setFile(event.target.files[0]));
["dragenter", "dragover"].forEach((eventName) => dropzone.addEventListener(eventName, (event) => {
  event.preventDefault();
  dropzone.classList.add("is-dragging");
}));
["dragleave", "drop"].forEach((eventName) => dropzone.addEventListener(eventName, (event) => {
  event.preventDefault();
  dropzone.classList.remove("is-dragging");
}));
dropzone.addEventListener("drop", (event) => setFile(event.dataTransfer.files[0]));

function getFormPayload() {
  const formData = new FormData(manualForm);
  const numberValue = (key, fallback = 0) => {
    const raw = formData.get(key);
    return raw === null || raw === "" ? fallback : Number(raw);
  };
  return {
    patient_name: String(formData.get("patient_name") || "Manual Entry Patient"),
    age: numberValue("age"),
    anaemia: numberValue("anaemia"),
    creatinine_phosphokinase: numberValue("creatinine_phosphokinase"),
    diabetes: numberValue("diabetes"),
    ejection_fraction: numberValue("ejection_fraction"),
    high_blood_pressure: numberValue("high_blood_pressure"),
    platelets: numberValue("platelets"),
    serum_creatinine: numberValue("serum_creatinine"),
    serum_sodium: numberValue("serum_sodium"),
    sex: numberValue("sex", 1),
    smoking: numberValue("smoking"),
    time: numberValue("time"),
  };
}

function renderResult(result) {
  const probability = Math.max(0, Math.min(100, Number(result.risk_probability ?? 0)));
  const level = result.risk_level || (probability >= 70 ? "High Risk" : probability >= 35 ? "Moderate Risk" : "Low Risk");
  const normalizedLevel = level.toLowerCase();
  const isHigh = normalizedLevel.includes("high");
  const isModerate = normalizedLevel.includes("moderate");
  const metrics = result.extracted_metrics || {};
  const factors = result.key_risk_factors || [];
  $("#empty-result").classList.add("is-hidden");
  $("#result-content").classList.remove("is-hidden");
  $("#result-time").textContent = "Just now";
  $("#result-name").textContent = result.patient_name || "Unnamed patient";
  $("#result-avatar").textContent = initials(result.patient_name);
  $("#risk-badge").textContent = level;
  $("#risk-badge").classList.toggle("low-risk", !isHigh && !isModerate);
  $("#risk-badge").classList.toggle("moderate-risk", isModerate);
  $("#risk-score").textContent = probability.toFixed(1);
  $("#score-ring").style.setProperty("--score", probability);
  $("#risk-heading").textContent = isHigh ? "Elevated cardiac risk" : isModerate ? "Moderate cardiac risk" : "Lower cardiac risk";
  $("#risk-description").textContent = isHigh
    ? "The model identifies a higher likelihood of an adverse outcome based on the submitted metrics."
    : isModerate
      ? "The submitted metrics fall in the model's moderate-risk band and should be reviewed clinically."
      : "The submitted metrics indicate a lower likelihood of an adverse outcome at this time.";
  $("#factor-count").textContent = `${String(factors.length).padStart(2, "0")} signal${factors.length === 1 ? "" : "s"}`;
  $("#factor-list").innerHTML = factors.length
    ? factors.map((factor) => `<div class="factor-item">${escapeHtml(factor)}</div>`).join("")
    : `<div class="factor-item">No dominant risk factors were returned.</div>`;
  const metricLabels = { age: "Age", ejection_fraction: "Ejection fraction", serum_creatinine: "Serum creatinine", serum_sodium: "Serum sodium", platelets: "Platelets", time: "Follow-up" };
  const metricUnits = { age: "yrs", ejection_fraction: "%", serum_creatinine: "mg/dL", serum_sodium: "mEq/L", platelets: "k/µL", time: "days" };
  const visibleMetrics = Object.entries(metrics).filter(([, value]) => value !== null && value !== "" && value !== undefined);
  $("#metric-grid").innerHTML = visibleMetrics.map(([key, value]) => `<div class="metric"><span>${metricLabels[key] || key.replaceAll("_", " ")}</span><strong>${escapeHtml(String(value))} <small>${metricUnits[key] || ""}</small></strong></div>`).join("");
  $("#prediction-label").textContent = `Prediction label: ${result.prediction_label ?? (isHigh ? 1 : 0)}`;
  $("#result-panel").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function escapeHtml(value) {
  return value.replace(/[&<>'"]/g, (character) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "'", '"': "&quot;" }[character]));
}

async function runPdfPrediction() {
  const client = await Client.connect(SPACE_ID);
  const response = await client.predict("/predict_pdf", {
    pdf_file: handle_file(selectedFile),
  });
  return response.data[0];
}

async function runManualPrediction() {
  const payload = getFormPayload();
  const client = await Client.connect(SPACE_ID);
  const response = await client.predict("/predict", {
    age: payload.age,
    sex: payload.sex,
    anaemia: payload.anaemia,
    diabetes: payload.diabetes,
    hbp: payload.high_blood_pressure,
    smoking: payload.smoking,
    ef: payload.ejection_fraction,
    creatinine: payload.serum_creatinine,
    sodium: payload.serum_sodium,
    platelets: payload.platelets,
    cpk: payload.creatinine_phosphokinase,
    time: payload.time,
  });
  const result = response.data[0];
  result.patient_name = payload.patient_name;
  return result;
}

async function analyzeUploadedPdf() {
  if (!selectedFile) {
    showToast("Choose a PDF report first.");
    return;
  }
  const label = pdfSubmit.querySelector("span");
  pdfSubmit.disabled = true;
  label.textContent = "Analyzing via Hugging Face GPU...";
  try {
    const result = await runPdfPrediction();
    renderResult(result);
  } catch (error) {
    showToast("Could not connect to Hugging Face Space. Check your internet or Space status.");
    console.error(error);
  } finally {
    pdfSubmit.disabled = false;
    label.textContent = "Analyze uploaded PDF";
  }
}

pdfSubmit.addEventListener("click", analyzeUploadedPdf);

manualForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!manualForm.checkValidity()) {
    manualForm.reportValidity();
    return;
  }
  const button = manualForm.querySelector(".primary-button");
  const label = button.querySelector("span");
  button.disabled = true;
  label.textContent = "Analyzing via Hugging Face GPU...";
  try {
    const result = await runManualPrediction();
    renderResult(result);
  } catch (error) {
    showToast("Manual assessment failed. Check that your Hugging Face Space is running.");
    console.error(error);
  } finally {
    button.disabled = false;
    label.textContent = "Calculate cardiac risk";
  }
});
