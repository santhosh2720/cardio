const API_BASE = "http://127.0.0.1:8000";

const $ = (selector) => document.querySelector(selector);
const dropzone = $("#dropzone");
const fileInput = $("#pdf-file");
const pdfSubmit = $("#pdf-submit");
const manualForm = $("#manual-form");
const toast = $("#toast");
let selectedFile = null;

const sampleResult = {
  patient_name: "Rajeshwari Devi",
  risk_probability: 86.5,
  risk_level: "High Risk",
  prediction_label: 1,
  key_risk_factors: [
    "Critically low Ejection Fraction (20%)",
    "Elevated Serum Creatinine (2.7 mg/dL)",
  ],
  extracted_metrics: { age: 75, ejection_fraction: 20, serum_creatinine: 2.7 },
};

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
  const extracted_metrics = {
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
  return {
    patient_name: String(formData.get("patient_name") || "Manual Entry Patient"),
    ...extracted_metrics,
    extracted_metrics,
  };
}

function renderResult(result) {
  const probability = Math.max(0, Math.min(100, Number(result.risk_probability ?? 0)));
  const level = result.risk_level || (probability >= 50 ? "High Risk" : "Low Risk");
  const isHigh = level.toLowerCase().includes("high") || probability >= 50;
  const metrics = result.extracted_metrics || {};
  const factors = result.key_risk_factors || [];
  $("#empty-result").classList.add("is-hidden");
  $("#result-content").classList.remove("is-hidden");
  $("#result-time").textContent = "Just now";
  $("#result-name").textContent = result.patient_name || "Unnamed patient";
  $("#result-avatar").textContent = initials(result.patient_name);
  $("#risk-badge").textContent = level;
  $("#risk-badge").classList.toggle("low-risk", !isHigh);
  $("#risk-score").textContent = probability.toFixed(1);
  $("#score-ring").style.setProperty("--score", probability);
  $("#risk-heading").textContent = isHigh ? "Elevated cardiac risk" : "Lower cardiac risk";
  $("#risk-description").textContent = isHigh
    ? "The model identifies a higher likelihood of an adverse outcome based on the submitted metrics."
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
  return value.replace(/[&<>'"]/g, (character) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;" }[character]));
}

async function runPdfPrediction() {
  const body = new FormData();
  body.append("file", selectedFile);
  const response = await fetch(`${API_BASE}/predict-pdf`, { method: "POST", body });
  if (!response.ok) throw new Error(`PDF prediction failed (${response.status})`);
  return response.json();
}

async function runManualPrediction() {
  const payload = getFormPayload();
  const response = await fetch(`${API_BASE}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) throw new Error(`Manual prediction failed (${response.status})`);
  return response.json();
}

async function analyzeUploadedPdf() {
  if (!selectedFile) {
    showToast("Choose a PDF report first.");
    return;
  }
  const label = pdfSubmit.querySelector("span");
  pdfSubmit.disabled = true;
  label.textContent = "Extracting report...";
  try {
    const result = await runPdfPrediction();
    renderResult(result);
  } catch (error) {
    showToast("Cannot reach the CardioGuard API at 127.0.0.1:8000. Start FastAPI, then try again.");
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
  label.textContent = "Analyzing patient...";
  try {
    // Manual submission must always use the values currently typed in this form.
    // An uploaded PDF is submitted only by the dedicated PDF button above.
    const result = await runManualPrediction();
    renderResult(result);
  } catch (error) {
    showToast("Manual assessment failed. Check that FastAPI is running on 127.0.0.1:8000.");
    console.error(error);
  } finally {
    button.disabled = false;
    label.textContent = "Run risk assessment";
  }
});

$("#sample-button").addEventListener("click", () => renderResult(sampleResult));
$("#edit-result").addEventListener("click", () => $("#manual-form").scrollIntoView({ behavior: "smooth", block: "center" }));

document.querySelectorAll(".nav-item").forEach((item) => item.addEventListener("click", () => {
  document.querySelectorAll(".nav-item").forEach((nav) => nav.classList.remove("active"));
  item.classList.add("active");
}));
