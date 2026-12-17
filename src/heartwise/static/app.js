const form = document.getElementById("prediction-form");
const result = document.getElementById("result");
const resultValue = document.getElementById("result-value");
const resultBar = document.getElementById("result-bar");
const resultNote = document.getElementById("result-note");
const errorBox = document.getElementById("error");
const submitButton = form.querySelector("button");

const INTEGER_FIELDS = ["Age", "RestingBP", "FastingBS", "MaxHR"];

function showError(message) {
  result.hidden = true;
  errorBox.textContent = message;
  errorBox.hidden = false;
}

function buildPayload() {
  const data = new FormData(form);
  const payload = {};
  for (const [name, value] of data.entries()) {
    payload[name] = value;
  }
  for (const name of INTEGER_FIELDS) {
    payload[name] = Number(payload[name]);
  }
  // Kolesterol boleh kosong: model memperlakukannya sebagai nilai tidak tercatat.
  payload.Cholesterol = payload.Cholesterol === "" ? null : Number(payload.Cholesterol);
  return payload;
}

function describeError(detail) {
  if (Array.isArray(detail)) {
    return detail
      .map((item) => `${item.loc ? item.loc[item.loc.length - 1] : "input"}: ${item.msg}`)
      .join("; ");
  }
  return typeof detail === "string" ? detail : "Permintaan tidak dapat diproses.";
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorBox.hidden = true;
  if (!form.checkValidity()) {
    form.reportValidity();
    return;
  }

  submitButton.disabled = true;
  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(buildPayload()),
    });
    const body = await response.json();
    if (!response.ok) {
      showError(describeError(body.detail));
      return;
    }
    const percent = body.heart_disease_probability * 100;
    resultValue.textContent = `${percent.toFixed(1)}%`;
    resultBar.style.width = `${percent.toFixed(1)}%`;
    resultNote.textContent =
      "Angka ini adalah estimasi model untuk HeartDisease = 1 pada data latih, bukan diagnosis atau penilaian risiko klinis.";
    result.hidden = false;
  } catch (error) {
    showError("Tidak dapat menghubungi server. Coba lagi.");
  } finally {
    submitButton.disabled = false;
  }
});
