const form = document.querySelector("#prediction-form");
const result = document.querySelector("#result");
const submitButton = document.querySelector("#submit-button");
const tabs = Array.from(document.querySelectorAll('[role="tab"]'));

function activateTab(selectedTab, moveFocus = false) {
  for (const tab of tabs) {
    const isSelected = tab === selectedTab;
    tab.setAttribute("aria-selected", String(isSelected));
    tab.tabIndex = isSelected ? 0 : -1;
    document.getElementById(tab.getAttribute("aria-controls")).hidden = !isSelected;
  }

  if (moveFocus) {
    selectedTab.focus();
  }
}

tabs.forEach((tab, index) => {
  tab.addEventListener("click", () => activateTab(tab));
  tab.addEventListener("keydown", (event) => {
    let nextIndex;
    if (event.key === "ArrowRight") {
      nextIndex = (index + 1) % tabs.length;
    } else if (event.key === "ArrowLeft") {
      nextIndex = (index - 1 + tabs.length) % tabs.length;
    } else if (event.key === "Home") {
      nextIndex = 0;
    } else if (event.key === "End") {
      nextIndex = tabs.length - 1;
    } else {
      return;
    }

    event.preventDefault();
    activateTab(tabs[nextIndex], true);
  });
});

function showMessage(message, kind) {
  result.replaceChildren();
  result.className = `result result-${kind}`;
  result.setAttribute("aria-busy", String(kind === "loading"));
  result.hidden = false;
  const paragraph = document.createElement("p");
  paragraph.className = "result-message";
  paragraph.textContent = message;
  result.append(paragraph);
}

function formatValidationErrors(detail) {
  if (typeof detail === "string") {
    return detail;
  }
  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        const field = Array.isArray(item.loc) ? item.loc.slice(1).join(".") : "";
        return field ? `${field}: ${item.msg}` : item.msg;
      })
      .join(" ");
  }
  return "Permintaan tidak dapat diproses. Periksa kembali data yang dimasukkan.";
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!form.reportValidity()) {
    return;
  }

  const formData = new FormData(form);
  const cholesterol = formData.get("Cholesterol");
  const payload = {
    Age: Number(formData.get("Age")),
    Sex: formData.get("Sex"),
    ChestPainType: formData.get("ChestPainType"),
    RestingBP: Number(formData.get("RestingBP")),
    Cholesterol: cholesterol === "" ? null : Number(cholesterol),
    FastingBS: Number(formData.get("FastingBS")),
    RestingECG: formData.get("RestingECG"),
    MaxHR: Number(formData.get("MaxHR")),
    ExerciseAngina: formData.get("ExerciseAngina"),
  };

  submitButton.disabled = true;
  submitButton.textContent = "Menghitung...";
  showMessage("Menghubungi model...", "loading");

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const body = await response.json().catch(() => ({}));

    if (!response.ok) {
      throw new Error(formatValidationErrors(body.detail));
    }

    const probabilityPercent = body.heart_disease_probability * 100;
    const percentage = probabilityPercent.toFixed(1);
    result.replaceChildren();
    result.className = "result result-success";
    result.setAttribute("aria-busy", "false");
    result.hidden = false;

    const meter = document.createElement("div");
    meter.className = "score-ring";
    meter.setAttribute("role", "progressbar");
    meter.setAttribute("aria-valuemin", "0");
    meter.setAttribute("aria-valuemax", "100");
    meter.setAttribute("aria-valuenow", percentage);
    meter.setAttribute(
      "aria-label",
      "Probabilitas keluaran model untuk label HeartDisease=1",
    );
    meter.style.setProperty("--score", `${probabilityPercent}%`);
    const score = document.createElement("span");
    score.className = "score-ring-value";
    score.textContent = `${percentage}%`;
    meter.append(score);

    const caption = document.createElement("p");
    caption.className = "result-caption";
    caption.textContent = "Skor model untuk label HeartDisease = 1";
    const description = document.createElement("p");
    description.className = "result-description";
    description.textContent =
      "Pada dataset, label 1 menandai sampel yang tercatat memiliki penyakit jantung. Ini adalah keluaran model untuk data yang kamu masukkan, bukan diagnosis atau ukuran risiko klinis.";
    const disclaimer = document.createElement("p");
    disclaimer.className = "result-disclaimer";
    disclaimer.textContent =
      "Ini hanya simulasi edukasi, bukan diagnosis atau saran medis. Jangan gunakan hasil untuk mengambil keputusan medis.";
    result.append(meter, caption, description, disclaimer);
  } catch (error) {
    const message =
      error instanceof TypeError
        ? "Tidak dapat terhubung ke layanan. Pastikan API sedang berjalan, lalu coba lagi."
        : error.message;
    showMessage(message, "error");
  } finally {
    submitButton.disabled = false;
    submitButton.textContent = "Lihat hasil simulasi";
  }
});
