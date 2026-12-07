const API_BASE = ""; // Same-origin FastAPI deployment. Change to your API URL if frontend is hosted separately.

const textInput = document.getElementById("textInput");
const charCount = document.getElementById("charCount");
const analyzeBtn = document.getElementById("analyzeBtn");
const errorMessage = document.getElementById("errorMessage");
const emptyState = document.getElementById("emptyState");
const resultContent = document.getElementById("resultContent");
const statusDot = document.getElementById("statusDot");
const serverStatus = document.getElementById("serverStatus");

const EMOTIONS = {
  sadness: { emoji: "😢", color: "#8ea8f5" },
  joy: { emoji: "😄", color: "#f3c66e" },
  love: { emoji: "❤️", color: "#f09abd" },
  anger: { emoji: "😠", color: "#f28b82" },
  fear: { emoji: "😨", color: "#b5a0f5" },
  surprise: { emoji: "😲", color: "#7dd3fc" }
};

textInput.addEventListener("input", () => {
  charCount.textContent = `${textInput.value.length} / 2000`;
});

document.querySelectorAll(".example-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    textInput.value = chip.dataset.text;
    textInput.dispatchEvent(new Event("input"));
    textInput.focus();
  });
});

async function checkHealth() {
  try {
    const response = await fetch(`${API_BASE}/health`);
    if (!response.ok) throw new Error("API unavailable");
    const data = await response.json();
    const online = data.status && data.model_loaded;
    statusDot.className = `status-dot ${online ? "online" : "offline"}`;
    serverStatus.textContent = online ? "Model connected" : "API online · model not loaded";
  } catch (error) {
    statusDot.className = "status-dot offline";
    serverStatus.textContent = "API not connected";
  }
}

function formatPercent(value) {
  return `${(Number(value) * 100).toFixed(1)}%`;
}

function showResult(data) {
  const emotion = String(data.predicted_emotion || "").toLowerCase();
  const details = EMOTIONS[emotion] || { emoji: "✨" };
  const confidence = Math.max(0, Math.min(1, Number(data.confidence) || 0));

  document.getElementById("emotionEmoji").textContent = details.emoji;
  document.getElementById("predictedEmotion").textContent = emotion;
  document.getElementById("confidenceText").textContent = `${formatPercent(confidence)} confidence`;
  document.getElementById("confidenceFill").style.width = `${confidence * 100}%`;

  const probabilities = data.all_probabilites || data.all_probabilities || {};
  const sorted = Object.entries(probabilities).sort((a, b) => Number(b[1]) - Number(a[1]));
  const list = document.getElementById("probabilityList");
  list.innerHTML = "";

  sorted.forEach(([label, probability]) => {
    const value = Math.max(0, Math.min(1, Number(probability) || 0));
    const emoji = (EMOTIONS[label] || { emoji: "•" }).emoji;
    const row = document.createElement("div");
    row.className = "probability-row";

    const icon = document.createElement("span");
    icon.className = "prob-emoji";
    icon.textContent = emoji;

    const name = document.createElement("span");
    name.className = "probability-name";
    name.textContent = label;

    const percent = document.createElement("span");
    percent.className = "probability-value";
    percent.textContent = formatPercent(value);

    const bar = document.createElement("div");
    bar.className = "probability-bar";
    const fill = document.createElement("span");
    fill.style.width = `${value * 100}%`;
    bar.appendChild(fill);

    row.append(icon, name, percent, bar);
    list.appendChild(row);
  });

  emptyState.classList.add("hidden");
  resultContent.classList.remove("hidden");
}

analyzeBtn.addEventListener("click", async () => {
  const text = textInput.value.trim();
  errorMessage.textContent = "";

  if (!text) {
    errorMessage.textContent = "Please enter some text before analyzing.";
    textInput.focus();
    return;
  }

  analyzeBtn.disabled = true;
  analyzeBtn.querySelector(".button-label").textContent = "Analyzing...";
  analyzeBtn.querySelector(".button-arrow").textContent = "…";

  try {
    const response = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text })
    });

    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(data.detail || `Request failed (${response.status})`);
    }
    showResult(data);
  } catch (error) {
    errorMessage.textContent = error.message || "Could not analyze the text. Check that the API is running.";
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.querySelector(".button-label").textContent = "Analyze emotion";
    analyzeBtn.querySelector(".button-arrow").textContent = "↗";
  }
});

checkHealth();
