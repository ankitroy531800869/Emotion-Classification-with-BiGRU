/* ==========================================================
   Emotion Classifier — script.js
   Talks to the FastAPI backend:
     GET  /health   -> { status, model_loaded }
     POST /predict  -> { text, predicted_emotion, confidence, all_probabilities }
   ========================================================== */

// When served by FastAPI (http://127.0.0.1:8000) relative URLs just work.
// If the HTML file is opened directly from disk, fall back to the local server.
const API_BASE = window.location.protocol.startsWith("http")
  ? ""
  : "http://127.0.0.1:8000";

const MAX_CHARS = 2000;
const MIN_LOADING_MS = 500; // keeps the loading animation from flashing

// Emoji and colour for each label returned by the API
const EMOTIONS = {
  sadness:  { emoji: "😢", color: "#4c6ef5" },
  joy:      { emoji: "😄", color: "#f59f00" },
  love:     { emoji: "❤️", color: "#e64980" },
  anger:    { emoji: "😠", color: "#e03131" },
  fear:     { emoji: "😨", color: "#7048e8" },
  surprise: { emoji: "😲", color: "#12b886" },
};

const RING_LENGTH = 2 * Math.PI * 46; // matches r="46" in the SVG

// ---------- Element references ----------
const $ = (id) => document.getElementById(id);

const textInput   = $("textInput");
const counter     = $("counter");
const analyzeBtn  = $("analyzeBtn");
const clearBtn    = $("clearBtn");
const chips       = $("chips");

const statusEl    = $("status");
const statusText  = $("statusText");

const loadingCard = $("loadingCard");
const errorCard   = $("errorCard");
const errorTitle  = $("errorTitle");
const errorMsg    = $("errorMsg");
const resultCard  = $("resultCard");

const resultEmoji   = $("resultEmoji");
const resultEmotion = $("resultEmotion");
const resultNote    = $("resultNote");
const resultQuote   = $("resultQuote");
const ringFill      = $("ringFill");
const ringValue     = $("ringValue");
const ring          = $("ring");
const barsList      = $("bars");

let isLoading = false;

// ---------- Helpers ----------
function setAccent(color) {
  document.documentElement.style.setProperty("--accent", color);
}

function showOnly(card) {
  [loadingCard, errorCard, resultCard].forEach((el) => {
    el.hidden = el !== card;
  });
}

function setLoading(state) {
  isLoading = state;
  analyzeBtn.disabled = state;
  analyzeBtn.classList.toggle("is-loading", state);
  analyzeBtn.querySelector(".btn-label").textContent = state
    ? "Analyzing…"
    : "Analyze emotion";
}

function updateCounter() {
  const len = textInput.value.length;
  counter.textContent = `${len} / ${MAX_CHARS}`;
  counter.classList.toggle("near-limit", len > MAX_CHARS * 0.9);
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function confidenceNote(confidence) {
  if (confidence >= 0.8) return "High confidence. The signal is clear.";
  if (confidence >= 0.5) return "Moderate confidence. Other emotions are close.";
  return "Low confidence. This sentence may carry mixed feelings.";
}

function formatPercent(value) {
  const pct = value * 100;
  if (pct > 0 && pct < 0.1) return "<0.1%";
  return `${pct.toFixed(1)}%`;
}

// ---------- Server status ----------
async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) throw new Error("Bad status");
    const data = await res.json();

    if (data.model_loaded) {
      statusEl.dataset.state = "online";
      statusText.textContent = "Model ready";
    } else {
      statusEl.dataset.state = "checking";
      statusText.textContent = "Model is still loading";
      setTimeout(checkHealth, 2000);
    }
  } catch {
    statusEl.dataset.state = "offline";
    statusText.textContent = "Server offline";
  }
}

// ---------- Render ----------
function renderResult(data) {
  const emotion = data.predicted_emotion;
  const meta = EMOTIONS[emotion] || { emoji: "🤔", color: "#5b6cff" };

  setAccent(meta.color);

  resultEmoji.textContent = meta.emoji;
  resultEmotion.textContent = emotion;
  resultNote.textContent = confidenceNote(data.confidence);
  resultQuote.textContent = `“${data.text}”`;

  // Confidence ring
  const pct = Math.round(data.confidence * 100);
  ring.setAttribute("aria-label", `Confidence ${pct} percent`);
  ringValue.textContent = `${pct}%`;
  ringFill.style.strokeDasharray = RING_LENGTH;
  ringFill.style.strokeDashoffset = RING_LENGTH;

  // Probability bars, highest first
  const entries = Object.entries(data.all_probabilities).sort((a, b) => b[1] - a[1]);
  barsList.innerHTML = "";

  entries.forEach(([label, prob]) => {
    const info = EMOTIONS[label] || { emoji: "•", color: "#8a90aa" };

    const li = document.createElement("li");
    li.className = "bar-row" + (label === emotion ? " is-top" : "");
    li.style.setProperty("--bar-color", info.color);

    const name = document.createElement("span");
    name.className = "bar-label";
    name.textContent = `${info.emoji} ${label}`;

    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.dataset.width = `${Math.max(prob * 100, 0.5)}%`;
    track.appendChild(fill);

    const value = document.createElement("span");
    value.className = "bar-value";
    value.textContent = formatPercent(prob);

    li.append(name, track, value);
    barsList.appendChild(li);
  });

  showOnly(resultCard);

  // Re-trigger the entrance animation
  resultCard.classList.remove("is-new");
  void resultCard.offsetWidth;
  resultCard.classList.add("is-new");

  // Animate ring and bars on the next frame so the transitions run
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      ringFill.style.strokeDashoffset = RING_LENGTH * (1 - data.confidence);
      barsList.querySelectorAll(".bar-fill").forEach((fill) => {
        fill.style.width = fill.dataset.width;
      });
    });
  });

  resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function renderError(title, message) {
  setAccent("#5b6cff");
  errorTitle.textContent = title;
  errorMsg.textContent = message;
  showOnly(errorCard);
}

// Turn FastAPI error bodies into readable messages
function parseApiError(status, body) {
  if (status === 422) {
    return "Enter a sentence between 1 and 2000 characters.";
  }
  if (status === 503) {
    return "The model is still loading. Wait a few seconds and try again.";
  }
  if (body && typeof body.detail === "string") return body.detail;
  return `The server returned an error (${status}).`;
}

// ---------- Main action ----------
async function analyze() {
  if (isLoading) return;

  const text = textInput.value.trim();
  if (!text) {
    renderError("Nothing to analyze", "Type a sentence or pick an example to get started.");
    textInput.focus();
    return;
  }

  setLoading(true);
  showOnly(loadingCard);
  loadingCard.scrollIntoView({ behavior: "smooth", block: "nearest" });

  const started = performance.now();

  try {
    const res = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });

    let body = null;
    try {
      body = await res.json();
    } catch {
      /* response had no JSON body */
    }

    if (!res.ok) {
      throw { kind: "api", message: parseApiError(res.status, body) };
    }

    const elapsed = performance.now() - started;
    if (elapsed < MIN_LOADING_MS) await sleep(MIN_LOADING_MS - elapsed);

    renderResult(body);
    statusEl.dataset.state = "online";
    statusText.textContent = "Model ready";
  } catch (err) {
    if (err && err.kind === "api") {
      renderError("Couldn't analyze that", err.message);
    } else {
      renderError(
        "Can't reach the server",
        "Make sure it's running with: uvicorn main:app --reload"
      );
      statusEl.dataset.state = "offline";
      statusText.textContent = "Server offline";
    }
  } finally {
    setLoading(false);
  }
}

// ---------- Events ----------
analyzeBtn.addEventListener("click", analyze);

clearBtn.addEventListener("click", () => {
  textInput.value = "";
  updateCounter();
  showOnly(null);
  setAccent("#5b6cff");
  textInput.focus();
});

textInput.addEventListener("input", updateCounter);

textInput.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    analyze();
  }
});

chips.addEventListener("click", (e) => {
  const chip = e.target.closest(".chip");
  if (!chip) return;
  textInput.value = chip.dataset.text;
  updateCounter();
  analyze();
});

// ---------- Init ----------
updateCounter();
checkHealth();