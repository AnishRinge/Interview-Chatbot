console.log("script v7 loaded");

// Allow overriding API base via console if needed:
// localStorage.setItem("apiBase", "http://127.0.0.1:5000")
const API_BASE = localStorage.getItem("apiBase") || "http://127.0.0.1:5000";

const modeEl  = document.getElementById("mode");
const qEl     = document.getElementById("question");
const ansEl   = document.getElementById("answer");
const fbEl    = document.getElementById("feedback");
const statsEl = document.getElementById("statsBox");
const btnGet  = document.getElementById("getQuestion");
const btnSub  = document.getElementById("submitAnswer");

// Safety: if a form ever gets added, block its submit
document.addEventListener("submit", (e) => {
  e.preventDefault();
}, true);

// Prevent Enter (outside textarea) from submitting anything implicitly
document.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && e.target.tagName !== "TEXTAREA") {
    e.preventDefault();
  }
}, true);

// Helper
function setFeedback(html) {
  fbEl.innerHTML = html;
}

// ------------------ Get Question ------------------
btnGet.addEventListener("click", async (e) => {
  e.preventDefault();
  ansEl.value = "";
  setFeedback("");

  const type = modeEl.value;
  qEl.textContent = "Loading question...";
  qEl.removeAttribute("data-qtype");

  try {
    const res = await fetch(`${API_BASE}/api/next?type=${encodeURIComponent(type)}`);
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    qEl.textContent = data.question;
    qEl.setAttribute("data-qtype", data.type);
  } catch (err) {
    qEl.textContent = "Error fetching question: " + err.message;
  }
});

// ------------------ Submit Answer ------------------
btnSub.addEventListener("click", async (e) => {
  e.preventDefault();

  const type = qEl.getAttribute("data-qtype") || modeEl.value;
  const question = (qEl.textContent || "").trim();
  const answer = ansEl.value.trim();

  if (!question || question.startsWith("Click")) {
    setFeedback("Get a question first.");
    return;
  }
  if (answer.length < 10) {
    setFeedback("Please write a longer answer for meaningful feedback.");
    return;
  }

  setFeedback("Scoring your answer...");

  try {
    const res = await fetch(`${API_BASE}/api/answer`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ type, question, answer })
    });
    const data = await res.json();
    if (data.error) throw new Error(data.error);

    // Keep result visible until user fetches a new question
    setFeedback(`<b>Score:</b> ${data.score}<br><b>Feedback:</b> ${data.feedback}`);

    // Do NOT clear textarea/feedback here
    refreshStats();
  } catch (err) {
    setFeedback("Error submitting answer: " + err.message);
  }
});

// Ctrl/Cmd + Enter to submit
ansEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
    btnSub.click();
  }
});

// ------------------ Stats ------------------
async function refreshStats() {
  try {
    const res = await fetch(`${API_BASE}/api/stats`);
    const stats = await res.json();
    if (Array.isArray(stats) && stats.length) {
      statsEl.innerHTML = stats
        .map(s => `<div class="pill"><b>${(s.type || "").toUpperCase()}</b>: ${s.count} answers • Avg score ${s.avg_score ?? "-"}</div>`)
        .join(" ");
    } else {
      statsEl.textContent = "No answers yet.";
    }
  } catch (e) {
    statsEl.textContent = "Stats unavailable: " + e.message;
  }
}
refreshStats();
