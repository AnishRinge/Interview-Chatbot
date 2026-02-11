import os
import sqlite3
from datetime import datetime

from flask import Flask, request, jsonify
from flask_cors import CORS

from evaluate import (
    evaluate_hr_answer,
    evaluate_tech_answer,
    TECH_QUESTIONS,
    HR_QUESTIONS,
)

DB_PATH = os.path.join(os.path.dirname(__file__), "chatbot.db")

app = Flask(__name__)
CORS(app)

# Allow your static site on 8000 to call the API on 5000
CORS(app, resources={
    r"/api/*": {
        "origins": ["http://127.0.0.1:8000", "http://localhost:8000"],
        "methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type"],
    }
})


# ---------- DB helpers ----------
def _sanitize(obj):
    """Recursively convert NumPy types/arrays to plain Python for jsonify."""
    try:
        import numpy as np
        if isinstance(obj, dict):
            return {k: _sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize(x) for x in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except Exception:
        pass
    return obj

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with app.app_context():
        conn = get_db()
        cur = conn.cursor()
        schema_path = os.path.join(os.path.dirname(__file__), "schema.sql")
        cur.executescript(open(schema_path, "r", encoding="utf-8").read())
        conn.commit()


# ---------- Global JSON error handler (prevents raw 500s / CORS confusion) ----------
@app.errorhandler(Exception)
def handle_any_error(e):
    return jsonify({"error": str(e)}), 500


# ---------- Routes ----------
@app.route("/api/health", methods=["GET", "OPTIONS"])
def health():
    return {"status": "ok", "time": datetime.utcnow().isoformat() + "Z"}

@app.route("/api/next", methods=["GET", "OPTIONS"])
def next_question():
    qtype = (request.args.get("type") or "hr").lower()
    if qtype not in ("hr", "tech"):
        return jsonify({"error": "type must be 'hr' or 'tech'"}), 400

    # simple rotation by time to keep it deterministic without RNG
    if qtype == "hr":
        idx = int(datetime.utcnow().timestamp()) % len(HR_QUESTIONS)
        q = HR_QUESTIONS[idx]
        return jsonify({"type": "hr", "id": f"hr-{idx}", "question": q})
    else:
        idx = int(datetime.utcnow().timestamp()) % len(TECH_QUESTIONS)
        q = TECH_QUESTIONS[idx]
        return jsonify({"type": "tech", "id": f"tech-{idx}", "question": q})

@app.route("/api/answer", methods=["POST", "OPTIONS"])
@app.route("/api/answer", methods=["POST", "OPTIONS"])
def answer():
    # --- Handle preflight OPTIONS request ---
    if request.method == "OPTIONS":
        # Let Flask-CORS add headers automatically
        return ("", 204)

    # --- Normal POST handling ---
    data = request.get_json(force=True, silent=True) or {}
    qtype = (data.get("type") or "").lower()
    question = (data.get("question") or "").strip()
    ans_text = (data.get("answer") or "").strip()

    if qtype not in ("hr", "tech"):
        return jsonify({"error": "type must be 'hr' or 'tech'"}), 400
    if not question or not ans_text:
        return jsonify({"error": "Both 'question' and 'answer' are required"}), 400

    if qtype == "hr":
        feedback, score, rubric = evaluate_hr_answer(question, ans_text)
    else:
        feedback, score, rubric = evaluate_tech_answer(question, ans_text)

    # --- Store in DB (keep same as before) ---
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        """INSERT INTO responses(created_at, type, question, answer, feedback, score)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (datetime.utcnow().isoformat() + "Z", qtype, question, ans_text, feedback, float(score))
    )
    conn.commit()

    return jsonify({
        "type": qtype,
        "question": question,
        "answer": ans_text,
        "feedback": feedback,
        "score": float(score),
        "rubric": _sanitize(rubric),
    })



@app.route("/api/stats", methods=["GET", "OPTIONS"])
def stats():
    try:
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT type, COUNT(*) as n, ROUND(AVG(score),2) as avg_score FROM responses GROUP BY type")
        rows = cur.fetchall()
        return jsonify([{"type": r["type"], "count": r["n"], "avg_score": r["avg_score"]} for r in rows])
    except Exception:
        return jsonify([])


if __name__ == "__main__":
    if not os.path.exists(DB_PATH):
        init_db()
    else:
        # Ensure schema exists
        try:
            conn = get_db()
            conn.execute("SELECT 1 FROM responses LIMIT 1;")
        except Exception:
            init_db()

    # Bind 0.0.0.0 so it also works if you later deploy/port-forward
    app.run(host="0.0.0.0", port=5000, debug=True)
