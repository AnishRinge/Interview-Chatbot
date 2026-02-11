
# AI Interview Chatbot — Website Starter

A minimal end‑to‑end project to practice HR & Technical interview questions with instant heuristic feedback.

## Stack
- **Backend:** Python, Flask, SQLite, CORS
- **Frontend:** HTML, CSS, Vanilla JS (no build step)
- **Data:** responses stored in `backend/chatbot.db`

## Quick Start

### 1) Backend
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
The API runs at `http://127.0.0.1:5000`.

### 2) Frontend
Open `frontend/index.html` directly in your browser
(or serve the folder using a simple server, e.g., `python -m http.server 8000`).

If your backend runs on a different host/port, set it in your browser console:
```js
localStorage.setItem("apiBase", "http://localhost:5000");
```

## API
- `GET /api/next?type=hr|tech` → next question
- `POST /api/answer` → JSON `{type, question, answer}` → feedback & score
- `GET /api/stats` → counts and average scores

## Where to Extend
- Add more questions in `backend/evaluate.py` (`HR_QUESTIONS`, `TECH_QUESTIONS`)
- Improve scoring logic/regression or plug in an LLM
- Add user auth & per-user history
- Build a nicer UI or move to React/Next.js

## Notes
This starter favors **simplicity and demo-readiness** so you can iterate quickly for your college submission.
