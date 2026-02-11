# evaluate.py — ML-backed evaluation (no external APIs)

import os
import re
import joblib
import numpy as np
from typing import Tuple, Dict, List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ------------------ Question banks (edit/extend freely) ------------------
HR_QUESTIONS: List[str] = [
    "Tell me about yourself.",
    "What are your strengths and weaknesses?",
    "Why do you want this role?",
    "Describe a time you handled a conflict or challenge."
]

TECH_QUESTIONS: List[str] = [
    "What is a linked list?",
    "Explain time and space complexity of binary search.",
    "What is normalization in databases?",
    "What is the difference between process and thread?"
]

# ------------------ Load trained models ------------------
_THIS_DIR = os.path.dirname(__file__)
_MODEL_DIR = os.path.join(_THIS_DIR, "models")

_HR_MODEL_PATH = os.path.join(_MODEL_DIR, "hr_score.joblib")
_TECH_MODEL_PATH = os.path.join(_MODEL_DIR, "tech_quality.joblib")

_hr_model = None
_tech_model = None

def _load_models():
    global _hr_model, _tech_model
    missing = []
    if os.path.exists(_HR_MODEL_PATH):
        _hr_model = joblib.load(_HR_MODEL_PATH)
    else:
        missing.append("hr_score.joblib")

    if os.path.exists(_TECH_MODEL_PATH):
        _tech_model = joblib.load(_TECH_MODEL_PATH)
    else:
        missing.append("tech_quality.joblib")

    if missing:
        raise RuntimeError(
            "Missing trained model file(s): "
            + ", ".join(missing)
            + ".\nTrain them inside backend/ with:\n"
              "  python train_hr.py\n  python train_tech.py\n"
              "Expected at: backend/models/"
        )

# Attempt to load at import time
_load_models()

# ------------------ Helper: light heuristics for targeted tips ------------------
def _hr_heuristics(answer: str) -> Dict[str, float]:
    """Light heuristics to produce actionable tips alongside ML score."""
    rub = {"length": 0.0, "structure": 0.0, "specificity": 0.0, "tone": 0.0}

    # Length target ~80–200 words
    words = len(answer.split())
    if 80 <= words <= 200: rub["length"] = 1.0
    elif 40 <= words < 80 or 200 < words <= 260: rub["length"] = 0.6

    # Past–Present–Future cues
    ppast = bool(re.search(r"\b(past|previously|earlier|before|ago)\b", answer, re.I))
    ppres = bool(re.search(r"\b(currently|now|present|today)\b", answer, re.I))
    pfut  = bool(re.search(r"\b(future|next|aim|goal|aspire|looking\s+to)\b", answer, re.I))
    struct_hits = ppast + ppres + pfut
    rub["structure"] = 1.0 if struct_hits == 3 else (0.6 if struct_hits == 2 else 0.0)

    # Specificity (numbers + action verbs)
    nums = len(re.findall(r"\b\d+(\.\d+)?\b", answer))
    impact = bool(re.search(r"\b(led|built|shipped|improved|reduced|increased|designed|optimized)\b", answer, re.I))
    if nums >= 1 and impact: rub["specificity"] = 1.0
    elif nums >= 1 or impact: rub["specificity"] = 0.6

    # Tone (first-person + confidence cue)
    first_person = bool(re.search(r"\b(I|my|me)\b", answer))
    confident = bool(re.search(r"\b(confident|excited|eager|keen|driven|motivated)\b", answer, re.I))
    if first_person and confident: rub["tone"] = 1.0
    elif first_person or confident: rub["tone"] = 0.6

    return rub

def _tech_tips(question: str, answer: str) -> List[str]:
    """Keyword tips tailored by question to guide improvements."""
    q = question.lower()
    a = answer.lower()
    tips = []

    def need(*words):
        return not all(w in a for w in words)

    if "linked list" in q:
        if need("nodes") or (need("pointer") and need("next")) or need("dynamic"):
            tips.append("Mention nodes, next pointers, and dynamic sizing.")
        if ("singly" not in a) and ("doubly" not in a):
            tips.append("Briefly contrast singly vs doubly linked lists or give an example use-case.")
    elif "binary search" in q:
        if "sorted" not in a:
            tips.append("State that binary search requires a sorted array.")
        if ("log n" not in a) and ("o(log" not in a):
            tips.append("Add time complexity: O(log n).")
        if not (("mid" in a) or ("low" in a and "high" in a)):
            tips.append("Describe the low/mid/high update steps briefly.")
    elif "normalization" in q:
        if need("redundancy") and need("anomal"):
            tips.append("Say it reduces redundancy and update anomalies.")
        if not any(x in a for x in ["1nf","2nf","3nf","first normal form","second","third"]):
            tips.append("Reference normal forms (1NF, 2NF, 3NF).")
    elif "process" in q and "thread" in q:
        if need("memory") and "address space" not in a:
            tips.append("Contrast memory isolation (process) vs shared address space (threads).")
        if ("lightweight" not in a) and ("context switch" not in a):
            tips.append("Mention threads are lightweight and context-switch costs differ.")
    return tips

# ---------- HR scoring helpers (question-aware + similarity) ----------
HR_RUBRICS = {
    "tell me about yourself": {
        "keywords": [
            ["past","previously","before","intern","experience","project"],
            ["currently","now","present","working","lead","role"],
            ["future","next","aim","goal","aspire","looking to"],
            ["skills","strength","python","java","dsa","database"],
            ["impact","improved","reduced","increased","built","shipped","optimized","percent","%"]
        ],
        "banned": ["money","salary","pay me","i don't know","idk","pass"]
    }
}

def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())

def _keyword_coverage(ans: str, keyword_groups) -> float:
    a = _norm_text(ans)
    if not keyword_groups: return 0.0
    hits = sum(1 for group in keyword_groups if any(k in a for k in group))
    return hits / len(keyword_groups)

def _contains_banned(ans: str, banned_list) -> bool:
    a = _norm_text(ans)
    return any(b in a for b in banned_list)

def _tfidf_similarity(answer: str, references: list[str]) -> float:
    texts = [answer] + references
    vec = TfidfVectorizer(ngram_range=(1,2), max_features=5000)
    X = vec.fit_transform(texts)
    return float(cosine_similarity(X[0], X[1:]).max())

def _vocab_richness(ans: str) -> float:
    tokens = re.findall(r"[a-zA-Z0-9%]+", ans.lower())
    if not tokens: return 0.0
    return len(set(tokens)) / len(tokens)

def _word_count(ans: str) -> int:
    return len(re.findall(r"\w+", ans))


# ------------------ Public API used by app.py ------------------
def evaluate_hr_answer(question: str, answer: str) -> Tuple[str, float, Dict]:
    qn = _norm_text(question)
    ans = answer.strip()
    wc = _word_count(ans)

    # Guardrail: ultra-short
    if wc < 8:
        feedback = "Your answer is too short. Aim for ~120 words and include past–present–future, skills and one quantified impact."
        return feedback, 0.05, {"model_score": 0.0, "guardrail": "too_short", "wc": wc}

    # 1) Model prediction (Ridge)
    model_raw = float(np.clip(_hr_model.predict([ans])[0], 0.0, 1.0))

    # 2) Heuristics
    rub = _hr_heuristics(ans)

    # 3) Question-aware rubric (fallback to TMAY)
    rr = HR_RUBRICS.get(qn, HR_RUBRICS.get("tell me about yourself", {}))
    coverage = _keyword_coverage(ans, rr.get("keywords", []))  # 0..1
    has_banned = _contains_banned(ans, rr.get("banned", []))

    # 4) Reference similarity
    if "tell me about yourself" in qn:
        references = [
            ("Previously I interned on X where I did Y (impact %). Currently I am working on Z with skills A,B. "
             "In the future I aim to grow in ROLE using SKILLS."),
            ("Past achievement with metric. Present role/skills. Future goal aligned to company.")
        ]
    else:
        references = [("Past accomplishment with metric. Present role/skills. Future goal aligned to company.")]
    sim = _tfidf_similarity(ans, references)

    # 5) Vocab richness
    rich = _vocab_richness(ans)

    # 6) Heuristic composite (weights slightly relaxed)
    heuristic = (
        0.28 * rub["structure"] +
        0.22 * rub["specificity"] +
        0.10 * rub["tone"] +
        0.18 * coverage +
        0.12 * min(1.0, wc/120) +
        0.08 * sim +
        0.02 * min(1.0, rich/0.5)
    )
    heuristic = float(np.clip(heuristic, 0.0, 1.0))

    # 7) Penalties (lighter)
    penalty = 0.0
    if has_banned: penalty += 0.30
    if wc < 40:    penalty += 0.15
    if coverage < 0.3: penalty += 0.10
    if sim < 0.1:  penalty += 0.05

    # 8) Final blend and clamp + soft floor
    blended = 0.5 * model_raw + 0.5 * heuristic
    final = float(np.clip(blended - penalty, 0.0, 1.0))

    # keep a soft floor so non-garbage answers don't show 0
    floor = 0.05 if wc >= 40 else 0.02
    final = max(final, floor)

    # 9) Feedback
    tips = []
    if rub["structure"] < 1.0: tips.append("Use Past→Present→Future.")
    if coverage < 0.6: tips.append("Cover skills, current role, one quantified impact, and future goal.")
    if rub["specificity"] < 1.0: tips.append("Add a number (e.g., 20% faster, 2 projects).")
    if wc < 80: tips.append("Write more detail (~120 words).")
    if has_banned: tips.append("Avoid mentioning money/salary here.")
    if sim < 0.2: tips.append("Align to a concise story: past win → current skills → future fit.")
    if not tips: tips.append("Clear story and specifics—well done.")

    feedback = " ".join(tips)
    rubric = {
        "model_score": round(model_raw, 2),
        "heuristic": round(heuristic, 2),
        "penalty": round(penalty, 2),
        "wc": wc, "coverage": round(coverage, 2),
        "similarity": round(sim, 2), "richness": round(rich, 2)
    }
    return feedback, round(final, 2), rubric



def evaluate_tech_answer(question: str, answer: str) -> Tuple[str, float, Dict]:
    """
    Predict TECH quality with your trained classifier.
    Robust to class ordering and model API; always returns (feedback, score, rubric).
    """
    try:
        score = 0.0

        # Prefer probability if available
        if hasattr(_tech_model, "predict_proba"):
            proba = _tech_model.predict_proba([answer])[0]
            if proba is None or len(proba) == 0:
                raise RuntimeError("Empty probability vector from tech model.")

            # Find the positive class column robustly
            classes = list(getattr(_tech_model, "classes_", []))
            if classes:
                if 1 in classes:
                    pos_idx = classes.index(1)
                elif "good" in classes:
                    pos_idx = classes.index("good")
                elif True in classes:
                    pos_idx = classes.index(True)
                else:
                    # fallback: assume last column is positive
                    pos_idx = len(proba) - 1
            else:
                pos_idx = len(proba) - 1
            score = float(proba[pos_idx])

        # Fallback to decision_function -> sigmoid
        elif hasattr(_tech_model, "decision_function"):
            df = _tech_model.decision_function([answer])
            score = float(1 / (1 + np.exp(-float(df[0]))))

        # Last resort: discrete prediction mapped to {0,1}
        else:
            pred = _tech_model.predict([answer])[0]
            score = 1.0 if str(pred).lower() in ("1", "true", "good", "positive") else 0.0

        tips = _tech_tips(question, answer)
        feedback = " ".join(tips) if tips else "Good coverage of core points."
        rubric = {
            "model_good_prob": float(round(score, 3)),
            "classes": [str(c) for c in getattr(_tech_model, "classes_", [])] if hasattr(_tech_model, "classes_") else None
        }

        return feedback, round(score, 2), rubric

    except Exception as e:
        # Never return None — surface the error in feedback + rubric
        return f"Scoring error: {e}", 0.0, {"error": str(e)}
