# api_server.py
"""
Flask API to serve predictions.
Run after you executed train_ml.py and the models are saved under ./models/.

Usage:
    pip install flask flask-cors joblib
    python api_server.py

Endpoint:
  POST /api/predict
    - Accepts a single JSON object (payload) or a list of objects.
    - Each payload must contain the same feature keys used for training (see models/meta.json).
    - Returns predicted dropout probability/label, predicted final score, risk level, and suggestions.

Example payload:
{
  "Age": 19,
  "Gender": "Female",
  "Education_Level": "Undergraduate",
  "Course_Name": "Machine Learning",
  "Time_Spent_on_Videos": 100,
  "Quiz_Attempts": 3,
  "Quiz_Scores": 55,
  "Forum_Participation": 4,
  "Assignment_Completion_Rate": 60,
  "Engagement_Level": "Medium",
  "Learning_Style": "Visual",
  "Feedback_Score": 3
}
"""

import json
import joblib
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

MODELS_DIR = Path("models")
if not MODELS_DIR.exists():
    raise RuntimeError("Models directory not found. Run train_ml.py first.")

meta = json.loads((MODELS_DIR / "meta.json").read_text())
FEATURE_COLS = meta["feature_cols"]

clf = joblib.load(MODELS_DIR / "dropout_classifier_pipeline.joblib")
reg = joblib.load(MODELS_DIR / "finalscore_regressor_pipeline.joblib")

app = Flask(__name__, static_folder=".", static_url_path="")
CORS(app)

def make_suggestions(payload, pred_score, dropout_prob):
    tips = []
    try:
        qs = float(payload.get("Quiz_Scores", 100))
    except:
        qs = None
    try:
        ac = float(payload.get("Assignment_Completion_Rate", 100))
    except:
        ac = None
    try:
        ts = float(payload.get("Time_Spent_on_Videos", 0))
    except:
        ts = None

    if qs is not None and qs < 60:
        tips.append("Review fundamentals; try topic-wise practice quizzes.")
    if ac is not None and ac < 70:
        tips.append("Break assignments into small tasks with deadlines.")
    if ts is not None and ts < 120:
        tips.append("Increase focused video study time (20–30 min sessions).")

    if pred_score < 60:
        tips.append("Suggested path: Beginner modules and revision notes.")
    elif pred_score < 75:
        tips.append("Suggested path: Intermediate drills and timed practice.")
    else:
        tips.append("Suggested path: Advanced challenges & mock tests.")

    if dropout_prob >= 0.6:
        tips.append("High risk: schedule tutoring and enable frequent reminders.")
    elif dropout_prob >= 0.35:
        tips.append("Medium risk: keep a weekly learning streak.")
    else:
        tips.append("Low risk: good job—maintain momentum!")

    return tips

@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(force=True)
    if isinstance(payload, dict):
        payloads = [payload]
    else:
        payloads = payload

    # Build matrix X in the same order used during training
    X = []
    for p in payloads:
        row = [p.get(col, None) for col in FEATURE_COLS]
        X.append(row)

    # Predictions
    # classifier predict_proba -> probability of positive class (assumes label mapping used in training)
    try:
        probs = clf.predict_proba(X)[:, 1].tolist()
    except Exception:
        # fallback: if model does not expose predict_proba
        preds = clf.predict(X)
        probs = [1.0 if p == "Yes" else 0.0 for p in preds]

    labels = ["Yes" if p >= 0.5 else "No" for p in probs]
    final_scores = reg.predict(X).tolist()

    results = []
    for i, p in enumerate(payloads):
        prob = float(probs[i])
        score = float(final_scores[i])
        risk = "High" if prob >= 0.6 else ("Medium" if prob >= 0.35 else "Low")
        suggestions = make_suggestions(p, score, prob)
        results.append({
            "dropout_probability": prob,
            "dropout_label": labels[i],
            "predicted_final_score": score,
            "risk_level": risk,
            "suggestions": suggestions
        })

    return jsonify({"results": results})

# Optional: serve static files (your HTML/CSS/JS) if you run API from the site folder
@app.route("/", defaults={"path": "index.html"})
@app.route("/<path:path>")
def serve_site(path):
    return send_from_directory(".", path)

if __name__ == "__main__":
    print("Starting API on http://localhost:8000")
    app.run(host="0.0.0.0", port=8000, debug=True)
