"""Flask web app for Disaster Tweet Classification.

Run locally:   python app.py        (open http://127.0.0.1:5000)
Production:    gunicorn app:app
"""
import os
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request

from src.preprocessing import clean_tweet

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "disaster_model.joblib"
MAX_CHARS = 500
LABELS = {0: "Non-Disaster", 1: "Disaster"}

app = Flask(__name__)

# Load the trained pipeline once, when the app starts
if not MODEL_PATH.exists():
    raise FileNotFoundError("Model not found. Run `python train_model.py` first.")
bundle = joblib.load(MODEL_PATH)
pipeline = bundle["pipeline"]
MODEL_METRICS = bundle.get("metrics", {})


def classify(tweet):
    """Return (label, confidence %, disaster probability %) for one tweet."""
    cleaned = clean_tweet(tweet)
    if not cleaned:
        raise ValueError("The tweet has no usable words after cleaning.")
    p_disaster = float(pipeline.predict_proba([cleaned])[0][1])
    label = 1 if p_disaster >= 0.5 else 0
    confidence = p_disaster if label == 1 else 1 - p_disaster
    return label, round(confidence * 100, 1), round(p_disaster * 100, 1)


def validate(tweet):
    if not isinstance(tweet, str) or not tweet.strip():
        return "Please enter a tweet."
    if len(tweet) > MAX_CHARS:
        return f"Tweet is too long (maximum {MAX_CHARS} characters)."
    return None


@app.route("/")
def index():
    return render_template("index.html", max_chars=MAX_CHARS, metrics=MODEL_METRICS)


@app.route("/predict", methods=["POST"])
def predict():
    """Accepts JSON {"tweet": "..."} or an HTML form field named 'tweet'."""
    data = request.get_json(silent=True)
    tweet = data.get("tweet") if isinstance(data, dict) else request.form.get("tweet")

    error = validate(tweet)
    if error:
        return jsonify({"error": error}), 400
    try:
        label, confidence, p_disaster = classify(tweet)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify({
        "label": label,
        "prediction": LABELS[label],
        "confidence": confidence,
        "disaster_probability": p_disaster,
    })


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
