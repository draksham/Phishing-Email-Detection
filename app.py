from flask import Flask, request, jsonify, render_template
import joblib
import os
import json
import numpy as np
import pandas as pd
from utils import extract_information

app = Flask(__name__)

# ----------------------------
# MODEL FILE PATHS
# ----------------------------
MODEL_DIR = "models"

MODEL_PATHS = {
    "logistic": "logistic.joblib",
    "random_forest": "random_forest.joblib",
    "naive_bayes": "naive_bayes.joblib",
    "decision_tree": "decision_tree.joblib",
}

# ----------------------------
# LOAD TF-IDF VECTORIZER
# ----------------------------
VECTOR_PATH = os.path.join(MODEL_DIR, "vectorizer.joblib")

if not os.path.exists(VECTOR_PATH):
    raise RuntimeError("ERROR: vectorizer.joblib is missing. Run train.py again!")

vectorizer = joblib.load(VECTOR_PATH)

# ----------------------------
# LOAD MODELS
# ----------------------------
def safe_load(path):
    if not os.path.exists(path):
        print(f"Missing model file: {path}")
        return None
    try:
        return joblib.load(path)
    except Exception as e:
        print(f"Error loading {path}: {e}")
        return None

models = {
    name: safe_load(os.path.join(MODEL_DIR, fname))
    for name, fname in MODEL_PATHS.items()
}

# ----------------------------
# LOAD METRICS
# ----------------------------
model_metrics = {}
METRIC_PATH = os.path.join(MODEL_DIR, "metrics.json")

if os.path.exists(METRIC_PATH):
    with open(METRIC_PATH, "r") as f:
        model_metrics = json.load(f)


# ---------------------------------------------------------
# BUILD FEATURES EXACTLY LIKE TRAIN.PY
# ---------------------------------------------------------
def build_features(text: str):
    """Recreate the exact training-time feature vector."""
    info = extract_information(text)
    cleaned = info["cleaned_text"]

    # TF-IDF vector (1 × N)
    tfidf_vec = vectorizer.transform([cleaned]).toarray()

    # Numeric features (1 × 5)
    numeric = np.array([
        [
            info["num_urls"],
            info["num_ips"],
            info["num_digits"],
            info["num_chars"],
            info["num_suspicious_words"]
        ]
    ], dtype=float)

    # Final shape = (1 × (N + 5))
    final_vec = np.hstack([tfidf_vec, numeric])

    return final_vec, info


# ---------------------------------------------------------
# PREDICTION ROUTE
# ---------------------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    text = data.get("text", "")
    model_name = data.get("model", "logistic")

    X, info = build_features(text)

    output = {}

    for name, clf in models.items():
        if clf is None:
            output[name] = {"prediction": None, "probability": None}
            continue

        try:
            if hasattr(clf, "predict_proba"):
                prob = float(clf.predict_proba(X)[0][1])
            else:
                prob = float(clf.predict(X)[0])

            pred = int(prob >= 0.5)

            output[name] = {
                "prediction": pred,
                "probability": round(prob, 4)
            }

        except Exception as e:
            output[name] = {"prediction": None, "probability": None}
            print(f"Prediction failed for {name}: {e}")

    final = output.get(model_name, output["logistic"])

    # ----------------------------
    # FIXED: Return model_metrics correctly
    # ----------------------------
    return jsonify({
        "text": text,
        "model_used": model_name,
        "prediction": final["prediction"],
        "probability": final["probability"],
        "all_models": output,
        "model_metrics": model_metrics,  # <-- FIXED HERE
        "extracted_features": info
    })


@app.route("/")
def index():
    return render_template("index.html")


# ---------------------------------------------------------
# RUN APP
# ---------------------------------------------------------
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7860, debug=True)
