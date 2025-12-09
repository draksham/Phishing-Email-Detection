import pandas as pd
import numpy as np
from utils import preprocess_text, extract_information
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score, classification_report
)
import joblib
import os
import json

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("data/sample_emails.csv")

if "text" not in df.columns or "label" not in df.columns:
    raise RuntimeError("CSV must contain columns: text, label")

# -----------------------------
# Preprocessing
# -----------------------------
df["cleaned"] = df["text"].apply(preprocess_text)

info = df["text"].apply(extract_information).apply(pd.Series)
df = pd.concat([df, info], axis=1)

df.to_csv("data/processed_emails.csv", index=False)
print("Saved processed_emails.csv")

# -----------------------------
# TF-IDF + Numeric Features
# -----------------------------
vectorizer = TfidfVectorizer(max_features=5000)
X_tfidf = vectorizer.fit_transform(df["cleaned"])

numeric = df[["num_urls","num_ips","num_digits","num_chars","num_suspicious_words"]].fillna(0).astype(float).values
X = np.hstack([X_tfidf.toarray(), numeric])

y = df["label"].astype(int).values

# -----------------------------
# Train/Test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# -----------------------------
# Define Models
# -----------------------------
models = {
    "logistic": LogisticRegression(max_iter=1000),
    "random_forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "naive_bayes": MultinomialNB(),
    "decision_tree": DecisionTreeClassifier(random_state=42)
}

metrics = {}

# -----------------------------
# Train + Evaluate
# -----------------------------
for name, clf in models.items():

    print(f"\n========== Training {name.upper()} ==========")
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    acc  = accuracy_score(y_test, y_pred)

    print(classification_report(y_test, y_pred))

    metrics[name] = {
        "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2),
        "f1": round(f1 * 100, 2),
        "accuracy": round(acc * 100, 2)     # <-- ADDED
    }

# -----------------------------
# Save models & vectorizer
# -----------------------------
os.makedirs("models", exist_ok=True)

joblib.dump(vectorizer, "models/vectorizer.joblib")

for name, clf in models.items():
    joblib.dump(clf, f"models/{name}.joblib")

# -----------------------------
# Save metrics
# -----------------------------
with open("models/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\nTraining Completed!")
print("Metrics saved to models/metrics.json")
