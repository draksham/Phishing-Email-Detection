SmartPhish AI Detector

Overview
- SmartPhish AI Detector is an NLP-based phishing email detection demo and toolkit.
- Trains Logistic Regression, Random Forest, Naive Bayes, and Decision Tree classifiers on email text.
- Produces `0` for legitimate and `1` for phishing.
- Provides a Flask REST endpoint to classify a single email text and a simple web UI.

Files
- `utils.py` : Preprocessing & feature extraction utilities.
- `train.py` : Script to train models and save metrics and models to `models/`.
- `app.py` : Flask app that loads the trained model and serves `/predict`.
- `data/sample_emails.csv` : Small sample dataset (text,label).
- `notebooks/phishing_detection.ipynb` : Notebook with the full pipeline.
- `requirements.txt` : Python dependencies.

Quick start (Windows PowerShell):

# create a venv and install
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt

# train models
python train.py

# run flask app
$env:FLASK_APP = 'app.py'; python -m flask run --host=127.0.0.1 --port=7860

API
- POST /predict
  - JSON body: {"text": "<email text>"}
  - Returns: {"prediction": 1, "probability": 0.98, "model": "logistic", "extracted": {...}}

Notes
- Replace sample CSV with real datasets: PhishTank exports, Enron dataset or other labeled CSVs.
- For PhishTank usage, fetch their CSV/datasets and map fields into `text` and `label` columns.
