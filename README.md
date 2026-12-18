# MindConnect AI — Mental Health Assessment & Conversational Chatbot

[![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-API-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![CatBoost](https://img.shields.io/badge/CatBoost-Classifier-FFCC00)](https://catboost.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A production-structured web application combining a **CatBoost** mental-health symptom assessment classifier (with real **LIME** explanations and 4-class probability bars) and an assessment-aware **Gemini** conversational support chatbot served behind a secure Flask backend proxy.

> **Mental Health & Safety Disclaimer:** MindConnect AI is strictly for **educational and portfolio demonstration purposes**. It is **not** a medical device or clinical diagnosis tool. If you or someone you know is struggling or experiencing thoughts of self-harm, please contact a qualified professional or local crisis helpline immediately (US/Canada: **988** | UK: **111/999** | Bangladesh Kaan Pete Roi: `01779-554391`).

---

## Key Fixes & Upgrades

- **Fixed critical 8/10 feature-order bug:** The original `app.py` sent `EXPECTED_FEATURES` in a misaligned order relative to notebook Cell 35 (`sexual_activity` and `optimism` were swapped, shifting 8 columns). `src/config.py` now enforces a single canonical order across training, inference, and tests.
- **Added real LIME background data:** Replaced the 5 hardcoded dummy rows with real `artifacts/training_data_sample.npy` generated during training (`lime_real_data: true`).
- **Assessment-aware chat & UI polish:** Optional consent checkbox shares the screening result with `/api/chat` for personalized support; added **4-class probability breakdown bars**, **Clear Chat**, **Download Summary (`.txt`)**, offline server status check, and crisis support card.
- **Security hardened:** Malware and leaked API key purged from Git history, XSS escaping (`escapeHtml`), server-side Gemini proxy (`GEMINI_API_KEY` env var), CORS allowlist, static file allowlist, `debug=false` default, and strict input bounds.
- **Production ready:** Organized into `src/`, `static/`, `artifacts/`, `data/`, `notebooks/`, `tests/` with `Dockerfile`, `Procfile` (`gunicorn`), and passing `pytest` suite (`7/7`).

---

## Model Performance (Verified)

### Benchmark Comparison (from `notebooks/mental-disorder-classification.ipynb`, 5-fold CV)

| Model | CV Accuracy (Selected 10 Features) |
|---|---:|
| **CatBoost (selected)** | **90.0%** |
| XGBoost | 87.5% |
| SVC (RBF) | 86.7% |
| Random Forest | 82.5% |
| Logistic Regression | 82.5% |
| KNN | 81.7% |
| ANN | 80.0% |

### Retrained Production Artifact (`python -m src.train`)

| Evaluation | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| **5-Fold Stratified CV** (120 rows) | **90.0% ± 4.3%** | — | — | **0.8993** |
| **Holdout Test Set** (30 rows) | **96.7%** | **0.9688** | **0.9643** | **0.9641** |

**Confusion Matrix (Test Set):** `[[7, 0, 0, 0], [1, 6, 0, 0], [0, 0, 8, 0], [0, 0, 0, 8]]` (saved in [`artifacts/metrics.json`](artifacts/metrics.json)).

*(Small 120-row dataset — metrics are for educational demonstration only.)*

---

## Project Structure

```text
Conversational-AI/
├── app.py                               # Thin Flask API & static server
├── src/
│   ├── __init__.py
│   ├── config.py                        # Canonical feature order, maps & safety copy
│   ├── predict.py                       # Input validation, LIME & inference helpers
│   └── train.py                         # Reproducible CatBoost training + 5-fold CV
├── static/
│   ├── index.html                       # Assessment + chat UI
│   ├── script.js                        # XSS-safe logic, prob bars, summary export
│   └── style.css                        # Styling
├── artifacts/
│   ├── mental_health_model.pkl          # Trained CatBoostClassifier
│   ├── training_data_sample.npy         # Real training background data for LIME
│   └── metrics.json                     # Verified CV & test metrics
├── data/
│   └── Dataset-Mental-Disorders.csv     # 120-row dataset
├── notebooks/
│   └── mental-disorder-classification.ipynb
├── tests/
│   └── test_app.py                      # Automated pytest suite (7/7 passing)
├── Dockerfile                           # Production container (gunicorn)
├── Procfile                             # PaaS deployment entry point
├── .env.example                         # Environment template
├── requirements.txt                     # Runtime dependencies
├── requirements-dev.txt                 # Training & testing dependencies
├── .gitignore
├── LICENSE
└── README.md
```

---

## Quickstart

### Local

```bash
git clone https://github.com/SHAxSOURAV/Conversational-AI.git
cd Conversational-AI

python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=<your_rotated_key>

python app.py
```

Open **http://127.0.0.1:5000**.

### Docker

```bash
docker build -t mindconnect-ai .
docker run -p 5000:5000 --env-file .env mindconnect-ai
```

### Retrain & Run Tests

```bash
pip install -r requirements-dev.txt
python -m src.train
pytest -v
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the MindConnect AI web UI |
| `GET` | `/health` | Returns server, model, real-LIME, and Gemini chat status |
| `POST` | `/predict` | Validates 10 inputs; returns class, confidence, 4-class probabilities, LIME explanation, and `crisis_note` |
| `POST` | `/api/chat` | Proxies chat turns (+ optional assessment context) to Gemini API using server-side `GEMINI_API_KEY` |

---

## License

Released under the [MIT License](LICENSE).
