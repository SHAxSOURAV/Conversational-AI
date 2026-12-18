# MindConnect AI — Mental Health Assessment & Conversational Chatbot

[![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-API-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![CatBoost](https://img.shields.io/badge/CatBoost-Classifier-FFCC00)](https://catboost.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A web application combining a **CatBoost** mental-health symptom assessment classifier (with **LIME** explanations) and a **Gemini** conversational support chatbot served behind a secure Flask backend proxy.

> **Mental Health & Safety Disclaimer:** MindConnect AI is strictly for **educational and portfolio demonstration purposes**. It is **not** a medical device or clinical diagnosis tool. If you or someone you know is struggling or experiencing thoughts of self-harm, please contact a qualified professional or local crisis helpline immediately (e.g., **988** in the US/Canada, **111/999** in the UK, or **Kaan Pete Roi** in Bangladesh: `01779-554391`).

---

## Security Fixes Applied

1. **Removed injected malware:** Deleted the malicious `utils/session.py` EtherHiding blockchain dropper and removed `import utils.transport` / `import utils.session` from `app.py`.
2. **Removed leaked API key:** Deleted `gimi api key.txt` and removed the hardcoded Gemini API key from `script.js`. Gemini calls now route through the Flask backend (`/api/chat`) using the `GEMINI_API_KEY` environment variable.
3. **Fixed XSS vulnerability:** Added HTML escaping (`escapeHtml`) in `script.js` before rendering user/bot chat messages and assessment explanations.
4. **Hardened Flask server:** Disabled `debug=True` by default (controlled via `FLASK_DEBUG`), restricted CORS via `ALLOWED_ORIGINS`, validated all input bounds, and served only allowlisted static frontend files.
5. **Cleaned `.gitignore`:** Added proper Python/secret ignores (`.env`, `*api*key*.txt`, `__pycache__/`, `.venv/`, `.vscode/`).

> **Important:** Because an older commit previously contained a committed API key and malware loader, **rotate/revoke any old Gemini API key immediately** and avoid checking out commits prior to this cleanup.

---

## Project Structure

```text
Conversational-AI/
├── app.py                              # Flask backend + static serving + /predict + /api/chat
├── index.html                          # Frontend UI (assessment form + chat)
├── script.js                           # XSS-safe frontend logic (no API key!)
├── style.css                           # Custom styling
├── mental_health_model.pkl             # Trained CatBoostClassifier (10 features, 4 classes)
├── Dataset-Mental-Disorders.csv        # 120-row dataset
├── mental-disorder-classification.ipynb# EDA & model training notebook
├── .env.example                        # Environment variable template
├── requirements.txt                    # Python dependencies
├── .gitignore
├── LICENSE
└── README.md
```

---

## Quickstart

### 1. Clone & install dependencies

```bash
git clone https://github.com/SHAxSOURAV/Conversational-AI.git
cd Conversational-AI

python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure your Gemini API key

```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=your_new_rotated_key
```

*(Never commit `.env` to Git!)*

### 3. Run the app

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the web UI (`index.html`) |
| `GET` | `/health` | Returns server, model, LIME, and chat configuration status |
| `POST` | `/predict` | Accepts the 10 symptom inputs and returns predicted label, confidence, LIME explanation, and `crisis_note` flag |
| `POST` | `/api/chat` | Proxies conversation turns to the Gemini API using server-side `GEMINI_API_KEY` |

---

## Security & Notes

- Only load `.pkl` / `.joblib` model files from trusted sources.
- Always keep `FLASK_DEBUG=false` outside local development.

## License

Released under the [MIT License](LICENSE).
