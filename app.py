"""Flask backend for MindConnect AI (Mental Health Assessment + Gemini Chat Proxy)."""

from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import joblib
import numpy as np
import requests
from lime.lime_tabular import LimeTabularExplainer

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

BASE_DIR = Path(__file__).resolve().parent
ALLOWED_STATIC_FILES = {"index.html", "style.css", "script.js"}

app = Flask(__name__)

# Restrict CORS to configured origins (localhost defaults for local dev)
_allowed_origins = [
    origin.strip()
    for origin in os.environ.get(
        "ALLOWED_ORIGINS",
        "http://127.0.0.1:5000,http://localhost:5000",
    ).split(",")
    if origin.strip()
]
CORS(app, origins=_allowed_origins)

# Load classification model
model_path = BASE_DIR / "mental_health_model.pkl"
try:
    model = joblib.load(model_path)
    print(f"Model loaded successfully from {model_path.name}.")
except Exception as exc:
    print(f"Error loading model: {exc}")
    model = None

# Load optional training data sample for LIME
training_data_path = BASE_DIR / "training_data_sample.npy"
training_data_for_lime = None
if training_data_path.exists():
    try:
        training_data_for_lime = np.load(training_data_path)
        print("Training data for LIME loaded successfully.")
    except Exception as exc:
        print(f"Error loading training data for LIME: {exc}")

EXPECTED_FEATURES = [
    "mood_swing",
    "optimism",
    "sadness",
    "exhausted",
    "authority_respect",
    "euphoric",
    "suicidal_thoughts",
    "sleep_disorder",
    "sexual_activity",
    "concentration",
]

BINARY_FEATURES = {"mood_swing", "authority_respect", "suicidal_thoughts"}
SCALE_FEATURES = {"sadness", "exhausted", "euphoric", "sleep_disorder"}
RANGE_FEATURES = {"optimism", "sexual_activity", "concentration"}

SCALE_MAP = {"Seldom": 1, "Sometimes": 2, "Usually": 3, "Most-Often": 4}
YES_NO_MAP = {"Yes": 1, "No": 0}

FRIENDLY_NAMES = {
    "mood_swing": "Mood Swings",
    "suicidal_thoughts": "Suicidal Thoughts",
    "authority_respect": "Respect for Authority",
    "sadness": "Sadness",
    "exhausted": "Exhaustion",
    "euphoric": "Euphoric Feelings",
    "sleep_disorder": "Sleep Disorders",
    "sexual_activity": "Sexual Activity",
    "optimism": "Optimism",
    "concentration": "Concentration",
}

LABEL_MAP = {
    0: "Normal! Hey, you're doing great — remember I'm here anytime you want to chat or check in.",
    1: "Bipolar Type-1! Feelings can have big ups and downs, and you don't have to navigate them alone.",
    2: "Bipolar Type-2! Understanding your emotional patterns is a strong first step — consider sharing this with a professional.",
    3: "Depression! Some days are tough, and reaching out for support from loved ones or a professional can really help.",
}

SYSTEM_INSTRUCTION = (
    "You are MindConnect AI, an empathetic, supportive well-being companion. "
    "Be warm, clear, and concise. You are NOT a licensed doctor or therapist — "
    "never provide a medical diagnosis or prescribe medication. "
    "If the user mentions self-harm or suicidal thoughts, respond compassionately "
    "and encourage contacting a trusted person or local crisis helpline immediately."
)

# Initialize LIME explainer
_lime_background = (
    training_data_for_lime
    if training_data_for_lime is not None
    else np.array(
        [
            [1, 6, 2, 3, 1, 2, 0, 2, 6, 7],
            [0, 3, 4, 4, 1, 4, 1, 4, 3, 2],
            [1, 8, 3, 3, 0, 3, 0, 3, 5, 6],
            [0, 5, 1, 1, 0, 1, 0, 1, 8, 9],
            [1, 7, 3, 2, 1, 2, 1, 3, 4, 5],
        ]
    )
)

try:
    lime_explainer = LimeTabularExplainer(
        training_data=_lime_background,
        feature_names=EXPECTED_FEATURES,
        class_names=list(LABEL_MAP.values()),
        mode="classification",
        discretize_continuous=True,
    )
except Exception as exc:
    print(f"Error initializing LIME explainer: {exc}")
    lime_explainer = None


@app.route("/", methods=["GET"])
def serve_index():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/<path:filename>", methods=["GET"])
def serve_static(filename: str):
    if filename not in ALLOWED_STATIC_FILES:
        return jsonify({"error": "Not found."}), 404
    return send_from_directory(BASE_DIR, filename)


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "model_loaded": model is not None,
            "lime_ready": lime_explainer is not None,
            "lime_real_data": training_data_for_lime is not None,
            "chat_configured": bool(os.environ.get("GEMINI_API_KEY")),
        }
    )


def _parse_input_values(data: dict) -> tuple[list[float] | None, str | None]:
    values: list[float] = []
    for feature in EXPECTED_FEATURES:
        raw = data.get(feature)
        if raw is None:
            return None, f"Missing feature: {feature}"

        if feature in BINARY_FEATURES:
            val = YES_NO_MAP.get(raw)
            if val is None:
                try:
                    val = int(raw)
                except (ValueError, TypeError):
                    return None, f"Invalid value for {feature}. Expected 'Yes', 'No', 0, or 1."
                if val not in (0, 1):
                    return None, f"Invalid value for {feature}. Expected 'Yes', 'No', 0, or 1."
            values.append(float(val))
        elif feature in SCALE_FEATURES:
            val = SCALE_MAP.get(raw)
            if val is None:
                try:
                    val = int(raw)
                except (ValueError, TypeError):
                    return None, f"Invalid value for {feature}. Expected Seldom/Sometimes/Usually/Most-Often or 1-4."
                if val not in (1, 2, 3, 4):
                    return None, f"Invalid value for {feature}. Expected 1-4."
            values.append(float(val))
        else:
            try:
                num = float(raw)
            except (ValueError, TypeError):
                return None, f"Invalid numerical value for {feature}."
            if feature in RANGE_FEATURES and not (1.0 <= num <= 10.0):
                return None, f"Value for {feature} must be between 1 and 10."
            values.append(num)

    return values, None


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded."}), 500

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON body."}), 400

    input_values, error = _parse_input_values(data)
    if error is not None or input_values is None:
        return jsonify({"error": error}), 400

    suicidal_flag = bool(input_values[EXPECTED_FEATURES.index("suicidal_thoughts")] == 1.0)

    try:
        features_array = np.array(input_values, dtype=float).reshape(1, -1)
        proba = model.predict_proba(features_array)[0]
        class_idx = int(np.argmax(proba))
        disorder_label = LABEL_MAP.get(class_idx, "Unknown condition")

        explanation_lines: list[str] = []
        top_contributions: list[dict] = []

        if lime_explainer is not None:
            try:
                explanation = lime_explainer.explain_instance(
                    features_array[0],
                    model.predict_proba,
                    num_features=3,
                    top_labels=1,
                )
                for feat_str, weight in explanation.as_list(label=class_idx):
                    matched = next((f for f in EXPECTED_FEATURES if f in feat_str), None)
                    display_name = FRIENDLY_NAMES.get(matched, feat_str)
                    explanation_lines.append(f"- {display_name}: {feat_str}")
                    top_contributions.append(
                        {
                            "feature": display_name,
                            "raw_explanation": feat_str,
                            "importance": round(float(weight), 4),
                        }
                    )
            except Exception as exc:
                print(f"LIME explanation error: {exc}")

        explanation_text = (
            "Key features influencing this result:\n" + "\n".join(explanation_lines)
            if explanation_lines
            else "No feature explanation available."
        )

        return jsonify(
            {
                "prediction": disorder_label,
                "class_index": class_idx,
                "confidence": round(float(proba[class_idx]) * 100.0, 1),
                "explanation": explanation_text,
                "top_features": top_contributions,
                "crisis_note": suicidal_flag,
                "lime_using_fallback_data": training_data_for_lime is None,
            }
        )
    except Exception as exc:
        print(f"Prediction error: {exc}")
        return jsonify({"error": "Prediction failed."}), 500


@app.route("/api/chat", methods=["POST"])
def chat():
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return jsonify(
            {
                "error": (
                    "GEMINI_API_KEY is not configured on the server. "
                    "Set it in your environment or .env file."
                )
            }
        ), 503

    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("contents"), list):
        return jsonify({"error": "Request body must include a 'contents' list."}), 400

    contents = data["contents"][-20:]  # Keep recent context bounded
    gemini_model = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash").strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent"

    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
        "contents": contents,
    }

    try:
        resp = requests.post(
            url,
            params={"key": api_key},
            json=payload,
            timeout=30,
        )
    except requests.RequestException as exc:
        print(f"Gemini request failed: {exc}")
        return jsonify({"error": "Failed to reach Gemini API."}), 502

    if not resp.ok:
        try:
            err_msg = resp.json().get("error", {}).get("message", resp.text)
        except ValueError:
            err_msg = resp.text
        return jsonify({"error": f"Gemini API error ({resp.status_code}): {err_msg}"}), 502

    body = resp.json()
    try:
        reply_text = body["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError):
        return jsonify({"error": "Unexpected empty response from Gemini API."}), 502

    return jsonify({"reply": reply_text})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="127.0.0.1", port=port, debug=debug_mode)
