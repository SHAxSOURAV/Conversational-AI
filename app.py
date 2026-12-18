"""Flask backend for MindConnect AI (Assessment API + Gemini Chat Proxy)."""

from __future__ import annotations

import os
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import requests

from src.config import (
    BASE_SYSTEM_INSTRUCTION,
    CRISIS_RESOURCES_TEXT,
    EXPECTED_FEATURES,
    STATIC_DIR,
)
from src.predict import load_bundle, predict_assessment

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

ALLOWED_STATIC_FILES = {"index.html", "style.css", "script.js"}
MAX_CHAT_TURNS = 20
MAX_MESSAGE_CHARS = 2000

app = Flask(__name__)

_allowed_origins = [
    origin.strip()
    for origin in os.environ.get(
        "ALLOWED_ORIGINS",
        "http://127.0.0.1:5000,http://localhost:5000",
    ).split(",")
    if origin.strip()
]
CORS(app, origins=_allowed_origins)

bundle = load_bundle()


@app.route("/", methods=["GET"])
def serve_index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/<path:filename>", methods=["GET"])
def serve_static(filename: str):
    if filename not in ALLOWED_STATIC_FILES:
        return jsonify({"error": "Not found."}), 404
    return send_from_directory(STATIC_DIR, filename)


@app.route("/health", methods=["GET"])
def health():
    metrics = bundle.get("metrics") or {}
    return jsonify(
        {
            "status": "ok",
            "model_loaded": bundle.get("model") is not None,
            "lime_ready": bundle.get("explainer") is not None,
            "lime_real_data": bool(bundle.get("lime_real_data")),
            "chat_configured": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
            "feature_count": len(EXPECTED_FEATURES),
            "cv_accuracy": (metrics.get("cv_5fold") or {}).get("accuracy_mean"),
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON body."}), 400

    try:
        result = predict_assessment(data, bundle)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 500
    except Exception as exc:
        print(f"Prediction error: {exc}")
        return jsonify({"error": "Prediction failed."}), 500

    if result["crisis_note"]:
        result["crisis_resources"] = CRISIS_RESOURCES_TEXT
    return jsonify(result)


def _sanitize_contents(raw_contents: list) -> tuple[list[dict] | None, str | None]:
    sanitized: list[dict] = []
    for turn in raw_contents[-MAX_CHAT_TURNS:]:
        if not isinstance(turn, dict):
            return None, "Each chat turn must be an object."
        role = turn.get("role")
        if role not in ("user", "model"):
            return None, "Each chat turn role must be 'user' or 'model'."
        parts = turn.get("parts")
        if not isinstance(parts, list) or not parts:
            return None, "Each chat turn must contain non-empty 'parts'."
        text = str(parts[0].get("text", "") if isinstance(parts[0], dict) else "").strip()
        if not text:
            return None, "Chat messages cannot be empty."
        if len(text) > MAX_MESSAGE_CHARS:
            return None, f"Message exceeds maximum length of {MAX_MESSAGE_CHARS} characters."
        sanitized.append({"role": role, "parts": [{"text": text}]})
    return sanitized, None


@app.route("/api/chat", methods=["POST"])
def chat():
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return jsonify(
            {
                "error": (
                    "GEMINI_API_KEY is not configured on the server. "
                    "Add it to your .env file to enable live AI chat."
                )
            }
        ), 503

    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("contents"), list):
        return jsonify({"error": "Request body must include a 'contents' list."}), 400

    contents, err = _sanitize_contents(data["contents"])
    if err or not contents:
        return jsonify({"error": err or "Empty conversation."}), 400

    # Optional opt-in assessment context for personalized, empathetic responses
    system_text = BASE_SYSTEM_INSTRUCTION
    assessment_ctx = data.get("assessment_context")
    if isinstance(assessment_ctx, dict) and assessment_ctx.get("class_name"):
        cls_name = str(assessment_ctx["class_name"])[:60]
        conf = assessment_ctx.get("confidence")
        top_feats = assessment_ctx.get("top_features") or []
        feat_summary = ", ".join(str(f)[:40] for f in top_feats[:3])
        system_text += (
            f"\n\nOptional self-assessment context shared by the user: "
            f"model screening pattern = {cls_name}"
            + (f" ({conf}% confidence)" if conf is not None else "")
            + (f"; key factors = {feat_summary}" if feat_summary else "")
            + ". Treat this gently as non-diagnostic context only."
        )

    gemini_model = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash").strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent"

    try:
        resp = requests.post(
            url,
            params={"key": api_key},
            json={
                "system_instruction": {"parts": [{"text": system_text}]},
                "contents": contents,
            },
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

    try:
        reply_text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError, ValueError):
        return jsonify({"error": "Unexpected empty response from Gemini API."}), 502

    return jsonify({"reply": reply_text})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="127.0.0.1", port=port, debug=debug_mode)
