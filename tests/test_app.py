"""Automated tests for MindConnect AI config, validation, and Flask API routes."""

from __future__ import annotations

import app as flask_app_module
from src.config import CLASS_NAMES, EXPECTED_FEATURES, FEATURE_TO_CSV_COLUMN
from src.predict import parse_input_values


SAMPLE_VALID = {
    "mood_swing": "Yes",
    "sexual_activity": 3,
    "optimism": 4,
    "sadness": "Usually",
    "exhausted": "Sometimes",
    "authority_respect": "No",
    "euphoric": "Seldom",
    "suicidal_thoughts": "Yes",
    "sleep_disorder": "Sometimes",
    "concentration": 3,
}


def test_feature_order_matches_training_notebook():
    assert EXPECTED_FEATURES == [
        "mood_swing",
        "sexual_activity",
        "optimism",
        "sadness",
        "exhausted",
        "authority_respect",
        "euphoric",
        "suicidal_thoughts",
        "sleep_disorder",
        "concentration",
    ]
    assert set(EXPECTED_FEATURES) == set(FEATURE_TO_CSV_COLUMN.keys())
    assert len(CLASS_NAMES) == 4


def test_parse_input_values_valid_and_bounds():
    vals, err = parse_input_values(SAMPLE_VALID)
    assert err is None and vals is not None
    assert len(vals) == 10
    assert vals[0] == 1.0  # mood_swing
    assert vals[1] == 3.0  # sexual_activity
    assert vals[2] == 4.0  # optimism

    bad = dict(SAMPLE_VALID, optimism=99)
    vals_bad, err_bad = parse_input_values(bad)
    assert vals_bad is None and "between 1 and 10" in str(err_bad)


def test_health_endpoint():
    client = flask_app_module.app.test_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["lime_real_data"] is True
    assert body["feature_count"] == 10


def test_predict_endpoint_and_crisis_flag():
    client = flask_app_module.app.test_client()
    resp = client.post("/predict", json=SAMPLE_VALID)
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["class_name"] in CLASS_NAMES
    assert len(body["probabilities"]) == 4
    assert body["crisis_note"] is True
    assert "crisis_resources" in body
    assert body["lime_real_data"] is True


def test_predict_rejects_missing_feature():
    client = flask_app_module.app.test_client()
    incomplete = dict(SAMPLE_VALID)
    incomplete.pop("sadness")
    resp = client.post("/predict", json=incomplete)
    assert resp.status_code == 400


def test_static_allowlist_blocks_secrets():
    client = flask_app_module.app.test_client()
    assert client.get("/").status_code == 200
    assert client.get("/app.py").status_code == 404
    assert client.get("/.env").status_code == 404


def test_chat_requires_api_key_or_valid_body(monkeypatch):
    client = flask_app_module.app.test_client()
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    resp = client.post("/api/chat", json={"contents": [{"role": "user", "parts": [{"text": "Hi"}]}]})
    assert resp.status_code == 503
