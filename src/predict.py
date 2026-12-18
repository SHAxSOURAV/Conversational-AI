"""Validation, LIME explainability, and inference helpers for MindConnect AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import (
    ARTIFACTS_DIR,
    BINARY_FEATURES,
    CLASS_NAMES,
    EXPECTED_FEATURES,
    FRIENDLY_NAMES,
    LABEL_MESSAGES,
    RANGE_FEATURES,
    SCALE_FEATURES,
    SCALE_MAP,
    YES_NO_MAP,
)


def parse_input_values(data: dict[str, Any]) -> tuple[list[float] | None, str | None]:
    """Validate and convert incoming JSON feature dict into canonical ordered floats."""
    values: list[float] = []
    for feature in EXPECTED_FEATURES:
        raw = data.get(feature)
        if raw is None:
            return None, f"Missing feature: {feature}"

        if feature in BINARY_FEATURES:
            if isinstance(raw, str):
                mapped = YES_NO_MAP.get(raw.strip())
                if mapped is None:
                    return None, f"Invalid value for {feature}. Expected 'Yes', 'No', 0, or 1."
                values.append(float(mapped))
            else:
                try:
                    num = int(raw)
                except (ValueError, TypeError):
                    return None, f"Invalid value for {feature}. Expected 'Yes', 'No', 0, or 1."
                if num not in (0, 1):
                    return None, f"Invalid value for {feature}. Expected 'Yes', 'No', 0, or 1."
                values.append(float(num))

        elif feature in SCALE_FEATURES:
            if isinstance(raw, str):
                mapped = SCALE_MAP.get(raw.strip())
                if mapped is None:
                    return None, f"Invalid value for {feature}. Expected Seldom/Sometimes/Usually/Most-Often or 1-4."
                values.append(float(mapped))
            else:
                try:
                    num = int(raw)
                except (ValueError, TypeError):
                    return None, f"Invalid value for {feature}. Expected 1-4."
                if num not in (1, 2, 3, 4):
                    return None, f"Invalid value for {feature}. Expected 1-4."
                values.append(float(num))

        else:
            try:
                num_f = float(raw)
            except (ValueError, TypeError):
                return None, f"Invalid numerical value for {feature}."
            if feature in RANGE_FEATURES and not (1.0 <= num_f <= 10.0):
                return None, f"Value for {feature} must be between 1 and 10."
            values.append(num_f)

    return values, None


def load_bundle(artifacts_dir: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    """Load trained CatBoost model, real LIME training sample, and metrics."""
    import joblib
    import numpy as np
    from lime.lime_tabular import LimeTabularExplainer

    artifacts_dir = Path(artifacts_dir)
    model_path = artifacts_dir / "mental_health_model.pkl"
    sample_path = artifacts_dir / "training_data_sample.npy"
    metrics_path = artifacts_dir / "metrics.json"

    model = joblib.load(model_path) if model_path.exists() else None
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None

    lime_real_data = False
    if sample_path.exists():
        training_sample = np.load(sample_path)
        lime_real_data = True
    else:
        training_sample = None

    explainer = None
    if model is not None and training_sample is not None:
        explainer = LimeTabularExplainer(
            training_data=training_sample,
            feature_names=EXPECTED_FEATURES,
            class_names=CLASS_NAMES,
            mode="classification",
            discretize_continuous=True,
            random_state=42,
        )

    return {
        "model": model,
        "explainer": explainer,
        "lime_real_data": lime_real_data,
        "metrics": metrics,
    }


def predict_assessment(data: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    """Validate inputs, predict all 4 class probabilities, and explain with LIME."""
    import numpy as np

    model = bundle.get("model")
    if model is None:
        raise RuntimeError("Model is not loaded.")

    values, error = parse_input_values(data)
    if error is not None or values is None:
        raise ValueError(error or "Invalid input.")

    features = np.array(values, dtype=float).reshape(1, -1)
    probs = np.asarray(model.predict_proba(features)[0], dtype=float)
    class_idx = int(np.argmax(probs))

    class_name = CLASS_NAMES[class_idx] if class_idx < len(CLASS_NAMES) else "Unknown"
    support_message = LABEL_MESSAGES.get(class_idx, "")
    suicidal_flag = values[EXPECTED_FEATURES.index("suicidal_thoughts")] == 1.0

    probabilities = [
        {"label": CLASS_NAMES[i], "percentage": round(float(probs[i]) * 100.0, 1)}
        for i in range(min(len(CLASS_NAMES), len(probs)))
    ]

    top_features: list[dict[str, Any]] = []
    explanation_lines: list[str] = []
    explainer = bundle.get("explainer")
    if explainer is not None:
        try:
            exp = explainer.explain_instance(
                features[0],
                model.predict_proba,
                num_features=3,
                top_labels=1,
            )
            for feat_str, weight in exp.as_list(label=class_idx):
                matched = next((f for f in EXPECTED_FEATURES if f in feat_str), None)
                display_name = FRIENDLY_NAMES.get(matched, feat_str)
                explanation_lines.append(f"- {display_name}: {feat_str}")
                top_features.append(
                    {
                        "feature": display_name,
                        "raw_explanation": feat_str,
                        "importance": round(float(weight), 4),
                    }
                )
        except Exception as exc:
            print(f"LIME explanation warning: {exc}")

    explanation_text = (
        "Key features influencing this result:\n" + "\n".join(explanation_lines)
        if explanation_lines
        else "Feature explanation unavailable."
    )

    return {
        "class_index": class_idx,
        "class_name": class_name,
        "prediction": f"{class_name}! {support_message}".strip(),
        "confidence": round(float(probs[class_idx]) * 100.0, 1),
        "probabilities": probabilities,
        "explanation": explanation_text,
        "top_features": top_features,
        "crisis_note": suicidal_flag,
        "lime_real_data": bool(bundle.get("lime_real_data")),
    }
