"""Reproducible CatBoost training script for MindConnect AI.

Fixes:
- Locks exact canonical feature order from ``src.config.EXPECTED_FEATURES``.
- Strips trailing whitespace (e.g., ``'YES '`` in ``Suicidal thoughts``).
- Evaluates with stratified 5-fold CV and holdout test metrics.
- Saves real ``artifacts/training_data_sample.npy`` for reliable LIME explanations.

Usage:
    python -m src.train
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

from src.config import (
    ARTIFACTS_DIR,
    BINARY_FEATURES,
    CLASS_NAMES,
    CLASS_NAME_TO_INDEX,
    DATA_DIR,
    EXPECTED_FEATURES,
    FEATURE_TO_CSV_COLUMN,
    RANGE_FEATURES,
    SCALE_FEATURES,
    SCALE_MAP,
    YES_NO_MAP,
)

DEFAULT_DATA_PATH = DATA_DIR / "Dataset-Mental-Disorders.csv"


def _encode_dataframe(df):
    import numpy as np
    import pandas as pd

    encoded = pd.DataFrame(index=df.index)
    for feat in EXPECTED_FEATURES:
        csv_col = FEATURE_TO_CSV_COLUMN[feat]
        series = df[csv_col].astype(str).str.strip()

        if feat in BINARY_FEATURES:
            encoded[feat] = series.map(YES_NO_MAP).astype(float)
        elif feat in SCALE_FEATURES:
            encoded[feat] = series.map(SCALE_MAP).astype(float)
        elif feat in RANGE_FEATURES:
            # Raw format is e.g. '3 From 10'
            encoded[feat] = series.str.extract(r"(\d+)")[0].astype(float)
        else:
            raise ValueError(f"Unhandled feature: {feat}")

        if encoded[feat].isna().any():
            bad = series[encoded[feat].isna()].unique().tolist()
            raise ValueError(f"Unmapped values in {csv_col}: {bad}")

    y = df["Expert Diagnose"].astype(str).str.strip().map(CLASS_NAME_TO_INDEX)
    if y.isna().any():
        bad = df["Expert Diagnose"][y.isna()].unique().tolist()
        raise ValueError(f"Unmapped labels: {bad}")

    return encoded[EXPECTED_FEATURES].to_numpy(dtype=np.float64), y.to_numpy(dtype=np.int64)


def train(
    data_path: Path = DEFAULT_DATA_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
    random_state: int = 42,
) -> dict:
    import joblib
    import numpy as np
    import pandas as pd
    from catboost import CatBoostClassifier
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
    from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

    data_path = Path(data_path)
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path, encoding="utf-8-sig")
    X, y = _encode_dataframe(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y
    )

    model = CatBoostClassifier(
        iterations=150,
        learning_rate=0.1,
        depth=4,
        verbose=0,
        random_state=random_state,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_scores = cross_validate(model, X, y, cv=cv, scoring=("accuracy", "f1_macro"))

    model.fit(X_train, y_train)
    y_pred = np.asarray(model.predict(X_test)).reshape(-1).astype(int)

    metrics = {
        "model_type": "CatBoostClassifier",
        "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "feature_order": EXPECTED_FEATURES,
        "class_names": CLASS_NAMES,
        "cv_5fold": {
            "accuracy_mean": round(float(np.mean(cv_scores["test_accuracy"])), 4),
            "accuracy_std": round(float(np.std(cv_scores["test_accuracy"])), 4),
            "f1_macro_mean": round(float(np.mean(cv_scores["test_f1_macro"])), 4),
        },
        "test": {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision_macro": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "recall_macro": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "f1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        },
    }

    joblib.dump(model, artifacts_dir / "mental_health_model.pkl")
    np.save(artifacts_dir / "training_data_sample.npy", X_train)
    (artifacts_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Saved model, real training_data_sample.npy, and metrics.json to:", artifacts_dir)
    print(json.dumps(metrics, indent=2))
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the MindConnect AI CatBoost classifier.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(data_path=args.data, artifacts_dir=args.artifacts)
