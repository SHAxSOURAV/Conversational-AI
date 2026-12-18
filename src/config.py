"""Single source of truth for feature order, encodings, and labels.

CRITICAL: This exact order matches Cell 35 of the training notebook so
training and inference can NEVER drift out of alignment again.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
STATIC_DIR = PROJECT_ROOT / "static"
DATA_DIR = PROJECT_ROOT / "data"

# Canonical API / model feature order (index 0..9)
EXPECTED_FEATURES: list[str] = [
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

# Matching raw CSV column names (preserving dataset spelling)
FEATURE_TO_CSV_COLUMN: dict[str, str] = {
    "mood_swing": "Mood Swing",
    "sexual_activity": "Sexual Activity",
    "optimism": "Optimisim",
    "sadness": "Sadness",
    "exhausted": "Exhausted",
    "authority_respect": "Authority Respect",
    "euphoric": "Euphoric",
    "suicidal_thoughts": "Suicidal thoughts",
    "sleep_disorder": "Sleep dissorder",
    "concentration": "Concentration",
}

BINARY_FEATURES = {"mood_swing", "authority_respect", "suicidal_thoughts"}
SCALE_FEATURES = {"sadness", "exhausted", "euphoric", "sleep_disorder"}
RANGE_FEATURES = {"optimism", "sexual_activity", "concentration"}

YES_NO_MAP: dict[str, int] = {"No": 0, "NO": 0, "no": 0, "Yes": 1, "YES": 1, "yes": 1}
SCALE_MAP: dict[str, int] = {"Seldom": 1, "Sometimes": 2, "Usually": 3, "Most-Often": 4}

FRIENDLY_NAMES: dict[str, str] = {
    "mood_swing": "Mood Swings",
    "sexual_activity": "Sexual Activity",
    "optimism": "Optimism",
    "sadness": "Sadness",
    "exhausted": "Exhaustion",
    "authority_respect": "Respect for Authority",
    "euphoric": "Euphoric Feelings",
    "suicidal_thoughts": "Suicidal Thoughts",
    "sleep_disorder": "Sleep Disorders",
    "concentration": "Concentration",
}

CLASS_NAMES: list[str] = [
    "Normal",
    "Bipolar Type-1",
    "Bipolar Type-2",
    "Depression",
]

CLASS_NAME_TO_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}

LABEL_MESSAGES: dict[int, str] = {
    0: "Hey, you're doing great — remember I'm here anytime you want to chat or check in.",
    1: "Feelings can have big ups and downs, and you don't have to navigate them alone.",
    2: "Understanding your emotional patterns is a strong first step — consider sharing this with a professional.",
    3: "Some days are tough, and reaching out to loved ones or a professional can really help.",
}

BASE_SYSTEM_INSTRUCTION = (
    "You are MindConnect AI, an empathetic, supportive well-being companion. "
    "Be warm, clear, and concise. You are NOT a licensed doctor or therapist — "
    "never provide a medical diagnosis or prescribe medication. "
    "If the user mentions self-harm or suicidal thoughts, respond compassionately "
    "and encourage contacting a trusted person or local crisis helpline immediately."
)

CRISIS_RESOURCES_TEXT = (
    "If you are experiencing thoughts of self-harm or feel overwhelmed, please reach out to "
    "a trusted person, a mental health professional, or your local crisis helpline immediately "
    "(US/Canada: 988 | UK: 111/999 | Bangladesh Kaan Pete Roi: 01779-554391)."
)
