"""Signal specifications, target labels, demographic constants, emotion profiles."""
from __future__ import annotations

SIGNAL_SPECS: dict[str, dict] = {
    "EDA":   {"rate_hz": 4,    "unit": "uS",   "min": 0.01,   "max": 30.0},
    "BVP":   {"rate_hz": 64,   "unit": "nT",   "min": -300.0, "max": 300.0},
    "IBI":   {"rate_hz": None, "unit": "ms",   "min": 300.0,  "max": 1500.0},
    "ST":    {"rate_hz": 4,    "unit": "degC", "min": 25.0,   "max": 40.0},
    "ACC_X": {"rate_hz": 32,   "unit": "g",    "min": -4.0,   "max": 4.0},
    "ACC_Y": {"rate_hz": 32,   "unit": "g",    "min": -4.0,   "max": 4.0},
    "ACC_Z": {"rate_hz": 32,   "unit": "g",    "min": -4.0,   "max": 4.0},
}

COMBINED_RATE_HZ = 64

AFFECTIVE_EMOTIONS: tuple[str, ...] = ("Happy", "Anger", "Fear", "Disgust", "Sad", "Surprise")
NEED_STATES:        tuple[str, ...] = ("Hunger", "Thirst", "Toilet", "Tired")
BEHAVIOURAL_STATES: tuple[str, ...] = ("SIB", "ATO", "GAB")
ALL_TARGETS:        tuple[str, ...] = AFFECTIVE_EMOTIONS + NEED_STATES + BEHAVIOURAL_STATES
NEUTRAL_LABEL: str = "Neutral"

TARGET_CATEGORY: dict[str, str] = {}
for _t in AFFECTIVE_EMOTIONS:
    TARGET_CATEGORY[_t] = "affective"
for _t in NEED_STATES:
    TARGET_CATEGORY[_t] = "need"
for _t in BEHAVIOURAL_STATES:
    TARGET_CATEGORY[_t] = "behavioural"
TARGET_CATEGORY[NEUTRAL_LABEL] = "neutral"

AGE_MIN = 5
AGE_MAX = 15

DEMOGRAPHIC_GENDER_WEIGHTS: dict[str, float] = {"Male": 0.75, "Female": 0.22, "Non-binary": 0.03}

DEMOGRAPHIC_ETHNICITY_CATEGORIES: tuple[str, ...] = (
    "White British",
    "White Other",
    "Asian/Asian British",
    "Black/Black British",
    "Mixed/Other",
)
DEMOGRAPHIC_ETHNICITY_WEIGHTS: dict[str, float] = {
    "White British":        0.75,
    "White Other":          0.06,
    "Asian/Asian British":  0.09,
    "Black/Black British":  0.04,
    "Mixed/Other":          0.06,
}

DEMOGRAPHIC_SEVERITY_LEVELS: tuple[str, ...] = ("Low", "Medium", "Severe")
DEMOGRAPHIC_SEVERITY_WEIGHTS: dict[str, float] = {"Low": 0.45, "Medium": 0.40, "Severe": 0.15}
SEVERITY_REACTIVITY: dict[str, float] = {"Low": 1.0, "Medium": 1.3, "Severe": 1.6}

DEMOGRAPHIC_VERBAL_LEVELS: tuple[str, ...] = ("Verbal", "Minimally verbal", "Non-verbal")
DEMOGRAPHIC_VERBAL_WEIGHTS: dict[str, float] = {
    "Verbal": 0.55,
    "Minimally verbal": 0.25,
    "Non-verbal": 0.20,
}

DEMOGRAPHIC_COMORBIDITY_WEIGHTS: dict[str, float] = {"Yes": 0.70, "No": 0.30}

EMOTION_PROFILES: dict[str, dict] = {
    "Happy":    {"eda_amp": 1.2, "hr_delta":   5, "st_delta":  0.10, "motion": 0.30},
    "Anger":    {"eda_amp": 1.8, "hr_delta":  25, "st_delta":  0.40, "motion": 0.80},
    "Fear":     {"eda_amp": 1.8, "hr_delta":  30, "st_delta":  0.20, "motion": 0.50},
    "Disgust":  {"eda_amp": 1.5, "hr_delta":  15, "st_delta":  0.00, "motion": 0.40},
    "Sad":      {"eda_amp": 0.8, "hr_delta":  -5, "st_delta": -0.20, "motion": 0.10},
    "Surprise": {"eda_amp": 1.3, "hr_delta":  10, "st_delta":  0.00, "motion": 0.30},
    "Hunger":   {"eda_amp": 0.9, "hr_delta":   2, "st_delta": -0.10, "motion": 0.20},
    "Thirst":   {"eda_amp": 0.8, "hr_delta":   0, "st_delta":  0.00, "motion": 0.10},
    "Toilet":   {"eda_amp": 1.1, "hr_delta":   5, "st_delta":  0.00, "motion": 0.30},
    "Tired":    {"eda_amp": 0.7, "hr_delta": -10, "st_delta": -0.30, "motion": 0.05},
    "SIB":      {"eda_amp": 2.0, "hr_delta":  35, "st_delta":  0.30, "motion": 1.50},
    "ATO":      {"eda_amp": 1.9, "hr_delta":  30, "st_delta":  0.40, "motion": 1.80},
    "GAB":      {"eda_amp": 1.5, "hr_delta":  15, "st_delta":  0.20, "motion": 1.00},
    "Neutral":  {"eda_amp": 1.0, "hr_delta":   0, "st_delta":  0.00, "motion": 0.05},
}

NOISE_PROFILES: dict[str, dict] = {
    "clean":   {"eda": 0.01, "bvp": 0.5,  "ibi":  1.0, "st": 0.01, "acc": 0.005},
    "typical": {"eda": 0.05, "bvp": 5.0,  "ibi": 10.0, "st": 0.05, "acc": 0.020},
    "noisy":   {"eda": 0.20, "bvp": 20.0, "ibi": 30.0, "st": 0.15, "acc": 0.080},
}
