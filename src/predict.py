import json
from pathlib import Path

import joblib
import pandas as pd

from src.config import FEATURE_COLUMNS, MODELS_DIR


def _load_model(kind: str = "reg", name: str = "best"):
    if name == "best" and kind == "reg":
        path = MODELS_DIR / "reg_best.joblib"
    else:
        path = MODELS_DIR / f"{kind}_{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at {path}. Run: python -m src.train"
        )
    return joblib.load(path)


def build_input_row(
    gender: str,
    parental_education: str,
    lunch_type: str,
    study_hours: float,
    attendance_percent: int,
    sleep_hours: float,
    previous_score: int,
    assignments_completed_percent: int,
    extracurricular: int,
    tutoring: int,
    internet_access: int,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "gender": gender,
                "parental_education": parental_education,
                "lunch_type": lunch_type,
                "study_hours": study_hours,
                "attendance_percent": attendance_percent,
                "sleep_hours": sleep_hours,
                "previous_score": previous_score,
                "assignments_completed_percent": assignments_completed_percent,
                "extracurricular": extracurricular,
                "tutoring": tutoring,
                "internet_access": internet_access,
            }
        ]
    )


def predict_score(row: pd.DataFrame, model_name: str = "best") -> float:
    pipe = _load_model("reg", model_name)
    return float(pipe.predict(row[FEATURE_COLUMNS])[0])


def predict_category(row: pd.DataFrame, model_name: str = "random_forest") -> str:
    path = MODELS_DIR / f"cls_{model_name}.joblib"
    if not path.exists():
        model_name = "gradient_boosting"
        path = MODELS_DIR / f"cls_{model_name}.joblib"
    pipe = joblib.load(path)
    return str(pipe.predict(row[FEATURE_COLUMNS])[0])


def load_metrics() -> dict:
    path = MODELS_DIR / "metrics.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


def load_feature_importance(model_name: str = "random_forest") -> dict:
    path = MODELS_DIR / f"reg_{model_name}_importance.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}
