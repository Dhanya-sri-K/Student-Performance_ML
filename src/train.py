"""Train and evaluate ML models; save artifacts to models/."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    FEATURE_COLUMNS,
    MODELS_DIR,
    RANDOM_STATE,
    TARGET_CLASSIFICATION,
    TARGET_REGRESSION,
)
from src.data_loader import load_students
from src.preprocessing import build_preprocessor, get_feature_names


def _regression_models():
    return {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=100, random_state=RANDOM_STATE, max_depth=12
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=100, random_state=RANDOM_STATE, max_depth=5
        ),
    }


def _classification_models():
    return {
        "linear_regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "random_forest": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE, max_depth=12
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=100, random_state=RANDOM_STATE, max_depth=5
        ),
    }


def _feature_importance(model, feature_names: list[str]) -> dict:
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    elif hasattr(model, "coef_"):
        imp = np.abs(model.coef_).ravel()
        if len(imp) != len(feature_names):
            return {}
    else:
        return {}
    pairs = sorted(zip(feature_names, imp), key=lambda x: x[1], reverse=True)
    return {k: float(v) for k, v in pairs[:15]}


def train_all(df: pd.DataFrame | None = None) -> dict:
    df = df if df is not None else load_students()
    X = df[FEATURE_COLUMNS]
    y_reg = df[TARGET_REGRESSION]
    y_cls = df[TARGET_CLASSIFICATION]

    X_train, X_test, y_train_reg, y_test_reg = train_test_split(
        X, y_reg, test_size=0.2, random_state=RANDOM_STATE
    )
    _, _, y_train_cls, y_test_cls = train_test_split(
        X, y_cls, test_size=0.2, random_state=RANDOM_STATE
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = {"regression": {}, "classification": {}, "best_regression": None}
    feature_names: list[str] = []

    for name, estimator in _regression_models().items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", estimator)])
        pipe.fit(X_train, y_train_reg)
        pred = pipe.predict(X_test)
        metrics["regression"][name] = {
            "r2": float(r2_score(y_test_reg, pred)),
            "mae": float(mean_absolute_error(y_test_reg, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_test_reg, pred))),
        }
        joblib.dump(pipe, MODELS_DIR / f"reg_{name}.joblib")
        if not feature_names:
            feature_names = get_feature_names(pipe.named_steps["prep"])
        imp = _feature_importance(pipe.named_steps["model"], feature_names)
        if imp:
            with open(MODELS_DIR / f"reg_{name}_importance.json", "w") as f:
                json.dump(imp, f, indent=2)

    best_reg = max(metrics["regression"], key=lambda k: metrics["regression"][k]["r2"])
    metrics["best_regression"] = best_reg
    best_pipe = joblib.load(MODELS_DIR / f"reg_{best_reg}.joblib")
    joblib.dump(best_pipe, MODELS_DIR / "reg_best.joblib")

    for name, estimator in _classification_models().items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", estimator)])
        pipe.fit(X_train, y_train_cls)
        pred = pipe.predict(X_test)
        metrics["classification"][name] = {
            "accuracy": float(accuracy_score(y_test_cls, pred)),
            "f1_macro": float(f1_score(y_test_cls, pred, average="macro")),
            "report": classification_report(y_test_cls, pred, output_dict=True),
        }
        joblib.dump(pipe, MODELS_DIR / f"cls_{name}.joblib")

    best_cls = max(
        metrics["classification"], key=lambda k: metrics["classification"][k]["accuracy"]
    )
    metrics["best_classification"] = best_cls

    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def main():
    metrics = train_all()
    print("Training complete.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
