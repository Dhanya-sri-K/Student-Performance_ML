from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "students.csv"
MODELS_DIR = PROJECT_ROOT / "models"
RANDOM_STATE = 42

TARGET_REGRESSION = "performance_score"
TARGET_CLASSIFICATION = "performance_category"

NUMERIC_FEATURES = [
    "study_hours",
    "attendance_percent",
    "sleep_hours",
    "previous_score",
    "assignments_completed_percent",
    "extracurricular",
    "tutoring",
    "internet_access",
]

CATEGORICAL_FEATURES = ["gender", "parental_education", "lunch_type"]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

MODEL_NAMES = ["linear_regression", "random_forest", "gradient_boosting"]
