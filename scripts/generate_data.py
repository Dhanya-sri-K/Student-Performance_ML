"""Generate synthetic student performance dataset for training and demo."""

import numpy as np
import pandas as pd
from pathlib import Path

RANDOM_STATE = 42
N_SAMPLES = 1000


def generate_dataset(n_samples: int = N_SAMPLES) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    n = n_samples

    study_hours = rng.uniform(0.5, 12, n)
    attendance = rng.integers(60, 100, n)
    sleep_hours = rng.uniform(4, 10, n)
    previous_score = rng.integers(40, 95, n)
    assignments_completed = rng.integers(50, 100, n)
    extracurricular = rng.integers(0, 2, n)
    parental_education = rng.choice(
        ["High School", "Some College", "Bachelor", "Master", "PhD"], n
    )
    tutoring = rng.integers(0, 2, n)
    internet_access = rng.integers(0, 2, n)
    gender = rng.choice(["Male", "Female"], n)
    lunch_type = rng.choice(["Standard", "Free/Reduced"], n)

    # Composite performance score (target)
    base = (
        0.35 * study_hours * 4
        + 0.25 * attendance
        + 0.15 * previous_score
        + 0.1 * assignments_completed * 0.5
        + 0.05 * sleep_hours * 3
        + extracurricular * 2
        + tutoring * 4
        + internet_access * 2
        + rng.normal(0, 5, n)
    )
    parental_bonus = {
        "High School": 0,
        "Some College": 2,
        "Bachelor": 4,
        "Master": 6,
        "PhD": 8,
    }
    base += np.array([parental_bonus[p] for p in parental_education])
    lunch_penalty = np.where(lunch_type == "Free/Reduced", -3, 0)
    base += lunch_penalty
    performance_score = np.clip(base, 0, 100).round(1)

    performance_category = pd.cut(
        performance_score,
        bins=[0, 50, 70, 85, 100],
        labels=["At Risk", "Average", "Good", "Excellent"],
        include_lowest=True,
    )

    return pd.DataFrame(
        {
            "student_id": [f"S{i:04d}" for i in range(1, n + 1)],
            "gender": gender,
            "parental_education": parental_education,
            "lunch_type": lunch_type,
            "study_hours": study_hours.round(1),
            "attendance_percent": attendance,
            "sleep_hours": sleep_hours.round(1),
            "previous_score": previous_score,
            "assignments_completed_percent": assignments_completed,
            "extracurricular": extracurricular,
            "tutoring": tutoring,
            "internet_access": internet_access,
            "performance_score": performance_score,
            "performance_category": performance_category.astype(str),
        }
    )


def main():
    out_dir = Path(__file__).resolve().parents[1] / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    path = out_dir / "students.csv"
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} records to {path}")


if __name__ == "__main__":
    main()
