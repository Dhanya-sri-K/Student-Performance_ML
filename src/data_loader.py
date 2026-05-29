import pandas as pd

from src.config import DATA_PATH


def load_students(path=None) -> pd.DataFrame:
    path = path or DATA_PATH
    df = pd.read_csv(path)
    return df
