from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.config import load_params


def main() -> None:
    p = load_params()
    df = pd.read_csv("data/processed/train.csv")
    X, y = df.drop(columns="target"), df["target"]
    model = RandomForestClassifier(random_state=p["seed"], **p["model"]).fit(X, y)
    Path("models").mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": list(X.columns)}, "models/model.joblib")


if __name__ == "__main__":
    main()
