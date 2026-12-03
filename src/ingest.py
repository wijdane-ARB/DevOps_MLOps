"""Données d'exemple. Remplacez cette étape par vos données suivies avec `dvc add`."""
from pathlib import Path

import pandas as pd
from sklearn.datasets import make_classification

from src.config import load_params


def main() -> None:
    p = load_params()
    X, y = make_classification(
        n_samples=p["data"]["n_samples"],
        n_features=p["data"]["n_features"],
        n_informative=6,
        class_sep=1.5,
        random_state=p["seed"],
    )
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    df["target"] = y
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    df.to_csv("data/raw/dataset.csv", index=False)


if __name__ == "__main__":
    main()
