from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import load_params


def main() -> None:
    p = load_params()
    df = pd.read_csv("data/raw/dataset.csv").dropna()
    train, test = train_test_split(
        df,
        test_size=p["data"]["test_size"],
        random_state=p["seed"],
        stratify=df["target"],
    )
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    train.to_csv("data/processed/train.csv", index=False)
    test.to_csv("data/processed/test.csv", index=False)


if __name__ == "__main__":
    main()
