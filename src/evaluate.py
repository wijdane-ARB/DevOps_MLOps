"""Produit reports/metrics.json : le contrat lu par le contrôle qualité central."""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def main() -> None:
    bundle = joblib.load("models/model.joblib")
    model, features = bundle["model"], bundle["features"]
    df = pd.read_csv("data/processed/test.csv")
    X, y = df[features], df["target"]
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]

    latencies = []
    for i in range(min(100, len(X))):
        row = X.iloc[[i]]
        start = time.perf_counter()
        model.predict(row)
        latencies.append((time.perf_counter() - start) * 1000)

    metrics = {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "f1": round(float(f1_score(y, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y, proba)), 4),
        "latency_p95_ms": round(float(np.percentile(latencies, 95)), 2),
    }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(metrics)


if __name__ == "__main__":
    main()
