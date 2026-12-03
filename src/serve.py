import os
from functools import lru_cache

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel

PROJECT = "__PROJECT_NAME__"
# Mêmes noms de métriques dans tous les projets : un seul tableau de bord suffit.
REQUESTS = Counter("ml_predictions_total", "Predictions", ["project", "status"])
LATENCY = Histogram("ml_prediction_latency_seconds", "Latence de prediction", ["project"])

app = FastAPI(title=PROJECT)


class Request(BaseModel):
    features: list[float]


@lru_cache
def load_bundle() -> dict:
    return joblib.load(os.getenv("MODEL_PATH", "models/model.joblib"))


@app.get("/health")
def health() -> dict:
    load_bundle()
    return {"status": "ok", "project": PROJECT}


@app.post("/predict")
def predict(req: Request) -> dict:
    bundle = load_bundle()
    if len(req.features) != len(bundle["features"]):
        REQUESTS.labels(PROJECT, "error").inc()
        raise HTTPException(422, f"{len(bundle['features'])} valeurs attendues")
    with LATENCY.labels(PROJECT).time():
        row = pd.DataFrame([req.features], columns=bundle["features"])
        prediction = int(bundle["model"].predict(row)[0])
    REQUESTS.labels(PROJECT, "ok").inc()
    return {"prediction": prediction}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
