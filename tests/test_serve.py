import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

from src import serve


def test_api(tmp_path, monkeypatch):
    X = pd.DataFrame(np.zeros((4, 2)), columns=["a", "b"])
    model = DummyClassifier().fit(X, [0, 1, 1, 1])
    path = tmp_path / "model.joblib"
    joblib.dump({"model": model, "features": ["a", "b"]}, path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    serve.load_bundle.cache_clear()

    client = TestClient(serve.app)
    assert client.get("/health").status_code == 200
    assert client.post("/predict", json={"features": [0, 0]}).json() == {"prediction": 1}
    assert client.post("/predict", json={"features": [0]}).status_code == 422
    assert "ml_predictions_total" in client.get("/metrics").text
    serve.load_bundle.cache_clear()
