import json
import sys
from pathlib import Path
from fastapi.testclient import TestClient
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import api

@pytest.fixture()
def client(tmp_path, monkeypatch):
    registry = tmp_path / "registry"; registry.mkdir()
    monkeypatch.setattr(api, "REGISTRY_DIR", registry)
    monkeypatch.setattr(api, "CURRENT_MODEL_PATH", registry/"current_model.txt")
    monkeypatch.setattr(api, "MODELS_DIR", tmp_path/"models")
    monkeypatch.setattr(api, "LOG_PATH", tmp_path/"logs/predictions.log")
    api._cache.clear()
    return TestClient(api.app)

def test_probes_reject_uninitialized_registry(client):
    for endpoint in ["/startup", "/health", "/ready"]:
        assert client.get(endpoint).status_code == 503

def test_readiness_rejects_pointer_without_model(client):
    api.CURRENT_MODEL_PATH.write_text("missing.joblib")
    assert client.get("/startup").status_code == 200
    assert client.get("/ready").status_code == 503

def test_bad_input_is_rejected(client):
    payload = json.loads((Path(__file__).resolve().parents[1]/"examples/predict-safe.json").read_text())
    payload["num_complaints"] = -1
    assert client.post("/predict", json=payload).status_code == 422

def test_prediction_uses_promoted_threshold_and_persists_log(client, monkeypatch):
    import numpy as np
    class Model:
        def predict_proba(self, frame):
            assert frame.iloc[0]["plan_type"] == "premium"
            return np.array([[0.6, 0.4]])
    monkeypatch.setattr(api, "load_model_if_needed", lambda: ("demo.joblib", Model(), 0.35))
    payload = json.loads((Path(__file__).resolve().parents[1]/"examples/predict-safe.json").read_text())
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["prediction"] == 1
    assert response.json()["threshold"] == 0.35
    assert json.loads(api.LOG_PATH.read_text())["request_id"] == "req-safe"
