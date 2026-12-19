"""API churn : modèle promu sur PVC, probes et logs JSON partagés."""
from __future__ import annotations
import json
import logging
import os
import socket
import threading
import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REGISTRY_DIR = ROOT / "registry"
CURRENT_MODEL_PATH = REGISTRY_DIR / "current_model.txt"
LOG_PATH = ROOT / "logs/predictions.log"
MODEL_NAME = os.getenv("MODEL_NAME", "churn_model_v1")
LOG_LEVEL = os.getenv("LOG_LEVEL", "info").upper()
logging.basicConfig(level=getattr(logging, LOG_LEVEL, logging.INFO))
logger = logging.getLogger("churn-api")
app = FastAPI(title="Churn API — Kubernetes", version="v1")
_cache: dict[str, Any] = {}
_lock = threading.RLock()

class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    tenure_months: int = Field(ge=0, le=200)
    num_complaints: int = Field(ge=0, le=50)
    avg_session_minutes: float = Field(ge=0, le=500)
    plan_type: str = Field(min_length=1, max_length=30)
    region: str = Field(min_length=1, max_length=10)
    request_id: str | None = Field(default=None, max_length=100)

def get_current_model_name() -> str:
    name = CURRENT_MODEL_PATH.read_text(encoding="utf-8").strip()
    if not name or Path(name).name != name or not name.endswith(".joblib"):
        raise ValueError("Aucun nom de modèle valide dans current_model.txt.")
    return name

def load_model_if_needed():
    with _lock:
        name = get_current_model_name()
        if _cache.get("name") != name:
            metadata = json.loads((REGISTRY_DIR/"current_model.json").read_text(encoding="utf-8"))
            if metadata["model_file"] != name or not metadata["passed_gate"]:
                raise ValueError("Modèle non promu ou métadonnées incohérentes.")
            if metadata["sklearn_version"] != sklearn.__version__:
                raise ValueError("Version scikit-learn incompatible : réentraîner le modèle.")
            model = joblib.load(MODELS_DIR/name)
            threshold = float(metadata["threshold"])
            if not 0 <= threshold <= 1:
                raise ValueError("Seuil du modèle invalide.")
            _cache.update(name=name, model=model, threshold=threshold)
        return name, _cache["model"], _cache["threshold"]

@app.get("/startup")
def startup() -> dict[str, Any]:
    if not REGISTRY_DIR.is_dir() or not CURRENT_MODEL_PATH.is_file():
        raise HTTPException(503, "Registry non initialisé : exécuter le Job churn-train.")
    try:
        return {"status": "ok", "current_model": get_current_model_name()}
    except (OSError, ValueError) as exc:
        raise HTTPException(503, str(exc)) from exc

@app.get("/health")
def health() -> dict[str, Any]:
    try:
        return {"status": "ok", "current_model": get_current_model_name(), "model_name": MODEL_NAME}
    except (OSError, ValueError) as exc:
        # Un code HTTP 503 est nécessaire pour signaler l'échec à Kubernetes.
        raise HTTPException(503, str(exc)) from exc

@app.get("/ready")
def ready() -> dict[str, Any]:
    try:
        name, _, _ = load_model_if_needed()
        return {"status": "ready", "current_model": name}
    except Exception as exc:
        raise HTTPException(503, str(exc)) from exc

def log_prediction(payload):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Une écriture O_APPEND par ligne ; verrou POSIX entre les réplicas Linux.
    with LOG_PATH.open("a", encoding="utf-8") as stream:
        if os.name == "posix":
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False)+"\n")
        stream.flush()
        if os.name == "posix":
            fcntl.flock(stream, fcntl.LOCK_UN)

@app.post("/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    try:
        name, model, threshold = load_model_if_needed()
    except Exception as exc:
        raise HTTPException(503, str(exc)) from exc
    features = req.model_dump(exclude={"request_id"})
    features["plan_type"] = features["plan_type"].strip().lower()
    features["region"] = features["region"].strip().upper()
    start = time.perf_counter()
    probability = float(model.predict_proba(pd.DataFrame([features]))[0, 1])
    result = {
        "request_id": req.request_id, "model_version": name,
        "prediction": int(probability >= threshold),
        "probability": round(probability, 6), "threshold": threshold,
        "latency_ms": round((time.perf_counter()-start)*1000, 3),
        "features": features, "ts": int(time.time()), "pod": socket.gethostname(),
    }
    log_prediction(result)
    logger.info("prediction request_id=%s model=%s", req.request_id, name)
    return result
