from __future__ import annotations
import sys
from pathlib import Path
from typing import List
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.evaluate import ContinuousPCADetector

app = FastAPI(
    title="F1 Telemetry Anomaly Detector API",
    version="1.0.0",
    description="Continuous PCA (SPE + Hotelling T²) anomaly scoring for 500-point distance-aligned F1 laps.",
)

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
app.mount("/static", StaticFiles(directory="app/static"), name="static")

@app.get("/", include_in_schema=False)
def serve_home():
    return FileResponse("app/static/index.html")


app = FastAPI(
    title="F1 Telemetry Anomaly Detector API",
    version="1.0.0",
    description="Continuous PCA (SPE + Hotelling T²) anomaly scoring for 500-point distance-aligned F1 laps.",
)

MODEL_PATH = Path("models/f1_pca_prod.joblib")
detector = None

@app.on_event("startup")
def load_model():
    global detector
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model artifact not found at {MODEL_PATH}")

    # Tell pickle where to find __main__.ContinuousPCADetector
    setattr(sys.modules["__main__"], "ContinuousPCADetector", ContinuousPCADetector)

    bundle = joblib.load(MODEL_PATH)
    detector = bundle["detector"] if isinstance(bundle, dict) and "detector" in bundle else bundle


class LapTelemetryRequest(BaseModel):
    compound: str = Field(default="HARD", description="Tire compound (e.g. SOFT, MEDIUM, HARD)")
    speed: List[float] = Field(..., description="500-point Speed array (km/h)")
    throttle: List[float] = Field(..., description="500-point Throttle array (0-100)")
    rpm: List[float] = Field(..., description="500-point RPM array")
    long_accel: List[float] = Field(..., description="500-point Longitudinal Acceleration array (m/s²)")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": detector is not None}


@app.post("/score")
def score_lap(payload: LapTelemetryRequest):
    if detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    n = len(payload.speed)
    if not (len(payload.throttle) == len(payload.rpm) == len(payload.long_accel) == n):
        raise HTTPException(status_code=400, detail="All telemetry channels must have equal length.")

    X = np.column_stack([payload.speed, payload.throttle, payload.rpm, payload.long_accel])[None, :, :]
    group_col = getattr(detector.scaler, "group_col", "compound")
    meta = pd.DataFrame([{group_col: payload.compound.upper()}])

    try:
        scores = detector.score(X, meta)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Scoring failed: {exc}")

    alarm = np.asarray(scores["alarm"][0], dtype=bool)
    combined = np.asarray(scores["combined"][0], dtype=float)
    return {
        "compound": payload.compound.upper(),
        "n_points": n,
        "alarm_rate": round(float(np.mean(alarm)), 4),
        "peak_combined_score": round(float(np.max(combined)), 4),
        "is_anomalous_lap": bool(np.mean(alarm) > 0.05),
    }