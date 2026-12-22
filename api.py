import time
"""FastAPI server: async Open-Meteo fetch, LightGBM + TreeSHAP, Postgres & Gemini."""

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

import httpx
import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from pydantic import BaseModel

from ai import answer_question, generate_briefing
from db import get_logs, log_forecast
from ml import AQ_VARS, CITIES, FEATURES, HORIZONS, WEATHER_VARS, build_features, compute_cpcb_aqi

load_dotenv()
app = FastAPI(title="EcoWatch AI API", version="2.0")
_MODELS = {}


class PredictRequest(BaseModel):
    city: str = "New Delhi"
    include_ai: bool = True


class BriefingRequest(BaseModel):
    forecast: dict
    persona: str = "Everyone"


class AskRequest(BaseModel):
    question: str
    forecast: dict
    persona: str = "Everyone"


def load_models() -> dict:
    if not Path("models/metrics.json").exists():
        raise FileNotFoundError("Models missing. Run 'python ml.py' first.")
    if not _MODELS:
        for h in HORIZONS:
            for q in ["q10", "q50", "q90"]:
                _MODELS[f"{h}h_{q}"] = joblib.load(f"models/lgbm_{h}h_{q}.pkl")
        _MODELS["spike"] = joblib.load("models/spike_6h.pkl")
    return _MODELS


_CACHE: dict[str, tuple[float, dict]] = {}


@app.get("/health")
def health():
    return {"status": "ok", "models_ready": Path("models/metrics.json").exists()}


@app.post("/predict")
async def predict_post(req: PredictRequest, bg: BackgroundTasks):
    if req.city not in CITIES:
        raise HTTPException(status_code=400, detail=f"Invalid city '{req.city}'.")
    models = load_models()
    cached = _CACHE.get(req.city)
    if cached and (time.time() - cached[0]) < 600:
        out = dict(cached[1])
        if req.include_ai:
            out["briefing"] = generate_briefing(out)
        return out

    lat, lon = CITIES[req.city]
    try:
        async with httpx.AsyncClient(timeout=15.0, headers={"User-Agent": "EcoWatchAI/1.0"}) as c:
            w, aq = await asyncio.gather(
                c.get("https://api.open-meteo.com/v1/forecast", params={"latitude": lat, "longitude": lon, "past_days": 8, "forecast_days": 1, "hourly": WEATHER_VARS, "timezone": "UTC"}),
                c.get("https://air-quality-api.open-meteo.com/v1/air-quality", params={"latitude": lat, "longitude": lon, "past_days": 8, "forecast_days": 1, "hourly": AQ_VARS, "timezone": "UTC"}),
            )
            w.raise_for_status()
            aq.raise_for_status()
        df = pd.merge(pd.DataFrame(w.json()["hourly"]), pd.DataFrame(aq.json()["hourly"]), on="time")
        df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_localize(None)
        df = df[(df["time"] <= datetime.now(timezone.utc).replace(tzinfo=None)) & df["pm2_5"].notna()].copy()
        df["city"], df["lat"], df["lon"] = req.city, lat, lon
        df["aqi"] = compute_cpcb_aqi(df["pm2_5"].values, df["pm10"].values)
        assert not df.empty, "Empty live dataframe from Open-Meteo"
    except Exception as err:
        print(f"[Open-Meteo fallback for {req.city}]: {err}")
        if cached:
            out = dict(cached[1])
            if req.include_ai:
                out["briefing"] = generate_briefing(out)
            return out
        fb_path = Path("models/fallback_recent.parquet")
        if not fb_path.exists():
            raise HTTPException(status_code=503, detail=f"Live telemetry unavailable: {err}")
        fb = pd.read_parquet(fb_path)
        df = fb[fb["city"] == req.city].copy()

    feat = build_features(df, train=False)
    latest, X = feat.iloc[[-1]], feat.iloc[[-1]][FEATURES]
    forecasts = {f"{h}h": {q: round(float(np.clip(models[f"{h}h_{q}"].predict(X)[0], 0, 500)), 1) for q in ["q10", "q50", "q90"]} for h in HORIZONS}
    sv = models["6h_q50"].predict(X, pred_contrib=True)[0][:-1]
    top = np.argsort(np.abs(sv))[::-1][:6]

    res = {
        "city": req.city,
        "time": str(latest["time"].iloc[0]),
        "current": {
            "aqi": round(float(latest["aqi"].iloc[0]), 1), "pm2_5": round(float(latest["pm2_5"].iloc[0]), 1),
            "pm10": round(float(latest["pm10"].iloc[0]), 1), "no2": round(float(latest["nitrogen_dioxide"].iloc[0]), 1),
            "o3": round(float(latest["ozone"].iloc[0]), 1), "pm_ratio": round(float(latest["pm_ratio"].iloc[0]), 2),
            "temp": round(float(latest["temperature_2m"].iloc[0]), 1), "humidity": round(float(latest["relative_humidity_2m"].iloc[0]), 1),
            "wind": round(float(latest["wind_speed_10m"].iloc[0]), 1),
        },
        "forecasts": forecasts,
        "spike_prob": round(float(models["spike"].predict_proba(X)[0, 1]) * 100, 1),
        "shap": [{"feature": FEATURES[i], "value": round(float(X.iloc[0, i]), 2), "shap": round(float(sv[i]), 2)} for i in top],
        "history_48h": [{"time": r["time"].strftime("%m-%d %H:%M"), "aqi": round(float(r["aqi"]), 1), "humidity": round(float(r["relative_humidity_2m"]), 1), "wind": round(float(r["wind_speed_10m"]), 1)} for _, r in feat.tail(48).iterrows()],
    }
    _CACHE[req.city] = (time.time(), dict(res))
    if req.include_ai:
        res["briefing"] = generate_briefing(res)
    bg.add_task(log_forecast, res)
    return res


@app.post("/briefing")
def briefing(req: BriefingRequest):
    return generate_briefing(req.forecast, req.persona)


@app.post("/ask")
def ask(req: AskRequest):
    return {"answer": answer_question(req.question, req.forecast, req.persona)}


@app.get("/metrics")
def metrics():
    return json.loads(Path("models/metrics.json").read_text())


@app.get("/logs")
def logs(limit: int = Query(15, ge=1, le=100)):
    return get_logs(limit)
