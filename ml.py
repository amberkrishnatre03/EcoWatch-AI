"""Offline ML pipeline: Open-Meteo history, CPCB AQI, past-only features, and LightGBM."""

import json
import time
from datetime import date, timedelta
from pathlib import Path

import httpx
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error, root_mean_squared_error

CITIES = {
    "New Delhi": (28.6139, 77.2090),
    "Mumbai": (19.0760, 72.8777),
    "Bangalore": (12.9716, 77.5946),
    "Chennai": (13.0827, 80.2707),
    "Hyderabad": (17.3850, 78.4867),
    "Kolkata": (22.5726, 88.3639),
    "Pune": (18.5204, 73.8567),
    "Jaipur": (26.9124, 75.7873),
    "Lucknow": (26.8467, 80.9462),
    "Patna": (25.5941, 85.1376),
}

WEATHER_VARS = "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,surface_pressure,precipitation"
AQ_VARS = "pm2_5,pm10,nitrogen_dioxide,ozone"
HORIZONS = [1, 6, 24]
FEATURES = [
    "aqi", "pm2_5", "pm10", "nitrogen_dioxide", "ozone",
    "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
    "surface_pressure", "precipitation", "lat", "lon",
    "aqi_lag_1h", "aqi_lag_3h", "aqi_lag_6h", "aqi_lag_24h", "aqi_lag_168h",
    "aqi_roll_mean_6h", "aqi_roll_mean_24h", "aqi_roll_std_24h", "aqi_delta_3h",
    "pm_ratio", "wind_u", "wind_v", "hour_sin", "hour_cos", "month_sin", "month_cos",
]


def compute_cpcb_aqi(pm25, pm10):
    if np.ndim(pm25) == 0 and np.ndim(pm10) == 0:
        for val, name in [(pm25, "pm25"), (pm10, "pm10")]:
            if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
                raise ValueError(f"Expected a number for '{name}', got {type(val).__name__}.")

    s25 = np.interp(np.clip(np.asarray(pm25, float), 0, 500), [0, 30, 60, 90, 120, 250, 500], [0, 50, 100, 200, 300, 400, 500])
    s10 = np.interp(np.clip(np.asarray(pm10, float), 0, 800), [0, 50, 100, 250, 350, 430, 800], [0, 50, 100, 200, 300, 400, 500])
    res = np.round(np.fmax(s25, s10), 2)
    return float(res) if np.ndim(res) == 0 else res


def build_features(df: pd.DataFrame, train: bool = True) -> pd.DataFrame:
    df = df.sort_values(["city", "time"]).copy()
    g = df.groupby("city", group_keys=False)

    for lag in [1, 3, 6, 24, 168]:
        df[f"aqi_lag_{lag}h"] = g["aqi"].shift(lag)

    df["aqi_roll_mean_6h"] = g["aqi"].transform(lambda s: s.rolling(6, min_periods=1).mean())
    df["aqi_roll_mean_24h"] = g["aqi"].transform(lambda s: s.rolling(24, min_periods=1).mean())
    df["aqi_roll_std_24h"] = g["aqi"].transform(lambda s: s.rolling(24, min_periods=1).std()).fillna(0.0)
    df["aqi_delta_3h"] = df["aqi"] - df["aqi_lag_3h"]
    df["pm_ratio"] = df["pm2_5"] / (df["pm10"] + 1.0)

    rad = np.deg2rad(df["wind_direction_10m"].fillna(0.0))
    df["wind_u"] = df["wind_speed_10m"] * np.cos(rad)
    df["wind_v"] = df["wind_speed_10m"] * np.sin(rad)
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * df["time"].dt.hour / 24), np.cos(2 * np.pi * df["time"].dt.hour / 24)
    df["month_sin"], df["month_cos"] = np.sin(2 * np.pi * df["time"].dt.month / 12), np.cos(2 * np.pi * df["time"].dt.month / 12)

    if train:
        for h in HORIZONS:
            df[f"target_{h}h"] = g["aqi"].shift(-h)
        df["target_spike_6h"] = (df["target_6h"] > 200).astype(int)
        df = df.dropna(subset=FEATURES + [f"target_{h}h" for h in HORIZONS])
    return df.reset_index(drop=True)


def run_pipeline(days: int = 730) -> None:
    Path("data").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    path = Path("data/aqi.parquet")

    if not path.exists():
        start, end, frames = (date.today() - timedelta(days=days)).isoformat(), (date.today() - timedelta(days=5)).isoformat(), []
        with httpx.Client(timeout=45.0) as client:
            for city, (lat, lon) in CITIES.items():
                w = client.get("https://archive-api.open-meteo.com/v1/archive", params={"latitude": lat, "longitude": lon, "start_date": start, "end_date": end, "hourly": WEATHER_VARS, "timezone": "UTC"}).json()["hourly"]
                aq = client.get("https://air-quality-api.open-meteo.com/v1/air-quality", params={"latitude": lat, "longitude": lon, "start_date": start, "end_date": end, "hourly": AQ_VARS, "timezone": "UTC"}).json()["hourly"]
                d = pd.merge(pd.DataFrame(w), pd.DataFrame(aq), on="time")
                d["time"], d["city"], d["lat"], d["lon"] = pd.to_datetime(d["time"]), city, lat, lon
                d["aqi"] = compute_cpcb_aqi(d["pm2_5"].values, d["pm10"].values)
                frames.append(d)
                time.sleep(0.2)
        pd.concat(frames, ignore_index=True).dropna(subset=["aqi", "temperature_2m", "wind_speed_10m"]).to_parquet(path, index=False)

    df = build_features(pd.read_parquet(path), train=True)
    t1, t2 = df["time"].quantile(0.70), df["time"].quantile(0.80)
    tr, cal, te = df[df["time"] < t1], df[(df["time"] >= t1) & (df["time"] < t2)], df[df["time"] >= t2]
    X_tr, X_cal, X_te = tr[FEATURES], cal[FEATURES], te[FEATURES]

    metrics = {"horizons": {}, "train_stats": {c: {"mean": float(X_tr[c].mean()), "std": float(X_tr[c].std() + 1e-6)} for c in ["aqi", "pm2_5", "temperature_2m", "wind_speed_10m"]}}
    for h in HORIZONS:
        y_tr, y_te = tr[f"target_{h}h"], te[f"target_{h}h"]
        pers = float(root_mean_squared_error(y_te, X_te["aqi"]))
        preds = {}
        for q, alpha in [("q10", 0.1), ("q50", 0.5), ("q90", 0.9)]:
            m = LGBMRegressor(objective="quantile", alpha=alpha, n_estimators=250, learning_rate=0.06, n_jobs=-1, random_state=42, verbose=-1).fit(X_tr, y_tr)
            preds[q] = np.clip(m.predict(X_te), 0, 500)
            joblib.dump(m, f"models/lgbm_{h}h_{q}.pkl")
        lgb = float(root_mean_squared_error(y_te, preds["q50"]))
        metrics["horizons"][f"{h}h"] = {"Persistence RMSE": round(pers, 2), "LightGBM RMSE": round(lgb, 2), "LightGBM MAE": round(float(mean_absolute_error(y_te, preds["q50"])), 2), "% Gain": round((pers - lgb) / pers * 100, 2), "80% Coverage": round(float(np.mean((y_te >= preds["q10"]) & (y_te <= preds["q90"]))), 3)}

    clf = LGBMClassifier(n_estimators=200, learning_rate=0.05, class_weight="balanced", n_jobs=-1, random_state=42, verbose=-1).fit(X_tr, tr["target_spike_6h"])
    cal_clf = CalibratedClassifierCV(clf, method="isotonic", cv="prefit").fit(X_cal, cal["target_spike_6h"]) if cal["target_spike_6h"].nunique() == 2 else clf
    joblib.dump(cal_clf, "models/spike_6h.pkl")
    probs = cal_clf.predict_proba(X_te)[:, 1]
    metrics["spike_6h"] = {"pr_auc": round(float(average_precision_score(te["target_spike_6h"], probs)), 3), "brier": round(float(brier_score_loss(te["target_spike_6h"], probs)), 4)}
    Path("models/metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    run_pipeline()
