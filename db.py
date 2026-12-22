"""Neon PostgreSQL logging & reads using psycopg."""

import os
import psycopg


def log_forecast(res: dict) -> None:
    url = os.getenv("DATABASE_URL")
    if not url:
        return
    try:
        with psycopg.connect(url) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS forecast_logs (id SERIAL PRIMARY KEY, city TEXT, issued_at TEXT, current_aqi REAL, pred_1h REAL, pred_6h REAL, pred_24h REAL, spike_prob REAL)")
            conn.execute(
                "INSERT INTO forecast_logs (city, issued_at, current_aqi, pred_1h, pred_6h, pred_24h, spike_prob) VALUES (%s,%s,%s,%s,%s,%s,%s)",
                (res["city"], res["time"], res["current"]["aqi"], res["forecasts"]["1h"]["q50"], res["forecasts"]["6h"]["q50"], res["forecasts"]["24h"]["q50"], res["spike_prob"]),
            )
    except Exception as err:
        print(f"Postgres log skipped: {err}")


def get_logs(limit: int = 15) -> list[dict]:
    url = os.getenv("DATABASE_URL")
    if not url:
        return []
    cols = ["city", "issued_at", "current_aqi", "pred_1h", "pred_6h", "pred_24h", "spike_prob"]
    try:
        with psycopg.connect(url) as conn:
            rows = conn.execute(f"SELECT {', '.join(cols)} FROM forecast_logs ORDER BY id DESC LIMIT %s", (limit,)).fetchall()
        return [dict(zip(cols, row)) for row in rows]
    except Exception as err:
        print(f"Postgres read skipped: {err}")
        return []
