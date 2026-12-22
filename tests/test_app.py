import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import app
from ml import build_features, compute_cpcb_aqi


def test_cpcb_aqi_and_string_error():
    assert compute_cpcb_aqi(30, 50) == 50.0
    assert compute_cpcb_aqi(250, 430) == 400.0
    with pytest.raises(ValueError, match="Expected a number for 'pm25', got str"):
        compute_cpcb_aqi("bad", 50)


def test_no_future_leakage():
    df = pd.DataFrame({
        "time": pd.date_range("2025-01-01", periods=200, freq="h"),
        "city": "Test", "lat": 28.6, "lon": 77.2, "pm2_5": 50.0, "pm10": 80.0,
        "nitrogen_dioxide": 20.0, "ozone": 30.0, "temperature_2m": 25.0,
        "relative_humidity_2m": 50.0, "wind_speed_10m": 2.0, "wind_direction_10m": 90.0,
        "surface_pressure": 1010.0, "precipitation": 0.0, "aqi": 100.0,
    })
    before = build_features(df.copy(), train=False).iloc[175]["aqi_roll_mean_24h"]
    df.loc[180:, "aqi"] = 499.0
    assert before == build_features(df.copy(), train=False).iloc[175]["aqi_roll_mean_24h"]


def test_fastapi_endpoints():
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.post("/predict", json={"city": "FakeCity"}).status_code == 400
    assert client.get("/logs?limit=abc").status_code == 422
