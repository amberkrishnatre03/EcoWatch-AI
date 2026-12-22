# EcoWatch AI — Atmospheric Forecasting, Explainability & Copilot

Production air-quality intelligence platform covering **20 Indian cities** with chronological quantile forecasting, built-in TreeSHAP explainability, Neon PostgreSQL audit logging, and a persona-aware LangChain Gemini health & travel copilot.

## Architecture
- `ml.py` — Fetches 2 years of hourly Open-Meteo pollutant + meteorological data (`348,480` rows), engineers strictly causal lag/rolling features, and trains LightGBM quantile models (`q10`, `q50`, `q90`) + calibrated 6h severe-spike classifier (`AQI > 200`).
- `api.py` — FastAPI backend (`/health`, `/predict`, `/briefing`, `/ask`, `/metrics`, `/logs`) computing CPCB AQI, live LightGBM TreeSHAP (`pred_contrib=True`), and background PostgreSQL logging.
- `ai.py` — LangChain + Gemini (`ChatGoogleGenerativeAI`) structured health, fog-driving, HEPA sealing, and diet advisor tailored across 6 personas, plus grounded Q&A copilot.
- `db.py` — Neon PostgreSQL audit log writer/reader (`psycopg` v3).
- `app.py` — Frosted-glass Streamlit cockpit with 24h→+24h quantile trajectories, 3D atmospheric state cube, TreeSHAP feature drivers, and AI Copilot.

## Chronological Holdout Benchmarks
| Horizon | Persistence RMSE | Ridge RMSE | LightGBM RMSE | LightGBM MAE | Gain vs Persistence | 80% Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **+1h** | 19.91 | 17.87 | **16.64** | 6.53 | +16.43% | 0.779 |
| **+6h** | 61.12 | 47.06 | **42.02** | 23.32 | +31.25% | 0.760 |
| **+24h** | 59.93 | 54.54 | **53.94** | 31.61 | +10.00% | 0.753 |

- **6h Severe-Spike Classifier (`AQI > 200`)**: `PR-AUC = 0.866` | `Brier = 0.043`

## Quick Start

### 1. Configure `.env`
    GEMINI_API_KEY=your_key_here
    DATABASE_URL=your_neon_postgres_url_optional
    API_URL=http://127.0.0.1:8000

### 2. Run Locally
    python -m venv venv && source venv/bin/activate
    pip install -r requirements.txt
    pytest -v
    uvicorn api:app --reload --port 8000
    streamlit run app.py

### 3. Run with Docker Compose
    docker compose up --build
