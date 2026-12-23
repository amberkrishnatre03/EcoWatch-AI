"""EcoWatch AI — Clean Frosted-Glass Telemetry & AI Copilot."""

import base64
import os
from pathlib import Path

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from ml import CITIES

load_dotenv()
st.set_page_config(page_title="EcoWatch AI", page_icon="🌍", layout="wide", initial_sidebar_state="collapsed")

if Path("assets/bg.jpg").exists():
    b64 = base64.b64encode(Path("assets/bg.jpg").read_bytes()).decode()
    st.markdown(f"""<style>
    #MainMenu, footer, [data-testid="stSidebar"], [data-testid="collapsedControl"] {{ display: none; }}
    .block-container {{ padding-top: 1.2rem !important; }} header[data-testid="stHeader"], [data-testid="stMain"] {{ background: transparent !important; }}
    [data-testid="stAppViewContainer"] {{ background: linear-gradient(rgba(5,7,12,0.34), rgba(5,7,12,0.68)), url('data:image/jpeg;base64,{b64}') center bottom / cover fixed no-repeat !important; }}
    [data-testid="stMetric"], [data-testid="stVerticalBlockBorderWrapper"], [data-testid="stChatMessage"] {{ background: rgba(12,15,22,0.64) !important; backdrop-filter: blur(22px); border: 1px solid rgba(255,255,255,0.08) !important; border-radius: 14px !important; padding: 14px 18px !important; }}
    </style>""", unsafe_allow_html=True)

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")


@st.cache_data(ttl=600)
def call_api(method: str, path: str, payload: dict | None = None):
    url = f"{API_URL.rstrip('/')}{path}"
    r = httpx.post(url, json=payload, timeout=45.0) if method == "POST" else httpx.get(url, timeout=45.0)
    r.raise_for_status()
    return r.json()


def aqi_label(aqi: float) -> str:
    for lim, name in [(50, "GOOD"), (100, "SATISFACTORY"), (200, "MODERATE"), (300, "POOR"), (400, "VERY POOR")]:
        if aqi <= lim:
            return name
    return "SEVERE"


h1, h2, h3 = st.columns([2.5, 1.0, 0.45])
h1.title("EcoWatch AI")
city = h2.selectbox("City", list(CITIES.keys()), label_visibility="collapsed")
if h3.button("↻ Refresh"):
    st.cache_data.clear()

res = call_api("POST", "/predict", {"city": city, "include_ai": False})
metrics = call_api("GET", "/metrics")
cur, fc, hist_df = res["current"], res["forecasts"], pd.DataFrame(res["history_48h"])
status = aqi_label(cur["aqi"])

st.caption(f"Live Station: **{city} ({status})** · `{res['time']} UTC` · PM2.5: **{cur['pm2_5']} µg/m³** ({cur['pm2_5']/15:.1f}x WHO) · Wind: **{cur['wind']} m/s** · Humidity: **{cur['humidity']}%**")
st.progress(min(1.0, cur["aqi"] / 500), text=f"CPCB AQI Scale: {cur['aqi']:.0f} / 500 ({status})")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(f"Current AQI · {status}", f"{cur['aqi']:.0f}")
k2.metric("+1h Forecast", fc["1h"]["q50"], f"{fc['1h']['q50'] - cur['aqi']:+.1f}", delta_color="inverse")
k3.metric("+6h Forecast", fc["6h"]["q50"], f"{fc['6h']['q50'] - cur['aqi']:+.1f}", delta_color="inverse")
k4.metric("+24h Forecast", fc["24h"]["q50"], f"{fc['24h']['q50'] - cur['aqi']:+.1f}", delta_color="inverse")
k5.metric(f"6h Spike · CI {fc['6h']['q10']:.0f}–{fc['6h']['q90']:.0f}", f"{res['spike_prob']}%")

t1, t2, t3 = st.tabs(["Live Cockpit & 3D", "AI Health & Travel Advisor", "Model & Postgres Logs"])

with t1:
    c1, c2 = st.columns([1.3, 1])
    recent = hist_df.tail(24)
    fx = [recent["time"].iloc[-1], "+1h", "+6h", "+24h"]
    ym, yl, yh = [cur["aqi"], fc["1h"]["q50"], fc["6h"]["q50"], fc["24h"]["q50"]], [cur["aqi"], fc["1h"]["q10"], fc["6h"]["q10"], fc["24h"]["q10"]], [cur["aqi"], fc["1h"]["q90"], fc["6h"]["q90"], fc["24h"]["q90"]]
    fig_t = go.Figure([
        go.Scatter(x=recent["time"], y=recent["aqi"], name="Past 24h", line=dict(color="#94A3B8", width=2.5, shape="spline")),
        go.Scatter(x=fx + fx[::-1], y=yh + yl[::-1], fill="toself", fillcolor="rgba(56,189,248,0.16)", line=dict(color="rgba(0,0,0,0)"), name="80% Band"),
        go.Scatter(x=fx, y=ym, name="Forecast", line=dict(color="#38BDF8", width=3.5, shape="spline")),
    ]).add_hline(y=200, line_dash="dot", line_color="#F43F5E")
    fig_t.update_layout(template="plotly_dark", title="24h Observed → +24h Forecast", paper_bgcolor="rgba(12,15,22,0.56)", plot_bgcolor="rgba(0,0,0,0)", height=400, legend=dict(orientation="h", y=1.02, x=0))
    c1.plotly_chart(fig_t, use_container_width=True)

    fig_3d = px.scatter_3d(hist_df, x="wind", y="humidity", z="aqi", color="aqi", title="3D Atmospheric Cube (Wind × RH × AQI)", template="plotly_dark", height=400)
    fig_3d.update_layout(paper_bgcolor="rgba(12,15,22,0.56)", plot_bgcolor="rgba(0,0,0,0)")
    c2.plotly_chart(fig_3d, use_container_width=True)

with t2:
    persona = st.radio("Tailor AI advice for:", ["Everyone", "Asthma & Breathing", "Elderly Care", "Driver / Bike Rider", "Parent & Kids", "Fitness / Runner"], horizontal=True)
    with st.spinner(f"Personalizing intelligence for {persona}..."):
        b = call_api("POST", "/briefing", {"forecast": res, "persona": persona})

    top_l, top_r = st.columns([1.25, 1.0])
    with top_l:
        with st.container(border=True):
            st.markdown(f"#### 🩺 Medical, Airways & Lung Diet · {persona}")
            st.markdown("\n\n".join(f"- {x}" for x in b["medical_and_diet"]))
            st.caption(f"Daily PM2.5 Load: ~{cur['pm2_5']/22:.1f} cig/day · {cur['pm2_5']/15:.1f}× WHO limit · 6h Spike Risk: {res['spike_prob']}%")

    with top_r:
        history = st.session_state.setdefault("chat", {}).setdefault(city, [])
        with st.container(border=True):
            st.markdown(f"#### 💬 EcoWatch Copilot · {city}")
            q1, q2 = st.columns(2)
            quick_q = (
                "What H13 HEPA settings, indoor rules, and foods protect lungs best at this AQI?" if q1.button("🏠 Purifier & Diet?", use_container_width=True)
                else ("Give me exact fog visibility, Car AC vs two-wheeler rules right now." if q2.button("🌫️ Fog & Driving?", use_container_width=True) else None)
            )
            chat_box = st.container(height=185, border=False) if history else st.container()
            with chat_box:
                if not history and not quick_q:
                    st.info(f"Ready for **{city}** ({cur['aqi']:.0f} AQI, {cur['humidity']}% RH). Ask anything for **{persona}**.")
                for idx, (user_msg, ai_msg) in enumerate(reversed(history[-4:])):
                    st.markdown(f"<div style='background:rgba(56,189,248,0.12);border-left:3px solid #38BDF8;padding:6px 10px;border-radius:8px;margin-bottom:6px;'><b>You:</b> {user_msg}</div>", unsafe_allow_html=True)
                    st.markdown(ai_msg)
                    if idx < min(len(history), 4) - 1:
                        st.divider()
            with st.form("ask_form", clear_on_submit=True, border=False):
                i_col, b_col = st.columns([3.5, 1.0])
                typed_q = i_col.text_input("Ask", placeholder="Ask about HEPA, asthma, fog driving, kids...", label_visibility="collapsed")
                asked = b_col.form_submit_button("Send →", use_container_width=True)
            prompt_q = quick_q or (typed_q.strip() if asked and typed_q.strip() else None)
            if prompt_q:
                with st.spinner("Analyzing telemetry..."):
                    ans = httpx.post(f"{API_URL.rstrip('/')}/ask", json={"question": prompt_q, "forecast": res, "persona": persona}, timeout=45.0).json()
                history.append((prompt_q, ans["answer"]))
                st.rerun()

    c_fog, c_home, c_move = st.columns(3)
    for col, title, key in [
        (c_fog, "🌫️ Fog, Roads & Commute", "fog_and_travel"),
        (c_home, "🏠 Purifier & Home Sealing", "home_and_hepa"),
        (c_move, "🏃 Kids, Exercise & Timing", "exercise_and_routine"),
    ]:
        with col.container(border=True):
            st.markdown(f"#### {title}")
            st.markdown("\n\n".join(f"- {x}" for x in b[key]))

    sdf = pd.DataFrame(res["shap"]).sort_values("shap")
    st.plotly_chart(px.bar(sdf, x="shap", y="feature", orientation="h", title="Local TreeSHAP Drivers (+6h Forecast)", template="plotly_dark", height=280), use_container_width=True)

with t3:
    st.dataframe(pd.DataFrame(metrics["horizons"]).T, use_container_width=True)
    st.caption(f"Calibrated 6h Spike Classifier · PR-AUC: `{metrics['spike_6h']['pr_auc']}` · Brier: `{metrics['spike_6h']['brier']}`")
    live = {"aqi": cur["aqi"], "pm2_5": cur["pm2_5"], "temperature_2m": cur["temp"], "wind_speed_10m": cur["wind"]}
    st.dataframe(pd.DataFrame([{"Feature": k, "Live": round(live[k], 2), "Train Mean": round(s["mean"], 2), "Z-Shift": round(abs(live[k] - s["mean"]) / s["std"], 2)} for k, s in metrics["train_stats"].items()]), use_container_width=True)
    logs_df = pd.DataFrame(call_api("GET", "/logs?limit=15"))
    if not logs_df.empty:
        st.dataframe(logs_df, use_container_width=True)
    else:
        st.caption("No Postgres logs yet (set `DATABASE_URL` in `.env`).")
