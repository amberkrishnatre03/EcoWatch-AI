"""LangChain + Gemini persona-aware atmospheric, medical, travel & home advisor."""

import json
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

PERSONAS = {
    "Everyone": "Acute PM2.5 protection, indoor sealing, anti-inflammatory diet/warm fluids vs irritants, and fog travel.",
    "Asthma & Breathing": "Bronchospasm triggers under high RH%+PM2.5, inhaler + SpO2 (<94%) readiness, zero smoke/menthol/cold drinks, saline rinse.",
    "Elderly Care": "Adults 60+: fine PM2.5 BP/cardiac load, warm hydration, zero morning walks, room sealing, and dizziness/breathlessness alerts.",
    "Driver / Bike Rider": "Smog-fog glare, slick-road braking, low-beams, Car AC Recirculate (never crack windows at 300+ AQI) vs bike N95 + clear visor.",
    "Parent & Kids": "Higher breathing rate per kg at exhaust height, cancel playgrounds/outdoor sports, warm Vitamin-C snacks, bedroom HEPA.",
    "Fitness / Runner": "8-12x mouth-breathing dose & HR drift, indoor mobility/strength swap, wait until AQI < 200 to run outdoors.",
}
KEYS = ("medical_and_diet", "fog_and_travel", "home_and_hepa", "exercise_and_routine")


def _context(res: dict) -> str:
    c, f1, f6, f24 = res["current"], res["forecasts"]["1h"], res["forecasts"]["6h"], res["forecasts"]["24h"]
    return (
        f"City={res['city']}, CPCB_AQI={c['aqi']} ({round(c['pm2_5']/15, 1)}x WHO), "
        f"PM2.5={c['pm2_5']} ug/m3 (~{round(c['pm2_5']/22, 1)} cig/day), PM10={c['pm10']}, "
        f"Fine_Share={round(c['pm_ratio']*100)}%, NO2={c['no2']}, Temp={c['temp']}C, RH={c['humidity']}%, "
        f"Wind={c['wind']} m/s, Forecasts_AQI=+1h:{f1['q50']} | +6h:{f6['q50']}(CI {f6['q10']}-{f6['q90']}) | +24h:{f24['q50']}"
    )


def _ask_gemini(prompt: str, max_tokens: int = 1800) -> str | None:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        return None
    for model_name in ["gemini-flash-lite-latest", "gemini-flash-latest", "gemini-3-flash-preview"]:
        try:
            llm = ChatGoogleGenerativeAI(
                model=model_name, google_api_key=key, temperature=0.35, max_output_tokens=max_tokens, max_retries=0, timeout=22
            )
            raw = llm.invoke(prompt).content
            return (raw if isinstance(raw, str) else "".join(p.get("text", "") for p in raw if isinstance(p, dict))).strip()
        except Exception as err:
            print(f"[EcoWatch AI] {model_name} failed: {err}")
    return None


def generate_briefing(res: dict, persona: str = "Everyone") -> dict:
    c, f6, f24 = res["current"], res["forecasts"]["6h"], res["forecasts"]["24h"]
    rule = "SEVERE (AQI>=300): strictly warn AGAINST opening windows or outdoor exposure—even +24h is hazardous if >250." if max(c["aqi"], f24["q50"]) >= 300 else "Highlight the cleanest 2h window if forecast dips <200."
    prompt = (
        f"You are EcoWatch AI advising **{persona}** ({PERSONAS.get(persona, PERSONAS['Everyone'])}).\n"
        f"DATA: {_context(res)}\n{rule}\n"
        "Return ONLY valid JSON with keys `medical_and_diet`, `fog_and_travel`, `home_and_hepa`, `exercise_and_routine`. "
        "Each key maps to a list of 3 concise bullets formatted as '**Topic:** science-backed advice tailored to this persona': "
        "(1) airway/heart impact, warm turmeric/Vitamin-C/omega-3 diet vs smoking/cold-drink triggers, and ER signs; "
        "(2) fog visibility/braking, low-beams, Car AC Recirculate vs bike N95+visor; "
        "(3) H13 HEPA High/Turbo, off bathroom exhausts, frying/agarbatti (>600 ug/m3) + wet-mop, honest window verdict; "
        "(4) 8-12x exertion dose, indoor swap + saline wash, +1h/+6h/+24h plan."
    )
    if raw := _ask_gemini(prompt):
        clean = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            data = json.loads(clean[clean.find("{"):clean.rfind("}") + 1])
            if all(k in data and isinstance(data[k], list) for k in KEYS):
                return data
        except Exception as err:
            print(f"[EcoWatch AI] JSON parse failed: {err}")

    vent = f"Keep all windows shut—even +24h stays hazardous at {f24['q50']} AQI." if max(c["aqi"], f24["q50"]) >= 250 else f"Air briefly near {f24['q50']} AQI."
    return {
        "medical_and_diet": [f"**Acute Load ({c['aqi']:.0f} AQI):** {c['pm2_5']} µg/m³ PM2.5 inflames airways fast; keep inhalers close.", "**Diet & Care:** Warm ginger-tulsi water, Vitamin-C/omega-3 foods, saline rinse; avoid smoking, icy drinks, fried foods.", "**ER Signs:** Seek urgent help for chest tightness, wheezing, or SpO₂ <92%."],
        "fog_and_travel": [f"**Smog-Fog ({c['humidity']}% RH):** Cuts visibility & slicks roads—cancel non-essential trips, use low-beams, triple braking gap.", "**Car AC:** Keep **Recirculate ON** in traffic and check cabin HEPA filters.", "**Two-Wheelers:** Avoid riding if possible; otherwise wear a tight-seal N95 + clear anti-fog visor."],
        "home_and_hepa": ["**HEPA Sealing:** Run H13 HEPA on High/Turbo, block door gaps, switch OFF bathroom exhausts pulling hall smog in.", "**Indoor Spikes:** Frying/agarbatti/dry-broom spikes PM2.5 >600 µg/m³—use kitchen chimney + wet-mopping.", f"**Ventilation:** {vent}"],
        "exercise_and_routine": [f"**8–12× Dose:** Cardio bypasses nasal filters—stay indoors for {persona}.", "**Indoor Swap & Reset:** Do light indoor mobility; rinse eyes/nose with saline on re-entry.", f"**24h Outlook:** {c['aqi']:.0f} → {f6['q50']} (+6h) → {f24['q50']} (+24h); wait until AQI <200 to train outdoors."],
    }


def answer_question(question: str, res: dict, persona: str = "Everyone") -> str:
    prompt = f"You are EcoWatch AI advising **{persona}** ({PERSONAS.get(persona, '')}). Give a sharp 3-4 sentence answer grounded ONLY in:\n{_context(res)}\n\nQuestion: {question}"
    return _ask_gemini(prompt, max_tokens=700) or f"{res['city']} is at {res['current']['aqi']} AQI ({res['current']['pm2_5']} µg/m³ PM2.5); keep windows shut, H13 HEPA on High, and wear a sealed N95 outside."
