"""
Phase 5A Checkpoints 3 & 6: Live Current Weather & 7-Day Short-Term Forecast
with Bounded Caching, Freshness Validation, and No-DB-Lock Guarantees.
"""
from __future__ import annotations

import json
import time
import urllib.request
from datetime import date, datetime, timezone
from typing import Any, Callable

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
CURRENT_VARS = "temperature_2m,relative_humidity_2m,precipitation,rain,wind_speed_10m,wind_gusts_10m,surface_pressure,shortwave_radiation"
DAILY_VARS = "temperature_2m_min,temperature_2m_max,precipitation_sum,precipitation_probability_max,et0_fao_evapotranspiration,wind_speed_10m_max,wind_gusts_10m_max,shortwave_radiation_sum"

# In-memory TTL cache (never holds SQLite locks during HTTP requests)
_MEM_CACHE: dict[tuple[float, float], tuple[float, dict[str, Any]]] = {}
CACHE_TTL_SECONDS = 1800


def _default_fetch(url: str, timeout: float = 10.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "AgroNexus-AI-Research/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def clear_weather_cache() -> None:
    _MEM_CACHE.clear()


def fetch_live_and_short_term_weather(
    *,
    latitude: float,
    longitude: float,
    decision_date: date,
    today_date: date | None = None,
    fetch_fn: Callable[[str], dict[str, Any]] | None = None,
    ttl_seconds: int = CACHE_TTL_SECONDS,
) -> dict[str, Any]:
    """
    Retrieve current weather and 7-day forecast ONLY when decision_date >= today_date.
    For historical decision_date < today_date, returns unavailable_historical_replay
    to strictly prevent temporal leakage.
    """
    ref_today = today_date or date.today()
    now_iso = datetime.now(timezone.utc).isoformat()

    if decision_date < ref_today:
        return {
            "status": "unavailable_historical_replay",
            "weather_source": "none_historical_cutoff",
            "observation_timestamp": None,
            "retrieval_timestamp": now_iso,
            "forecast_issue_timestamp": None,
            "forecast_validity_start": None,
            "forecast_validity_end": None,
            "current_weather": None,
            "short_term_forecast": None,
            "evidence_freshness": "historical_replay_no_archived_forecast",
            "forecast_support": "unavailable_historical_replay",
            "limitations": ["Historical decision date precedes current time; archived NWP forecasts are unavailable and live/reanalysis data is blocked to prevent leakage."],
        }

    key = (round(float(latitude), 4), round(float(longitude), 4))
    now_ts = time.time()
    cached = _MEM_CACHE.get(key)
    if cached and (now_ts - cached[0]) <= ttl_seconds and fetch_fn is None:
        res = dict(cached[1])
        res["evidence_freshness"] = "cached_fresh"
        res["retrieval_timestamp"] = now_iso
        return res

    url = (
        f"{OPEN_METEO_URL}?latitude={key[0]}&longitude={key[1]}&timezone=GMT&forecast_days=7"
        f"&current={CURRENT_VARS}&daily={DAILY_VARS}"
    )
    caller = fetch_fn or _default_fetch
    payload = None
    last_err = None
    for attempt in range(2):
        try:
            payload = caller(url)
            break
        except Exception as exc:
            last_err = str(exc)
            if attempt == 0:
                time.sleep(0.1)

    if payload is None or "current" not in payload or "daily" not in payload:
        return {
            "status": "provider_unavailable",
            "weather_source": "OPEN_METEO_FORECAST",
            "observation_timestamp": None,
            "retrieval_timestamp": now_iso,
            "forecast_issue_timestamp": None,
            "forecast_validity_start": None,
            "forecast_validity_end": None,
            "current_weather": None,
            "short_term_forecast": None,
            "evidence_freshness": "unavailable",
            "forecast_support": "provider_error",
            "limitations": [f"Weather provider unavailable or invalid payload: {last_err or 'missing fields'}"],
        }

    cur = payload["current"]
    cur_units = payload.get("current_units", {})
    daily = payload["daily"]
    d_units = payload.get("daily_units", {})

    times = daily.get("time", [])
    tmin_list = daily.get("temperature_2m_min", [])
    tmax_list = daily.get("temperature_2m_max", [])
    precip_list = daily.get("precipitation_sum", [])
    pprob_list = daily.get("precipitation_probability_max", [])
    et0_list = daily.get("et0_fao_evapotranspiration", [])

    if not times or len(times) > 7:
        # Enforce 7-day validated forecast horizon
        times = times[:7]
        tmin_list = tmin_list[:7]
        tmax_list = tmax_list[:7]
        precip_list = precip_list[:7]
        pprob_list = pprob_list[:7]
        et0_list = et0_list[:7]

    valid_precip = [float(x) for x in precip_list if x is not None]
    valid_tmin = [float(x) for x in tmin_list if x is not None]
    valid_tmax = [float(x) for x in tmax_list if x is not None]
    valid_pprob = [float(x) for x in pprob_list if x is not None]
    valid_et0 = [float(x) for x in et0_list if x is not None]

    current_weather = {
        "source_type": "model_generated_current_conditions",
        "temperature_c": cur.get("temperature_2m"),
        "relative_humidity_pct": cur.get("relative_humidity_2m"),
        "precipitation_mm": cur.get("precipitation"),
        "rain_mm": cur.get("rain"),
        "wind_speed_kmh": cur.get("wind_speed_10m"),
        "wind_gusts_kmh": cur.get("wind_gusts_10m"),
        "surface_pressure_hpa": cur.get("surface_pressure"),
        "shortwave_radiation_wm2": cur.get("shortwave_radiation"),
        "units": cur_units,
    }

    short_term_forecast = {
        "horizon_days": len(times),
        "cumulative_precipitation_mm": round(sum(valid_precip), 2) if valid_precip else None,
        "max_precipitation_probability_pct": max(valid_pprob) if valid_pprob else None,
        "tmin_min_c": min(valid_tmin) if valid_tmin else None,
        "tmax_max_c": max(valid_tmax) if valid_tmax else None,
        "hot_days_ge_35c": sum(1 for x in valid_tmax if x >= 35.0),
        "cold_nights_lt_10c": sum(1 for x in valid_tmin if x < 10.0),
        "dry_days_lt_1mm": sum(1 for x in valid_precip if x < 1.0),
        "heavy_rain_days_ge_50mm": sum(1 for x in valid_precip if x >= 50.0),
        "cumulative_et0_mm": round(sum(valid_et0), 2) if valid_et0 else None,
        "units": d_units,
    }

    out = {
        "status": "operational_live",
        "weather_source": "OPEN_METEO_FORECAST",
        "observation_timestamp": cur.get("time"),
        "retrieval_timestamp": now_iso,
        "forecast_issue_timestamp": cur.get("time"),
        "forecast_validity_start": times[0] if times else None,
        "forecast_validity_end": times[-1] if times else None,
        "current_weather": current_weather,
        "short_term_forecast": short_term_forecast,
        "evidence_freshness": "live_fresh",
        "forecast_support": f"{len(times)}_day_deterministic",
        "limitations": [
            "Model-generated NWP grid conditions (~11 km), not an on-farm meteorological station.",
            "7-day short-term forecast cannot be extrapolated to the full crop growing season.",
        ],
    }
    if fetch_fn is None:
        _MEM_CACHE[key] = (now_ts, out)
    return out
