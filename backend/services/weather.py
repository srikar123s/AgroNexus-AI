"""Coordinate-scoped forecast retrieval with validated provenance and cache."""

from contextlib import closing
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import json
import logging
import time
import urllib.parse
import urllib.request

from config import WEATHER_CACHE_TTL_MINUTES, WEATHER_PROVIDER_API_KEY, WEATHER_PROVIDER_URL, WEATHER_TIMEOUT_SECONDS
from database.database import connect
from crop_recommendation.catalog import finite, key

UNIT_MAP = {
    "temperature_2m": ("temperature", "°C", "C", -90, 60),
    "relative_humidity_2m": ("humidity", "%", "%", 0, 100),
    "precipitation": ("precipitation", "mm", "mm", 0, 1000),
    "rain": ("rain", "mm", "mm", 0, 1000),
    "wind_speed_10m": ("wind_speed", "km/h", "km/h", 0, 500),
}
RAIN_WINDOW_HOURS = 6
LOGGER = logging.getLogger(__name__)


@lru_cache(maxsize=256)
def _geocode_location(state, district, village):
    if not (state and district and village):
        return None
    url = "https://geocoding-api.open-meteo.com/v1/search?" + urllib.parse.urlencode({
        "name": village, "count": 10, "language": "en", "countryCode": "IN",
    })
    try:
        with urllib.request.urlopen(url, timeout=WEATHER_TIMEOUT_SECONDS) as response:
            results = json.load(response).get("results", [])
        matches = [row for row in results if row.get("country_code") == "IN" and key(row.get("name")) == key(village)
                   and key(row.get("admin1")) == key(state) and key(row.get("admin2")) == key(district)]
        return _coordinates(matches[0]) if len(matches) == 1 else None
    except (OSError, KeyError, TypeError, ValueError):
        return None


def get_weather_for_location(state, district, village):
    coordinates = _geocode_location((state or "").strip(), (district or "").strip(), (village or "").strip())
    if not coordinates:
        return None
    result = get_weather(*coordinates)
    return result if result["provider_status"] in {"live", "cached"} else None


def _coordinates(payload):
    latitude, longitude = finite(payload.get("latitude")), finite(payload.get("longitude"))
    if latitude is None or longitude is None or not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise ValueError("Invalid weather coordinates")
    return latitude, longitude


def _utc_timestamp(value):
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() not in (None, timedelta(0)):
        raise ValueError("Weather timestamp is not UTC")
    return stamp.replace(tzinfo=timezone.utc)


def _unavailable_work_window():
    return {
        "status": "unavailable",
        "headline": "Spray window unavailable",
        "summary": "Live hourly forecast could not be loaded right now.",
        "best_start": None,
        "best_end": None,
        "suitable_hours": 0,
        "total_hours": 0,
        "hours": [],
    }


def _optional_hourly_series(hourly, hourly_units, hourly_times, field_name, allowed_units, lower, upper):
    values = hourly.get(field_name)
    if values is None or hourly_units.get(field_name) not in allowed_units or len(values) != len(hourly_times):
        return {}
    series = {}
    for stamp_raw, raw_val in zip(hourly_times, values):
        val = finite(raw_val)
        if val is not None and lower <= val <= upper:
            series[_utc_timestamp(stamp_raw)] = val
    return series


def _build_field_work_window(hourly, hourly_units, window, current_values):
    hourly_times = hourly["time"]
    winds = _optional_hourly_series(hourly, hourly_units, hourly_times, "wind_speed_10m", {"km/h"}, 0, 500)
    temps = _optional_hourly_series(hourly, hourly_units, hourly_times, "temperature_2m", {"°C", "C"}, -90, 60)

    slots = []
    reasons_seen = []
    for stamp, rain_prob in window:
        wind = winds.get(stamp, current_values.get("wind_speed"))
        temp = temps.get(stamp, current_values.get("temperature"))
        reasons = []
        if rain_prob >= 40:
            reasons.append("rain likely")
        if wind is not None and wind > 15:
            reasons.append("strong wind")
        if temp is not None and temp > 35:
            reasons.append("high heat")
        for r in reasons:
            if r not in reasons_seen:
                reasons_seen.append(r)
        slots.append({
            "start": (stamp - timedelta(hours=1)).isoformat(),
            "end": stamp.isoformat(),
            "rain_probability": round(rain_prob),
            "wind_speed": round(wind, 1) if wind is not None else None,
            "temperature": round(temp, 1) if temp is not None else None,
            "suitable": len(reasons) == 0,
            "caution_reason": ", ".join(reasons) if reasons else None,
        })

    best_span, current_span = [], []
    for slot in slots:
        if slot["suitable"]:
            current_span.append(slot)
            if len(current_span) > len(best_span):
                best_span = list(current_span)
        else:
            current_span = []

    suitable_total = sum(1 for s in slots if s["suitable"])
    best_start = best_span[0]["start"] if best_span else None
    best_end = best_span[-1]["end"] if best_span else None
    if len(best_span) >= 3:
        status = "good"
        headline = "Good window for spraying or field work"
        summary = f"Dry conditions with manageable wind expected for {suitable_total} of the next {len(slots)} hours."
    elif len(best_span) >= 1:
        status = "fair"
        headline = "Short dry window ahead"
        caution_note = f" Watch out for {' and '.join(reasons_seen)} in other hours." if reasons_seen else ""
        summary = f"{suitable_total} of the next {len(slots)} hours look calm and dry.{caution_note}"
    else:
        status = "caution"
        headline = "Hold off on spraying right now"
        detail = " and ".join(reasons_seen) if reasons_seen else "unsettled weather"
        summary = f"Upcoming {len(slots)} hours show {detail}; wait for calmer, drier conditions before spraying."

    return {
        "status": status,
        "headline": headline,
        "summary": summary,
        "best_start": best_start,
        "best_end": best_end,
        "suitable_hours": suitable_total,
        "total_hours": len(slots),
        "hours": slots,
    }


def validate_weather(payload, latitude, longitude, now, provider="Open-Meteo"):
    grid_lat, grid_lon = _coordinates(payload)
    longitude_delta = abs((grid_lon - longitude + 180) % 360 - 180)
    if abs(grid_lat - latitude) > .5 or longitude_delta > .5 or payload.get("utc_offset_seconds") != 0:
        raise ValueError("Weather provider returned an unexpected grid location or timezone")
    current = payload["current"]
    observed_at = _utc_timestamp(current["time"])
    if not now - timedelta(hours=2) <= observed_at <= now + timedelta(minutes=20):
        raise ValueError("Weather provider timestamp is outside the freshness window")
    interval_seconds = current.get("interval")
    if not isinstance(interval_seconds, int) or not 0 < interval_seconds <= 3600:
        raise ValueError("Invalid current weather interval")
    values, units = {}, {}
    for field, (label, provider_unit, unit, lower, upper) in UNIT_MAP.items():
        measured = finite(current.get(field))
        if payload["current_units"].get(field) != provider_unit or measured is None or not lower <= measured <= upper:
            raise ValueError(f"Invalid weather value or unit for {field}")
        values[label], units[label] = measured, unit
    hourly = payload["hourly"]
    hourly_times, probabilities = hourly["time"], hourly["precipitation_probability"]
    if payload["hourly_units"].get("precipitation_probability") != "%" or len(hourly_times) != len(probabilities):
        raise ValueError("Invalid hourly forecast")
    # Open-Meteo timestamps each hourly probability at the end of its interval.
    start = max(now, observed_at).replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    end = start + timedelta(hours=RAIN_WINDOW_HOURS)
    timeline = ((_utc_timestamp(stamp), finite(value)) for stamp, value in zip(hourly_times, probabilities))
    window = [(stamp, value) for stamp, value in timeline if start < stamp <= end]
    expected = [start + timedelta(hours=offset) for offset in range(1, RAIN_WINDOW_HOURS + 1)]
    if [stamp for stamp, _ in window] != expected or any(value is None or not 0 <= value <= 100 for _, value in window):
        raise ValueError("Weather provider did not return a complete upcoming hourly probability window")
    return {
        **values, "rain_probability": max(value for _, value in window),
        "source": provider, "observed_at": observed_at.isoformat(), "current_interval_seconds": interval_seconds,
        "coordinates": {"latitude": latitude, "longitude": longitude},
        "provider_coordinates": {"latitude": grid_lat, "longitude": grid_lon},
        "units": {**units, "rain_probability": "%"},
        "rain_probability_window_hours": RAIN_WINDOW_HOURS,
        "rain_probability_window": {"start": start.isoformat(), "end": end.isoformat(), "aggregation": "maximum_hourly_probability"},
        "field_work_window": _build_field_work_window(hourly, payload["hourly_units"], window, values),
        "fetched_at": now.isoformat(),
    }


def get_weather(latitude, longitude, db=None):
    latitude, longitude = _coordinates({"latitude": latitude, "longitude": longitude})
    now = datetime.now(timezone.utc)
    provider_url = WEATHER_PROVIDER_URL or "https://api.open-meteo.com/v1/forecast"
    provider = "Configured provider" if WEATHER_PROVIDER_URL else "Open-Meteo"
    cache_key = json.dumps(["weather-v2", provider_url.split("?")[0], latitude, longitude])
    if db is not None:
        cached = db.execute("SELECT payload, fetched_at FROM weather_cache WHERE cache_key = ?", (cache_key,)).fetchone()
    else:
        with closing(connect()) as conn:
            cached = conn.execute("SELECT payload, fetched_at FROM weather_cache WHERE cache_key = ?", (cache_key,)).fetchone()
    snapshot, age = None, None
    if cached:
        try:
            snapshot = json.loads(cached["payload"])
            age = now.timestamp() - cached["fetched_at"]
            start = _utc_timestamp(snapshot["rain_probability_window"]["start"])
            observation = _utc_timestamp(snapshot["observed_at"])
            if 0 <= age <= WEATHER_CACHE_TTL_MINUTES * 60 and start >= now and observation >= now - timedelta(hours=2):
                LOGGER.info("weather_provider_status=cached provider=%s", provider)
                return {**snapshot, "field_work_window": snapshot.get("field_work_window") or _unavailable_work_window(),
                        "provider_status": "cached", "stale": False, "age_seconds": round(age)}
        except (ValueError, KeyError, TypeError):
            snapshot, age = None, None

    params = {
        "latitude": latitude, "longitude": longitude, "timezone": "GMT", "current": ",".join(UNIT_MAP),
        "hourly": "precipitation_probability,wind_speed_10m,temperature_2m", "forecast_days": 2,
        "temperature_unit": "celsius", "wind_speed_unit": "kmh", "precipitation_unit": "mm",
    }
    if WEATHER_PROVIDER_API_KEY and WEATHER_PROVIDER_URL:
        params["apikey"] = WEATHER_PROVIDER_API_KEY
    url = provider_url + ("&" if "?" in provider_url else "?") + urllib.parse.urlencode(params)
    for attempt in range(2):
        try:
            with urllib.request.urlopen(url, timeout=WEATHER_TIMEOUT_SECONDS) as response:
                result = validate_weather(json.load(response), latitude, longitude, now, provider)
        except (OSError, KeyError, TypeError, ValueError) as error:
            LOGGER.debug("weather_provider_attempt_failed provider=%s error_type=%s", provider, type(error).__name__)
            if attempt == 0:
                time.sleep(.1)
            continue
        if db is not None:
            db.execute("INSERT OR REPLACE INTO weather_cache(cache_key, payload, fetched_at) VALUES (?, ?, ?)",
                       (cache_key, json.dumps(result, allow_nan=False), now.timestamp()))
        else:
            with closing(connect()) as conn, conn:
                conn.execute("INSERT OR REPLACE INTO weather_cache(cache_key, payload, fetched_at) VALUES (?, ?, ?)",
                             (cache_key, json.dumps(result, allow_nan=False), now.timestamp()))
        LOGGER.info("weather_provider_status=live provider=%s", provider)
        return {**result, "provider_status": "live", "stale": False, "age_seconds": 0}

    if snapshot and age is not None and 0 <= age < 24 * 3600:
        LOGGER.info("weather_provider_status=stale provider=%s", provider)
        return {**snapshot, "provider_status": "stale", "stale": True, "age_seconds": round(age),
                "rain_probability": None, "field_work_window": _unavailable_work_window()}
    LOGGER.info("weather_provider_status=unavailable provider=%s", provider)
    return {
        "provider_status": "unavailable", "source": provider, "stale": False, "age_seconds": None,
        "coordinates": {"latitude": latitude, "longitude": longitude}, "provider_coordinates": None,
        "temperature": None, "humidity": None, "precipitation": None, "rain": None,
        "wind_speed": None, "rain_probability": None, "observed_at": None, "units": None,
        "field_work_window": _unavailable_work_window(),
    }
