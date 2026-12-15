"""
Phase 5A Checkpoint 7: Combined Live Weather & Seasonal Climate Research Interface.
Not connected to the deployed A0-A6 / ADIE-1 recommendation engine.
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from src.data_v2.weather.climate_intelligence import (
    assess_planting_and_crop_compatibility,
    summarize_historical_climate,
)
from src.data_v2.weather.geo_resolver import resolve_district_coordinates
from src.data_v2.weather.live_provider import fetch_live_and_short_term_weather

ROOT = Path(__file__).resolve().parents[3]


@lru_cache(maxsize=1)
def _load_crop_season_defaults() -> dict[str, str]:
    p = ROOT / "PHYSICAL_YIELD_TRAINING_DATASET_V2.parquet"
    if not p.exists():
        return {}
    df = pd.read_parquet(p, columns=["crop_id", "season_key"])
    return df.groupby("crop_id")["season_key"].agg(lambda s: s.mode().iloc[0]).to_dict()


def get_crop_weather_evidence(
    *,
    state: str,
    district: str,
    crop_id: str,
    decision_date: str | date | None = None,
    season: str | None = None,
    today_date: date | None = None,
    fetch_fn: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Retrieve combined district-level historical climate intelligence, planting/harvest
    windows, crop compatibility, and live/7-day forecast evidence (when decision_date >= today).
    """
    dt = date.today() if decision_date is None else (date.fromisoformat(decision_date) if isinstance(decision_date, str) else decision_date)
    resolved_season = season or _load_crop_season_defaults().get(crop_id, "kharif")

    geo = resolve_district_coordinates(state, district)
    if not geo["found"]:
        return {
            "canonical_state_id": geo["state_key"],
            "canonical_district_id": geo["district_key"],
            "crop_id": crop_id,
            "season": resolved_season,
            "decision_date": dt.isoformat(),
            "geographic_resolution": "unresolved",
            "weather_source": None,
            "observation_timestamp": None,
            "retrieval_timestamp": None,
            "forecast_issue_timestamp": None,
            "forecast_validity_start": None,
            "forecast_validity_end": None,
            "historical_climate_summary": None,
            "current_weather": None,
            "short_term_forecast": None,
            "seasonal_outlook": {"status": "unavailable", "note": "No structured district-level seasonal tercile API."},
            "estimated_planting_window": None,
            "estimated_harvest_window": None,
            "crop_temperature_compatibility": {"status": "unsupported_unresolved_district"},
            "rainfall_indicators": None,
            "heat_stress_indicators": None,
            "cold_stress_indicators": None,
            "dry_spell_indicators": None,
            "heavy_rainfall_indicators": None,
            "evidence_freshness": "unavailable",
            "forecast_support": "unavailable",
            "weather_evidence_status": "unresolved_geography",
            "missing_evidence": ["district_centroid", "historical_climate", "live_weather", "short_term_forecast"],
            "limitations": [geo["location_uncertainty"]],
        }

    hist = summarize_historical_climate(
        state_key=geo["state_key"],
        district_key=geo["district_key"],
        season=resolved_season,
        decision_date=dt,
    )
    live = fetch_live_and_short_term_weather(
        latitude=geo["latitude"],
        longitude=geo["longitude"],
        decision_date=dt,
        today_date=today_date,
        fetch_fn=fetch_fn,
    )
    compat = assess_planting_and_crop_compatibility(
        crop_id=crop_id,
        season=resolved_season,
        decision_date=dt,
        hist_climate=hist,
        short_term_forecast=live.get("short_term_forecast"),
    )

    missing = []
    if not hist.get("available"):
        missing.append("historical_climate")
    if live.get("current_weather") is None:
        missing.append("current_weather")
    if live.get("short_term_forecast") is None:
        missing.append("short_term_forecast")
    missing.append("seasonal_outlook_api")

    limitations = [geo["location_uncertainty"]] + live.get("limitations", [])
    if hist.get("available"):
        limitations.append("Historical climate baseline covers 26 years (2000-2025), not a 30-year WMO climate normal.")

    if live["status"] == "operational_live" and hist.get("available"):
        ev_status = "complete_live_and_historical"
    elif hist.get("available"):
        ev_status = "historical_only"
    else:
        ev_status = "partial_or_unavailable"

    return {
        "canonical_state_id": geo["state_key"],
        "canonical_district_id": geo["district_key"],
        "crop_id": crop_id,
        "season": resolved_season,
        "decision_date": dt.isoformat(),
        "geographic_resolution": f"{geo['geographic_resolution']} ({geo['latitude']}, {geo['longitude']})",
        "weather_source": live["weather_source"],
        "observation_timestamp": live["observation_timestamp"],
        "retrieval_timestamp": live["retrieval_timestamp"],
        "forecast_issue_timestamp": live["forecast_issue_timestamp"],
        "forecast_validity_start": live["forecast_validity_start"],
        "forecast_validity_end": live["forecast_validity_end"],
        "historical_climate_summary": hist if hist.get("available") else None,
        "current_weather": live["current_weather"],
        "short_term_forecast": live["short_term_forecast"],
        "seasonal_outlook": {"status": "unavailable_use_historical_climatology", "note": "IMD seasonal tercile outlooks are not exposed via structured district JSON API."},
        "estimated_planting_window": compat["estimated_planting_window"],
        "estimated_harvest_window": compat["estimated_harvest_window"],
        "crop_temperature_compatibility": compat["crop_temperature_compatibility"],
        "rainfall_indicators": compat["rainfall_indicators"],
        "heat_stress_indicators": compat["heat_stress_indicators"],
        "cold_stress_indicators": compat["cold_stress_indicators"],
        "dry_spell_indicators": compat["dry_spell_indicators"],
        "heavy_rainfall_indicators": compat["heavy_rainfall_indicators"],
        "evidence_freshness": live["evidence_freshness"],
        "forecast_support": live["forecast_support"],
        "weather_evidence_status": ev_status,
        "missing_evidence": missing,
        "limitations": list(dict.fromkeys(limitations)),
    }
