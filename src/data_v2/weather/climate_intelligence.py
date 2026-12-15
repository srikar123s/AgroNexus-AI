"""
Phase 5A Checkpoints 4-5: Historical Seasonal Climate Intelligence (IMD 2000-2025),
Planting/Harvest Window Assessment, and Crop-Specific Weather Compatibility.
"""
from __future__ import annotations

import calendar
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_loader import load_catalog_frame
from src.shared_features import compute_seasonal_rain_bounds_vectorized

ROOT = Path(__file__).resolve().parents[3]
CLIM_PARQUET = ROOT / "data" / "processed_v2" / "climate" / "district_climate_unified_2000_2025.parquet"

SEASON_PLANTING_MONTHS = {
    "kharif": (6, 7),
    "rabi": (10, 11),
    "summer": (2, 3),
    "whole_year": (6, 7),
}


@lru_cache(maxsize=1)
def _load_climate_archive() -> pd.DataFrame:
    return pd.read_parquet(CLIM_PARQUET)


@lru_cache(maxsize=1)
def _load_crop_catalog() -> pd.DataFrame:
    return load_catalog_frame().set_index("crop_id")


def _add_days_to_ym(yr: int, mo: int, days: int) -> date:
    months = max(1, int(round(days / 30.0)))
    y = yr + (mo - 1 + months) // 12
    m = (mo - 1 + months) % 12 + 1
    return date(y, m, calendar.monthrange(y, m)[1])


def summarize_historical_climate(
    *,
    state_key: str,
    district_key: str,
    season: str,
    decision_date: date,
) -> dict[str, Any]:
    """Summarize IMD gridded climate strictly using years < decision_date.year."""
    df = _load_climate_archive()
    sub = df[
        (df["state_key"] == state_key)
        & (df["district_key"] == district_key)
        & (df["year"] < decision_date.year)
        & (df["valid_day_fraction"].fillna(0.0) >= 0.75)
    ].sort_values("year")

    if sub.empty:
        return {"available": False, "years_available": 0, "baseline_period": None}

    rain_col = {
        "kharif": "kharif_rainfall_mm",
        "rabi": "rabi_rainfall_mm",
        "summer": "summer_rainfall_mm",
    }.get(season, "annual_rainfall_mm")

    r_vals = sub[rain_col].dropna().to_numpy(dtype=float)
    t_vals = sub["annual_tmean_c"].dropna().to_numpy(dtype=float)
    min_yr, max_yr = int(sub["year"].min()), int(sub["year"].max())
    recent_t = sub[sub["year"] >= max_yr - 4]["annual_tmean_c"].dropna().to_numpy(dtype=float)

    return {
        "available": True,
        "source": "IMD_UNIFIED_CLIMATE_ARCHIVE",
        "baseline_period": f"{min_yr}-{max_yr} ({len(sub)}-year IMD gridded archive; not a 30-year WMO normal)",
        "years_available": int(len(sub)),
        "season_rainfall_column": rain_col,
        "seasonal_rainfall_mean_mm": round(float(np.mean(r_vals)), 1) if len(r_vals) else None,
        "seasonal_rainfall_sd_mm": round(float(np.std(r_vals, ddof=1)), 1) if len(r_vals) > 1 else None,
        "seasonal_rainfall_cv": round(float(np.std(r_vals, ddof=1) / max(np.mean(r_vals), 1.0)), 3) if len(r_vals) > 1 else None,
        "annual_tmean_c": round(float(np.mean(t_vals)), 2) if len(t_vals) else None,
        "annual_tmin_c": round(float(sub["annual_tmin_c"].mean()), 2),
        "annual_tmax_c": round(float(sub["annual_tmax_c"].mean()), 2),
        "recent_5yr_temp_anomaly_c": round(float(np.mean(recent_t) - np.mean(t_vals)), 2) if len(recent_t) and len(t_vals) else None,
        "hot_days_tmax_ge_35c_mean": round(float(sub["hot_days_tmax_ge_35c"].mean()), 1),
        "cold_nights_tmin_lt_10c_mean": round(float(sub["cold_nights_tmin_lt_10c"].mean()), 1),
        "dry_days_mean": round(float(sub["dry_days_spatial_mean"].mean()), 1),
        "heavy_rain_days_mean": round(float(sub["heavy_rain_days_spatial_mean"].mean()), 1),
        "valid_day_fraction_mean": round(float(sub["valid_day_fraction"].mean()), 4),
    }


def assess_planting_and_crop_compatibility(
    *,
    crop_id: str,
    season: str,
    decision_date: date,
    hist_climate: dict[str, Any],
    short_term_forecast: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assess planting/harvest windows and crop-specific temperature & rainfall compatibility."""
    cat = _load_crop_catalog()
    if crop_id not in cat.index:
        return {
            "estimated_planting_window": None,
            "estimated_harvest_window": None,
            "crop_temperature_compatibility": {"status": "unsupported_crop_thresholds"},
            "rainfall_indicators": None,
            "heat_stress_indicators": None,
            "cold_stress_indicators": None,
            "dry_spell_indicators": None,
            "heavy_rainfall_indicators": None,
        }

    row = cat.loc[crop_id]
    dur_min = float(row["duration_min"]) if pd.notna(row["duration_min"]) else 90.0
    dur_max = float(row["duration_max"]) if pd.notna(row["duration_max"]) else 130.0
    p_start_m, p_end_m = SEASON_PLANTING_MONTHS.get(season, (6, 7))
    p_yr = decision_date.year if decision_date.month <= p_end_m else decision_date.year + 1

    plant_start = date(p_yr, p_start_m, 1)
    plant_end = date(p_yr, p_end_m, calendar.monthrange(p_yr, p_end_m)[1])
    harv_start = _add_days_to_ym(p_yr, p_start_m, int(dur_min))
    harv_end = _add_days_to_ym(p_yr, p_end_m, int(dur_max))

    tmin_opt = float(row["temp_min"]) if pd.notna(row["temp_min"]) else None
    tmax_opt = float(row["temp_max"]) if pd.notna(row["temp_max"]) else None
    rmin = float(row["rain_min"]) if pd.notna(row["rain_min"]) else None
    rmax = float(row["rain_max"]) if pd.notna(row["rain_max"]) else None

    hist_tmean = hist_climate.get("annual_tmean_c") if hist_climate.get("available") else None
    if tmin_opt is not None and tmax_opt is not None and hist_tmean is not None:
        in_opt = tmin_opt <= hist_tmean <= tmax_opt
        temp_compat = {
            "status": "within_optimum_range" if in_opt else "outside_optimum_range",
            "crop_optimum_temp_min_c": tmin_opt,
            "crop_optimum_temp_max_c": tmax_opt,
            "historical_tmean_c": hist_tmean,
            "note": "Optimum growing bounds, not lethal thermal limits.",
        }
    else:
        temp_compat = {"status": "unsupported_or_missing_climate"}

    hist_rain = hist_climate.get("seasonal_rainfall_mean_mm") if hist_climate.get("available") else None
    if rmin is not None and rmax is not None and hist_rain is not None:
        sk_eff = "kharif" if season == "whole_year" else season
        r_lo, r_hi = compute_seasonal_rain_bounds_vectorized(
            pd.Series([rmin]), pd.Series([rmax]), pd.Series([sk_eff]), pd.Series([dur_min]), pd.Series([dur_max])
        )
        lo_val = rmin if season == "whole_year" else float(r_lo.iloc[0])
        hi_val = rmax if season == "whole_year" else float(r_hi.iloc[0])
        rain_ind = {
            "historical_seasonal_rain_mean_mm": hist_rain,
            "scaled_seasonal_requirement_min_mm": round(lo_val, 1),
            "scaled_seasonal_requirement_max_mm": round(hi_val, 1),
            "short_term_7d_forecast_rain_mm": short_term_forecast.get("cumulative_precipitation_mm") if short_term_forecast else None,
        }
    else:
        rain_ind = None

    heat_ind = {
        "historical_hot_days_ge_35c_mean": hist_climate.get("hot_days_tmax_ge_35c_mean"),
        "forecast_7d_hot_days_ge_35c": short_term_forecast.get("hot_days_ge_35c") if short_term_forecast else None,
    }
    cold_ind = {
        "historical_cold_nights_lt_10c_mean": hist_climate.get("cold_nights_tmin_lt_10c_mean"),
        "forecast_7d_cold_nights_lt_10c": short_term_forecast.get("cold_nights_lt_10c") if short_term_forecast else None,
    }
    dry_ind = {
        "historical_dry_days_mean": hist_climate.get("dry_days_mean"),
        "forecast_7d_dry_days_lt_1mm": short_term_forecast.get("dry_days_lt_1mm") if short_term_forecast else None,
    }
    heavy_ind = {
        "historical_heavy_rain_days_mean": hist_climate.get("heavy_rain_days_mean"),
        "forecast_7d_heavy_rain_days_ge_50mm": short_term_forecast.get("heavy_rain_days_ge_50mm") if short_term_forecast else None,
    }

    return {
        "estimated_planting_window": {"start": plant_start.isoformat(), "end": plant_end.isoformat(), "basis": f"{season} calendar"},
        "estimated_harvest_window": {"start": harv_start.isoformat(), "end": harv_end.isoformat(), "duration_days_range": [dur_min, dur_max]},
        "crop_temperature_compatibility": temp_compat,
        "rainfall_indicators": rain_ind,
        "heat_stress_indicators": heat_ind,
        "cold_stress_indicators": cold_ind,
        "dry_spell_indicators": dry_ind,
        "heavy_rainfall_indicators": heavy_ind,
    }
