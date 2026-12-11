"""Leakage-free seasonal & multi-year district climate analysis."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from .data_loader import load_district_climate
from .preprocessing import norm_season, resolve_district_scope


@lru_cache(maxsize=1)
def _climate_by_district() -> dict[tuple[str, str], pd.DataFrame]:
    df = load_district_climate()
    if df.empty:
        return {}
    return {k: grp for k, grp in df.groupby(["state_norm", "district_norm"], sort=False)}

SEASON_TO_PERIOD = {
    "kharif": "monsoon",
    "rabi": "winter",
    "winter": "winter",
    "summer": "pre_monsoon",
    "autumn": "post_monsoon",
    "wholeyear": "annual",
}


def summarize_district_climate(
    state_name: str,
    district_name: str,
    season: str = "Kharif",
    *,
    max_year_exclusive: int | None = None,
    lookback_years: int = 10,
) -> dict:
    """
    Summarize historical district climate strictly for years < max_year_exclusive (default: all through 2024).
    """
    scope = resolve_district_scope(state_name, district_name)
    if scope["match_status"] == "boundary_review":
        return {"status": "boundary_review_withheld", "coverage_years": 0}

    by_dist = _climate_by_district()
    if not by_dist:
        return {"status": "unavailable", "coverage_years": 0}
    parts = [
        by_dist[(s_k, d_k)]
        for s_k in scope["state_candidates"]
        for d_k in scope["district_candidates"]
        if (s_k, d_k) in by_dist
    ]
    if not parts:
        return {"status": "unavailable", "coverage_years": 0}
    sub = pd.concat(parts, ignore_index=True)
    if max_year_exclusive is not None:
        sub = sub[sub["year"] < max_year_exclusive]
    sub = sub.sort_values("year").drop_duplicates("year", keep="last")
    if sub.empty:
        return {"status": "unavailable", "coverage_years": 0}

    recent = sub.tail(lookback_years).copy()
    valid = recent[recent["valid_day_fraction"].fillna(0.0) >= 0.75]
    if valid.empty:
        valid = recent

    s_key = norm_season(season)
    period = SEASON_TO_PERIOD.get(s_key, "monsoon")
    if period == "annual":
        tmean_series = valid["annual_tmean_est_c"]
        tmin_series = valid["annual_tmin_mean_c"]
        tmax_series = valid["annual_tmax_mean_c"]
        rain_series = valid["annual_rainfall_mm_spatial_mean"]
        rain_scope = "annual"
    else:
        cov_col = f"{period}_coverage"
        p_valid = valid[valid[cov_col].fillna(0.0) >= 0.75] if cov_col in valid else valid
        if p_valid.empty:
            p_valid = valid
        tmin_series = p_valid[f"{period}_tmin_mean_c"]
        tmax_series = p_valid[f"{period}_tmax_mean_c"]
        tmean_series = (tmin_series + tmax_series) / 2.0
        if period == "monsoon":
            rain_series = p_valid["monsoon_rainfall_mm_spatial_mean"]
            rain_scope = "monsoon"
        else:
            # Weighted climate snapshot provides monsoon and annual rainfall totals
            rain_series = valid["annual_rainfall_mm_spatial_mean"]
            rain_scope = "annual_proxy"

    tmean_med = float(tmean_series.median()) if tmean_series.notna().any() else None
    tmin_med = float(tmin_series.median()) if tmin_series.notna().any() else None
    tmax_med = float(tmax_series.median()) if tmax_series.notna().any() else None
    rain_ann_med = float(valid["annual_rainfall_mm_spatial_mean"].median()) if valid["annual_rainfall_mm_spatial_mean"].notna().any() else None
    rain_seas_med = float(rain_series.median()) if rain_series.notna().any() else None

    rain_std = float(valid["annual_rainfall_mm_spatial_mean"].std()) if valid["annual_rainfall_mm_spatial_mean"].notna().sum() >= 2 else 0.0
    rain_cv = round(rain_std / rain_ann_med, 3) if (rain_ann_med and rain_ann_med > 0) else None
    temp_sd = round(float(tmean_series.std()), 2) if tmean_series.notna().sum() >= 2 else None

    temp_trend_decade = None
    if len(sub) >= 8 and sub["annual_tmean_est_c"].notna().sum() >= 8:
        x = sub["year"].to_numpy(dtype=float)
        y = sub["annual_tmean_est_c"].to_numpy(dtype=float)
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() >= 8:
            slope = float(np.polyfit(x[mask], y[mask], 1)[0])
            temp_trend_decade = round(slope * 10.0, 2)

    return {
        "status": "available" if (tmean_med is not None and rain_seas_med is not None) else "partial",
        "period": period,
        "rain_scope": rain_scope,
        "coverage_years": int(len(valid)),
        "year_min": int(sub["year"].min()),
        "year_max": int(sub["year"].max()),
        "mean_valid_day_fraction": round(float(valid["valid_day_fraction"].mean()), 3),
        "seasonal_tmean_c": round(tmean_med, 2) if tmean_med is not None else None,
        "seasonal_tmin_c": round(tmin_med, 2) if tmin_med is not None else None,
        "seasonal_tmax_c": round(tmax_med, 2) if tmax_med is not None else None,
        "annual_tmean_c": round(float(valid["annual_tmean_est_c"].median()), 2) if valid["annual_tmean_est_c"].notna().any() else None,
        "annual_rainfall_mm": round(rain_ann_med, 1) if rain_ann_med is not None else None,
        "seasonal_rainfall_mm": round(rain_seas_med, 1) if rain_seas_med is not None else None,
        "rainfall_cv": rain_cv,
        "temperature_sd_c": temp_sd,
        "hot_days_ge_35c": round(float(valid["hot_days_tmax_ge_35c"].median()), 1) if valid["hot_days_tmax_ge_35c"].notna().any() else None,
        "cold_nights_lt_10c": round(float(valid["cold_nights_tmin_lt_10c"].median()), 1) if valid["cold_nights_tmin_lt_10c"].notna().any() else None,
        "dry_days": round(float(valid["dry_days_spatial_mean"].median()), 1) if valid["dry_days_spatial_mean"].notna().any() else None,
        "heavy_rain_days": round(float(valid["heavy_rainfall_days_spatial_mean"].median()), 1) if valid["heavy_rainfall_days_spatial_mean"].notna().any() else None,
        "temp_trend_c_per_decade": temp_trend_decade,
        "match_status": scope["match_status"],
    }
