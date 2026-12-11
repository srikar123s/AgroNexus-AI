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
            if "kharif_rainfall_mm_spatial_mean" in p_valid and p_valid["kharif_rainfall_mm_spatial_mean"].notna().any():
                r_cov = p_valid["kharif_rain_coverage"].fillna(0.0) >= 0.75 if "kharif_rain_coverage" in p_valid else pd.Series(True, index=p_valid.index)
                rain_series = p_valid.loc[r_cov, "kharif_rainfall_mm_spatial_mean"]
                rain_scope = "kharif_jun_sep"
            else:
                rain_series = p_valid["monsoon_rainfall_mm_spatial_mean"]
                rain_scope = "monsoon"
        elif period == "winter":
            if "rabi_rainfall_mm_spatial_mean" in p_valid and p_valid["rabi_rainfall_mm_spatial_mean"].notna().any():
                r_cov = p_valid["rabi_rain_coverage"].fillna(0.0) >= 0.75 if "rabi_rain_coverage" in p_valid else pd.Series(True, index=p_valid.index)
                rain_series = p_valid.loc[r_cov, "rabi_rainfall_mm_spatial_mean"]
                rain_scope = "rabi_oct_mar" if rain_series.notna().any() else "missing_seasonal"
            else:
                rain_series = pd.Series(dtype=float)
                rain_scope = "missing_seasonal"
        elif period == "pre_monsoon":
            if "summer_rainfall_mm_spatial_mean" in p_valid and p_valid["summer_rainfall_mm_spatial_mean"].notna().any():
                r_cov = p_valid["summer_rain_coverage"].fillna(0.0) >= 0.75 if "summer_rain_coverage" in p_valid else pd.Series(True, index=p_valid.index)
                rain_series = p_valid.loc[r_cov, "summer_rainfall_mm_spatial_mean"]
                rain_scope = "summer_mar_may" if rain_series.notna().any() else "missing_seasonal"
            else:
                rain_series = pd.Series(dtype=float)
                rain_scope = "missing_seasonal"
        elif period == "post_monsoon":
            if "post_monsoon_rainfall_mm_spatial_mean" in p_valid and p_valid["post_monsoon_rainfall_mm_spatial_mean"].notna().any():
                r_cov = p_valid["post_monsoon_rain_coverage"].fillna(0.0) >= 0.75 if "post_monsoon_rain_coverage" in p_valid else pd.Series(True, index=p_valid.index)
                rain_series = p_valid.loc[r_cov, "post_monsoon_rainfall_mm_spatial_mean"]
                rain_scope = "post_monsoon_oct_dec" if rain_series.notna().any() else "missing_seasonal"
            else:
                rain_series = pd.Series(dtype=float)
                rain_scope = "missing_seasonal"
        else:
            rain_series = pd.Series(dtype=float)
            rain_scope = "missing_seasonal"

    tmean_med = float(tmean_series.median()) if tmean_series.notna().any() else None
    tmin_med = float(tmin_series.median()) if tmin_series.notna().any() else None
    tmax_med = float(tmax_series.median()) if tmax_series.notna().any() else None
    rain_ann_med = float(valid["annual_rainfall_mm_spatial_mean"].median()) if valid["annual_rainfall_mm_spatial_mean"].notna().any() else None
    rain_seas_med = float(rain_series.median()) if rain_series.notna().any() else None

    rain_std = float(valid["annual_rainfall_mm_spatial_mean"].std()) if valid["annual_rainfall_mm_spatial_mean"].notna().sum() >= 2 else 0.0
    rain_cv = round(rain_std / rain_ann_med, 3) if (rain_ann_med and rain_ann_med > 0) else None
    temp_sd = round(float(tmean_series.std()), 2) if tmean_series.notna().sum() >= 2 else None

    latest_row = valid.iloc[-1]
    latest_tmean = float(latest_row["annual_tmean_est_c"]) if pd.notna(latest_row.get("annual_tmean_est_c")) else None
    latest_rain = float(latest_row["annual_rainfall_mm_spatial_mean"]) if pd.notna(latest_row.get("annual_rainfall_mm_spatial_mean")) else None
    latest_hot = float(latest_row["hot_days_tmax_ge_35c"]) if pd.notna(latest_row.get("hot_days_tmax_ge_35c")) else None
    mon_t_10 = float(((valid["monsoon_tmin_mean_c"] + valid["monsoon_tmax_mean_c"]) / 2.0).median()) if valid["monsoon_tmin_mean_c"].notna().any() else None
    win_t_10 = float(((valid["winter_tmin_mean_c"] + valid["winter_tmax_mean_c"]) / 2.0).median()) if valid["winter_tmin_mean_c"].notna().any() else None
    temp_anom_latest = (
        round(latest_tmean - (mon_t_10 + win_t_10) / 2.0, 3)
        if (latest_tmean is not None and mon_t_10 is not None and win_t_10 is not None)
        else None
    )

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
        "latest_year_annual_tmean_c": round(latest_tmean, 2) if latest_tmean is not None else None,
        "latest_year_annual_rain_mm": round(latest_rain, 1) if latest_rain is not None else None,
        "latest_year_hot_days": round(latest_hot, 1) if latest_hot is not None else None,
        "temp_anomaly_latest_yr": temp_anom_latest,
        "match_status": scope["match_status"],
    }
