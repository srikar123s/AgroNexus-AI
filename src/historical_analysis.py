"""Leakage-free historical district-crop productivity, trend, and occurrence analytics."""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np
import pandas as pd

from .data_loader import load_production_history
from .preprocessing import norm_season, resolve_district_scope
from .shared_features import compute_rel_yield_log_z


def _linear_pct_trend(years: np.ndarray, values: np.ndarray) -> float | None:
    if len(years) < 3:
        return None
    mean_v = float(np.mean(values))
    if mean_v <= 0:
        return None
    x = years - np.mean(years)
    denom = float(np.sum(x * x))
    if denom <= 0:
        return None
    slope = float(np.sum(x * (values - mean_v)) / denom)
    return round((slope / mean_v) * 100.0, 2)


@lru_cache(maxsize=1)
def _history_by_district() -> dict[tuple[str, str], pd.DataFrame]:
    history = load_production_history()
    return {k: grp for k, grp in history.groupby(["state_key", "district_key"], sort=False)}


@lru_cache(maxsize=4)
def _crop_reference_quantiles(max_year_exclusive: int = 2012) -> dict[str, np.ndarray]:
    """Compute sorted national yield_ratio reference arrays per crop strictly up to max_year_exclusive."""
    df = load_production_history()
    sub = df[(df["Crop_Year"] < max_year_exclusive) & df["has_positive_production"] & df["crop_id"].notna()]
    refs: dict[str, np.ndarray] = {}
    for cid, grp in sub.groupby("crop_id"):
        vals = grp["yield_ratio"].dropna().to_numpy(dtype=float)
        if len(vals) >= 5:
            refs[str(cid)] = np.sort(vals)
    return refs


def summarize_district_crop_history(
    state_name: str,
    district_name: str,
    season: str | None = None,
    *,
    max_year_exclusive: int = 2025,
    lookback_years: int = 10,
) -> dict:
    """
    Extract pre-cutoff cultivation frequency, area trend, and within-crop yield performance
    for all catalog crops in a resolved Indian district.
    """
    scope = resolve_district_scope(state_name, district_name)
    if scope["match_status"] == "boundary_review":
        return {"status": "boundary_review_withheld", "total_rows": 0, "crops": {}}

    by_dist = _history_by_district()
    parts = [
        by_dist[(s_k, d_k)]
        for s_k in scope["state_candidates"]
        for d_k in scope["district_candidates"]
        if (s_k, d_k) in by_dist
    ]
    if not parts:
        return {"status": "unavailable", "total_rows": 0, "years_covered": [], "crops": {}}
    sub = pd.concat(parts, ignore_index=True)
    sub = sub[sub["Crop_Year"] < max_year_exclusive]
    if season:
        sub = sub[sub["season_key"] == norm_season(season)]
    if sub.empty:
        return {"status": "unavailable", "total_rows": 0, "years_covered": [], "crops": {}}

    all_years = sorted(int(y) for y in sub["Crop_Year"].unique())
    recent_years = all_years[-lookback_years:]
    recent_set = set(recent_years)
    ref_quantiles = _crop_reference_quantiles(min(max_year_exclusive, 2012) if max_year_exclusive > 2012 else max_year_exclusive)

    recency_weights = {yr: 1.0 / (1.0 + max(0, max_year_exclusive - 1 - yr) / 10.0) for yr in recent_years}
    total_recency = sum(recency_weights.values()) or 1.0

    mapped = sub[sub["crop_id"].notna()]
    crops: dict[str, dict] = {}
    for cid, grp in mapped.groupby("crop_id"):
        cid_str = str(cid)
        yrs_all = sorted(int(y) for y in grp["Crop_Year"].unique())
        yrs_recent = [y for y in yrs_all if y in recent_set]
        support_ratio = sum(recency_weights[y] for y in yrs_recent) / total_recency if yrs_recent else 0.0
        freq_score = round(100.0 * support_ratio, 2)
        support_weight = round(min(1.0, len(yrs_recent) / 3.0) / (1.0 + max(0, max_year_exclusive - 1 - max(yrs_all)) / 10.0), 4)

        pos = grp[grp["has_positive_production"]].sort_values("Crop_Year")
        yr_agg = pos.groupby("Crop_Year").agg(
            ratio=("yield_ratio", "median"),
            area=("Area", "sum"),
        ).reset_index()

        med_ratio = float(yr_agg["ratio"].median()) if not yr_agg.empty else None
        mean_ratio = float(yr_agg["ratio"].mean()) if not yr_agg.empty else None
        yield_cv = round(float(yr_agg["ratio"].std() / mean_ratio), 3) if (len(yr_agg) >= 2 and mean_ratio and mean_ratio > 0) else None
        y_trend = _linear_pct_trend(yr_agg["Crop_Year"].to_numpy(dtype=float), yr_agg["ratio"].to_numpy(dtype=float)) if len(yr_agg) >= 3 else None

        area_agg = grp.groupby("Crop_Year")["Area"].sum().reset_index().sort_values("Crop_Year")
        area_med = float(area_agg["Area"].median()) if not area_agg.empty else None
        a_trend = _linear_pct_trend(area_agg["Crop_Year"].to_numpy(dtype=float), area_agg["Area"].to_numpy(dtype=float)) if len(area_agg) >= 3 else None

        pct_within_crop = None
        if med_ratio is not None and cid_str in ref_quantiles:
            arr = ref_quantiles[cid_str]
            pct_within_crop = round(float(np.searchsorted(arr, med_ratio, side="right") / len(arr) * 100.0), 1)

        z_vals = [z for z in (compute_rel_yield_log_z(float(r), cid_str) for r in yr_agg["ratio"]) if z is not None]
        z_recent = [
            z for y, r in zip(yr_agg["Crop_Year"], yr_agg["ratio"])
            if int(y) in recent_set
            for z in [compute_rel_yield_log_z(float(r), cid_str)]
            if z is not None
        ]
        med_rel_yield_z = round(float(np.median(z_recent)), 4) if z_recent else (round(float(np.median(z_vals)), 4) if z_vals else None)
        mean_rel_yield_z = round(float(np.mean(z_vals)), 4) if z_vals else None
        lag1_rel_yield_z = round(float(z_vals[-1]), 4) if len(z_vals) >= 1 else None
        lag2_rel_yield_z = round(float(z_vals[-2]), 4) if len(z_vals) >= 2 else None
        latest_area_ha = round(float(yr_agg["area"].iloc[-1]), 2) if not yr_agg.empty else None

        crops[cid_str] = {
            "years_grown": yrs_all,
            "recent_years_count": len(yrs_recent),
            "observation_count": int(len(grp)),
            "pos_obs_count": int(len(pos)),
            "last_grown_year": max(yrs_all),
            "actual_years_since_last": max(0, max_year_exclusive - 1 - max(yrs_all)),
            "frequency_score": freq_score,
            "support_weight": support_weight,
            "median_yield_ratio": round(med_ratio, 3) if med_ratio is not None else None,
            "yield_cv": yield_cv,
            "yield_trend_pct_per_yr": y_trend,
            "median_area_ha": round(area_med, 1) if area_med is not None else None,
            "latest_area_ha": latest_area_ha,
            "area_trend_pct_per_yr": a_trend,
            "within_crop_percentile": pct_within_crop,
            "med_rel_yield_z": med_rel_yield_z,
            "mean_rel_yield_z": mean_rel_yield_z,
            "lag1_rel_yield_z": lag1_rel_yield_z,
            "lag2_rel_yield_z": lag2_rel_yield_z,
        }

    arch_min = int(min(all_years))
    arch_max = int(max(all_years))
    ref_yr = max_year_exclusive - 1
    yrs_since_arch = max(0, ref_yr - arch_max)
    freshness_status = (
        "stale_historical_archive_pre_2016"
        if (arch_max <= 2015 and ref_yr > 2015)
        else "historical_archive"
    )

    return {
        "status": "available",
        "total_rows": int(len(sub)),
        "years_covered": all_years,
        "earliest_year": arch_min,
        "latest_year": arch_max,
        "archive_coverage_period": f"{arch_min}-{arch_max}",
        "actual_years_since_archive": yrs_since_arch,
        "freshness_status": freshness_status,
        "match_status": scope["match_status"],
        "crops": crops,
    }
