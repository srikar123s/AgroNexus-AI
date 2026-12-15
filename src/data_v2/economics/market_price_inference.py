"""
Phase 4B: Research-Only Harvest-Period Agricultural Market Price Forecasting Interface.
Not connected to the deployed A0-A6 / ADIE-1 recommendation engine.
"""
from __future__ import annotations

import calendar
import json
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import resolve_district_scope

ROOT = Path(__file__).resolve().parents[3]
MP_MODELS = ROOT / "models" / "crop_recommender_v2" / "economics" / "market_price"
MONTHLY_PARQUET = ROOT / "data" / "processed_v2" / "economics" / "market_prices_monthly_summary.parquet"

AMBIGUOUS_CROPS = {"cashewnut", "coconut", "coffee", "ginger", "tea", "turmeric"}
CONDITIONAL_CROPS = {"rice", "cottonlint", "jute", "coconut"}
SUPPORTED_HORIZONS = [1, 2, 3, 4, 6, 9, 12]

SEASON_DEFAULT_HORIZON = {
    "kharif": 4,
    "rabi": 4,
    "summer": 3,
    "whole_year": 9,
}


@lru_cache(maxsize=1)
def _load_price_bundle() -> dict[str, Any]:
    return {
        "model": joblib.load(MP_MODELS / "market_price_model_v2.joblib"),
        "schema": json.loads((MP_MODELS / "market_price_feature_schema_v2.json").read_text(encoding="utf-8")),
        "uncertainty": json.loads((MP_MODELS / "market_price_uncertainty_contract_v2.json").read_text(encoding="utf-8")),
        "manifest": json.loads((MP_MODELS / "market_price_model_manifest_v2.json").read_text(encoding="utf-8")),
    }


@lru_cache(maxsize=1)
def _load_monthly_panel() -> pd.DataFrame:
    df = pd.read_parquet(MONTHLY_PARQUET)
    df["ym_idx"] = (df["year"] - 2016) * 12 + df["month"]
    return df


@lru_cache(maxsize=1)
def _load_crop_season_defaults() -> dict[str, str]:
    p = ROOT / "PHYSICAL_YIELD_TRAINING_DATASET_V2.parquet"
    if not p.exists():
        return {}
    df = pd.read_parquet(p, columns=["crop_id", "season_key"])
    return df.groupby("crop_id")["season_key"].agg(lambda s: s.mode().iloc[0]).to_dict()


def _snap_horizon(months: int) -> int:
    return min(SUPPORTED_HORIZONS, key=lambda h: abs(h - months))


def _add_months(d: date, months: int) -> date:
    y = d.year + (d.month - 1 + months) // 12
    m = (d.month - 1 + months) % 12 + 1
    day = min(d.day, calendar.monthrange(y, m)[1])
    return date(y, m, day)


def forecast_harvest_price(
    *,
    state: str,
    district: str | None = None,
    crop_id: str,
    season: str | None = None,
    decision_date: str | date | None = None,
    harvest_horizon_months: int | None = None,
    interval_level: int = 90,
) -> dict[str, Any]:
    """
    Forecast harvest-window wholesale mandi price (INR/Quintal) using causal
    historical monthly summaries up to decision_date.
    """
    sc = resolve_district_scope(state, district or "")
    state_key = sc["state_key"]
    district_key = (sorted(sc["district_candidates"])[0] if sc["match_status"] == "alias_matched" else sc["district_key"]) if district else None
    resolved_season = season or _load_crop_season_defaults().get(crop_id, "kharif")

    if decision_date is None:
        origin_dt = date.today()
    elif isinstance(decision_date, str):
        origin_dt = date.fromisoformat(decision_date)
    else:
        origin_dt = decision_date

    if harvest_horizon_months is not None:
        if harvest_horizon_months < 1 or harvest_horizon_months > 12:
            return {
                "crop_id": crop_id, "state": state_key, "district": district_key,
                "selected_market": None, "commodity": crop_id, "product_form": None,
                "forecast_origin": origin_dt.isoformat(),
                "harvest_window_start": None, "harvest_window_end": None,
                "forecast_horizon_days": None, "latest_observed_price": None,
                "latest_observation_date": None, "predicted_harvest_price": None,
                "lower_price_estimate": None, "upper_price_estimate": None,
                "price_unit": "INR/Quintal", "currency": "INR",
                "geographic_resolution": None, "model_version": "market_price_v2",
                "forecast_method": "unsupported", "evidence_support": "none",
                "freshness_status": "unknown", "prediction_status": "unsupported_horizon",
                "limitations": [f"Requested horizon {harvest_horizon_months}m is outside validated 1-12m support."],
            }
        h_months = _snap_horizon(int(harvest_horizon_months))
    else:
        h_months = SEASON_DEFAULT_HORIZON.get(resolved_season, 4)

    hw_center = _add_months(origin_dt, h_months)
    hw_start = date(hw_center.year, hw_center.month, 1)
    hw_end = date(hw_center.year, hw_center.month, calendar.monthrange(hw_center.year, hw_center.month)[1])
    horizon_days = (hw_center - origin_dt).days

    if crop_id in AMBIGUOUS_CROPS:
        return {
            "crop_id": crop_id, "state": state_key, "district": district_key,
            "selected_market": None, "commodity": crop_id, "product_form": "ambiguous",
            "forecast_origin": origin_dt.isoformat(),
            "harvest_window_start": hw_start.isoformat(), "harvest_window_end": hw_end.isoformat(),
            "forecast_horizon_days": horizon_days, "latest_observed_price": None,
            "latest_observation_date": None, "predicted_harvest_price": None,
            "lower_price_estimate": None, "upper_price_estimate": None,
            "price_unit": "INR/Quintal", "currency": "INR",
            "geographic_resolution": None, "model_version": "market_price_v2",
            "forecast_method": "excluded_ambiguous_mapping", "evidence_support": "ambiguous",
            "freshness_status": "excluded", "prediction_status": "unsupported_ambiguous_commodity",
            "limitations": [f"Commodity '{crop_id}' has an unresolved ambiguous market mapping and is excluded from numerical forecasting."],
        }

    mp = _load_monthly_panel()
    origin_ym_idx = (origin_dt.year - 2016) * 12 + origin_dt.month
    sub_st = mp[(mp["state_key"] == state_key) & (mp["crop_id"] == crop_id) & (mp["ym_idx"] <= origin_ym_idx)]

    geo_res = None
    series = pd.DataFrame()
    if district_key:
        sub_d = sub_st[sub_st["district_key"] == district_key].sort_values("ym_idx")
        if len(sub_d) >= 6:
            series = sub_d
            geo_res = "district"

    if series.empty and not sub_st.empty:
        series = sub_st.groupby(["year", "month", "ym_idx"], as_index=False).agg(
            median_price_inr_qtl=("median_price_inr_qtl", "median"),
            p10_price_inr_qtl=("p10_price_inr_qtl", "median"),
            p90_price_inr_qtl=("p90_price_inr_qtl", "median"),
            obs_count=("obs_count", "sum"),
            markets_reporting=("markets_reporting", "sum"),
        ).sort_values("ym_idx")
        if len(series) >= 3:
            geo_res = "state"

    if geo_res is None or series.empty:
        return {
            "crop_id": crop_id, "state": state_key, "district": district_key,
            "selected_market": None, "commodity": crop_id, "product_form": "whole_raw",
            "forecast_origin": origin_dt.isoformat(),
            "harvest_window_start": hw_start.isoformat(), "harvest_window_end": hw_end.isoformat(),
            "forecast_horizon_days": horizon_days, "latest_observed_price": None,
            "latest_observation_date": None, "predicted_harvest_price": None,
            "lower_price_estimate": None, "upper_price_estimate": None,
            "price_unit": "INR/Quintal", "currency": "INR",
            "geographic_resolution": "unavailable", "model_version": "market_price_v2",
            "forecast_method": "unavailable", "evidence_support": "none",
            "freshness_status": "unavailable", "prediction_status": "unavailable",
            "limitations": [f"No verified AGMARKNET monthly price history for {state_key}/{crop_id} up to {origin_dt.isoformat()}."],
        }

    # Build causal origin feature vector
    last_row = series.iloc[-1]
    last_ym = int(last_row["ym_idx"])
    last_yr, last_mo = int(last_row["year"]), int(last_row["month"])
    last_obs_dt = date(last_yr, last_mo, min(21, calendar.monthrange(last_yr, last_mo)[1]) if (last_yr == 2026 and last_mo == 4) else calendar.monthrange(last_yr, last_mo)[1])
    stale_months = max(0, origin_ym_idx - last_ym)

    ym_map = dict(zip(series["ym_idx"], series["median_price_inr_qtl"]))
    last_p = float(last_row["median_price_inr_qtl"])

    def lag_at(off: int) -> float:
        return float(ym_map.get(last_ym - off, np.nan))

    r3 = float(series["median_price_inr_qtl"].tail(3).median())
    r6 = float(series["median_price_inr_qtl"].tail(6).median())
    r12 = float(series["median_price_inr_qtl"].tail(12).median())
    r6_sd = float(series["median_price_inr_qtl"].tail(6).std()) if len(series) >= 2 else np.nan
    r12_sd = float(series["median_price_inr_qtl"].tail(12).std()) if len(series) >= 2 else np.nan
    r12_mean = float(series["median_price_inr_qtl"].tail(12).mean())

    st_at_last = sub_st[sub_st["ym_idx"] == last_ym]
    st_p = float(st_at_last["median_price_inr_qtl"].median()) if not st_at_last.empty else last_p
    st_r3 = float(sub_st[sub_st["ym_idx"] >= last_ym - 2]["median_price_inr_qtl"].median()) if not sub_st.empty else last_p
    st_dist_cnt = int(st_at_last["district_key"].nunique()) if not st_at_last.empty else 1

    target_ym_idx = origin_ym_idx + h_months
    snaive_p = float(ym_map.get(target_ym_idx - 12, np.nan))

    l3 = lag_at(3)
    trend_3m = (last_p - l3) / max(l3, 1.0) if np.isfinite(l3) else np.nan
    cv_12m = r12_sd / max(r12_mean, 1.0) if np.isfinite(r12_sd) else np.nan
    spread = (float(last_row["p90_price_inr_qtl"]) - float(last_row["p10_price_inr_qtl"])) / max(last_p, 1.0)

    bundle = _load_price_bundle()
    schema = bundle["schema"]
    row_dict = {
        "log_last_price": np.log1p(last_p),
        "lag1m_price": lag_at(1),
        "lag2m_price": lag_at(2),
        "lag3m_price": l3,
        "lag6m_price": lag_at(6),
        "lag12m_price": lag_at(12),
        "log_roll3m_median": np.log1p(r3),
        "log_roll6m_median": np.log1p(r6),
        "log_roll12m_median": np.log1p(r12),
        "log_seasonal_naive": np.log1p(snaive_p) if np.isfinite(snaive_p) else np.nan,
        "price_trend_3m": trend_3m,
        "month": int(last_mo),
        "horizon_months": int(h_months),
        "target_month": int(hw_center.month),
        "target_sin": float(np.sin(hw_center.month * 2.0 * np.pi / 12.0)),
        "target_cos": float(np.cos(hw_center.month * 2.0 * np.pi / 12.0)),
        "roll6m_std": r6_sd,
        "roll12m_std": r12_sd,
        "price_cv_12m": cv_12m,
        "intra_month_spread_ratio": spread,
        "log_state_price": np.log1p(st_p),
        "state_roll3m_median": st_r3,
        "state_districts_reporting": st_dist_cnt,
        "obs_count": int(last_row["obs_count"]),
        "markets_reporting": int(last_row["markets_reporting"]),
        "hist_obs_months": int(len(series)),
        "state_key": state_key,
        "crop_id": crop_id,
    }
    X = pd.DataFrame([row_dict])[schema["numeric_features"] + schema["categorical_features"]]
    pred_log = float(bundle["model"].predict(X)[0])
    pred_price = max(0.0, float(np.expm1(pred_log)))

    bname = "short_1_3m" if h_months <= 3 else ("medium_4_6m" if h_months <= 6 else "long_9_12m")
    q_key = "q80" if interval_level == 80 else "q90"
    q = float(bundle["uncertainty"]["quantiles"][bname][q_key])
    lo_price = max(0.0, float(np.expm1(max(0.0, pred_log - q))))
    hi_price = max(0.0, float(np.expm1(pred_log + q)))

    limitations = ["Wholesale mandi reference price (unweighted monthly median); arrival quantities unavailable; not a guaranteed farm-gate price."]
    if geo_res == "state":
        limitations.append("District-level history insufficient (<6 months); fell back to state-level monthly median series.")
    if crop_id in CONDITIONAL_CROPS:
        limitations.append("Conditional financial compatibility: product-form/unit mismatch with physical production unit.")

    if stale_months > 3:
        fresh_status = f"stale_{stale_months}m_gap"
        pred_status = "stale_archive_forecast"
        limitations.append(f"Archive ends {last_obs_dt.isoformat()} ({stale_months} months before {origin_dt.isoformat()}); treat as historical research forecast, not live operational pricing.")
    else:
        fresh_status = "fresh"
        pred_status = "verified_historical_forecast" if origin_dt <= date(2026, 4, 21) else "operational_forecast"

    return {
        "crop_id": crop_id,
        "state": state_key,
        "district": district_key,
        "selected_market": f"{district_key or state_key}_mandi_aggregate",
        "commodity": crop_id,
        "product_form": "whole_raw",
        "forecast_origin": origin_dt.isoformat(),
        "harvest_window_start": hw_start.isoformat(),
        "harvest_window_end": hw_end.isoformat(),
        "forecast_horizon_days": int(horizon_days),
        "latest_observed_price": round(last_p, 2),
        "latest_observation_date": last_obs_dt.isoformat(),
        "predicted_harvest_price": round(pred_price, 2),
        "lower_price_estimate": round(lo_price, 2),
        "upper_price_estimate": round(hi_price, 2),
        "price_unit": "INR/Quintal",
        "currency": "INR",
        "geographic_resolution": geo_res,
        "model_version": "market_price_v2",
        "forecast_method": "ExtraTreesRegressor_log1p_multihorizon",
        "evidence_support": f"{len(series)}_months_history",
        "freshness_status": fresh_status,
        "prediction_status": pred_status,
        "limitations": limitations,
    }
