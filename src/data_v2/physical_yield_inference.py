"""
Phase 3C: Research-Only Acreage-Aware Physical Yield & Production Inference.
Not connected to the deployed A0-A6 / ADIE-1 recommendation engine.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import resolve_district_scope

ROOT = Path(__file__).resolve().parents[2]
PY_MODELS = ROOT / "models" / "crop_recommender_v2" / "physical_yield"
ACRE_TO_HA = 0.40468564224

SEASON_MAP = {
    "kharif": "kharif",
    "autumn": "kharif",
    "rabi": "rabi",
    "winter": "rabi",
    "summer": "summer",
    "whole_year": "whole_year",
    "whole year": "whole_year",
}


@lru_cache(maxsize=1)
def _load_bundle() -> dict[str, Any]:
    return {
        "full_model": joblib.load(PY_MODELS / "physical_yield_model_v2.joblib"),
        "cold_model": joblib.load(PY_MODELS / "physical_yield_coldstart_model_v2.joblib"),
        "schema": json.loads((PY_MODELS / "physical_yield_feature_schema_v2.json").read_text(encoding="utf-8")),
        "uncertainty": json.loads((PY_MODELS / "physical_yield_uncertainty_contract_v2.json").read_text(encoding="utf-8")),
        "crop_support": json.loads((PY_MODELS / "physical_yield_crop_support_v2.json").read_text(encoding="utf-8")),
        "fin_df": pd.read_csv(ROOT / "FINANCIAL_READINESS_VERIFIED.csv") if (ROOT / "FINANCIAL_READINESS_VERIFIED.csv").exists() else pd.DataFrame(),
    }


@lru_cache(maxsize=1)
def _load_feature_store() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "PHYSICAL_YIELD_TRAINING_DATASET_V2.parquet")


def _financial_compatibility(fin_df: pd.DataFrame, state_key: str, crop_id: str) -> dict[str, Any]:
    if fin_df.empty:
        return {"status": "unknown", "compatible": False}
    sub = fin_df[(fin_df["crop_id"] == crop_id) & (fin_df["state_id"] == state_key)]
    if sub.empty:
        sub_c = fin_df[fin_df["crop_id"] == crop_id]
        if sub_c.empty:
            return {"status": "no_cost_or_price_record", "compatible": False}
        statuses = sorted(set(sub_c["readiness_classification"].astype(str)))
        return {"status": f"crop_level_only:{','.join(statuses)}", "compatible": "Unit-compatible financial research readiness" in statuses}
    st = str(sub.iloc[0]["readiness_classification"])
    return {"status": st, "compatible": st == "Unit-compatible financial research readiness"}


def estimate_physical_yield_and_production(
    *,
    state: str,
    district: str,
    crop_id: str,
    season: str = "kharif",
    land_area_acres: float | None = None,
    land_area_hectares: float | None = None,
    as_of_year: int = 2022,
) -> dict[str, Any]:
    """
    Estimate physical crop yield per hectare and acreage-scaled total production
    with split-conformal 80% and 90% prediction intervals.
    """
    if land_area_hectares is not None:
        area_ha = float(land_area_hectares)
        area_acres = area_ha / ACRE_TO_HA
    elif land_area_acres is not None:
        area_acres = float(land_area_acres)
        area_ha = area_acres * ACRE_TO_HA
    else:
        raise ValueError("Either land_area_acres or land_area_hectares must be provided.")

    if not np.isfinite(area_ha) or area_ha <= 0:
        raise ValueError("Land area must be a positive finite number.")

    bundle = _load_bundle()
    crop_info = bundle["crop_support"].get(crop_id)
    sc = resolve_district_scope(state, district)
    state_key = sc["state_key"]
    district_key = sorted(sc["district_candidates"])[0] if sc["match_status"] == "alias_matched" else sc["district_key"]
    season_key = SEASON_MAP.get(season.strip().lower(), season.strip().lower())
    fin_compat = _financial_compatibility(bundle["fin_df"], state_key, crop_id)

    if not crop_info or not crop_info.get("supported", False):
        reason = crop_info.get("reason", "unknown_crop") if crop_info else "unknown_crop"
        return {
            "crop_id": crop_id,
            "canonical_crop_name": crop_info.get("canonical_crop_name", crop_id) if crop_info else crop_id,
            "state_key": state_key,
            "district_key": district_key,
            "season_key": season_key,
            "land_area_acres": round(area_acres, 4),
            "land_area_hectares": round(area_ha, 4),
            "yield_supported": False,
            "prediction_mode": "unsupported",
            "predicted_yield_per_hectare": None,
            "yield_unit": None,
            "estimated_total_production": None,
            "production_unit": None,
            "interval_80_yield_per_ha": None,
            "interval_90_yield_per_ha": None,
            "interval_80_total_production": None,
            "interval_90_total_production": None,
            "evidence_freshness_years": None,
            "regional_climate_completeness": None,
            "financial_unit_compatibility": fin_compat,
            "confidence_tier": "Unsupported",
            "limitations": [f"Physical yield prediction unsupported: {reason}"],
        }

    fs = _load_feature_store()
    sub = fs[
        (fs["canon_state"] == state_key)
        & (fs["canon_district"] == district_key)
        & (fs["crop_id"] == crop_id)
        & (fs["season_key"] == season_key)
        & (fs["Crop_Year"] <= as_of_year)
    ].sort_values("Crop_Year")

    limitations: list[str] = []
    if not sub.empty:
        row = sub.iloc[-1:].copy()
        has_hist = bool(pd.notna(row.iloc[0]["lag1_yield_per_ha"]) and int(row.iloc[0]["prior_obs_count"]) > 0)
    else:
        # Cold-start fallback: construct row from state-season-crop or global crop stats
        sub_st = fs[
            (fs["canon_state"] == state_key)
            & (fs["crop_id"] == crop_id)
            & (fs["season_key"] == season_key)
            & (fs["Crop_Year"] <= as_of_year)
        ].sort_values("Crop_Year")
        if not sub_st.empty:
            row = sub_st.iloc[-1:].copy()
            row["canon_district"] = district_key
            limitations.append("District-crop-season history unavailable; routed to cold-start model with state-crop-season prior.")
        else:
            sub_cr = fs[(fs["crop_id"] == crop_id) & (fs["Crop_Year"] <= as_of_year)].sort_values("Crop_Year")
            row = sub_cr.iloc[-1:].copy()
            row["canon_state"] = state_key
            row["canon_district"] = district_key
            row["season_key"] = season_key
            limitations.append("State-crop-season history unavailable; routed to cold-start model with national crop prior.")
        has_hist = False

    schema = bundle["schema"]
    unc = bundle["uncertainty"]
    if has_hist:
        mode = "full_history"
        cols = schema["full_numeric_features"] + schema["categorical_features"]
        pred_log = float(bundle["full_model"].predict(row[cols])[0])
        q80 = float(unc["full_history"]["q80"])
        q90 = float(unc["full_history"]["q90"])
        conf_tier = "High (District History)" if int(row.iloc[0]["prior_obs_count"]) >= 5 else "Medium (Sparse District History)"
    else:
        mode = "cold_start"
        cols = schema["coldstart_numeric_features"] + schema["categorical_features"]
        pred_log = float(bundle["cold_model"].predict(row[cols])[0])
        q80 = float(unc["cold_start"]["q80"])
        q90 = float(unc["cold_start"]["q90"])
        conf_tier = "Low-Medium (Cold-Start Regional)"

    scale = max(float(crop_info["train_crop_std_log"]), float(unc.get("scale_floor", 0.15)))
    pred_yield = max(0.0, float(np.expm1(pred_log)))
    total_prod = pred_yield * area_ha

    def _interval(q: float) -> tuple[list[float], list[float]]:
        lo_y = max(0.0, float(np.expm1(max(0.0, pred_log - q * scale))))
        hi_y = max(0.0, float(np.expm1(pred_log + q * scale)))
        return [round(lo_y, 4), round(hi_y, 4)], [round(lo_y * area_ha, 4), round(hi_y * area_ha, 4)]

    i80_y, i80_p = _interval(q80)
    i90_y, i90_p = _interval(q90)

    freshness = float(row.iloc[0]["years_since_last_yield"]) if pd.notna(row.iloc[0]["years_since_last_yield"]) else None
    clim_cov = float(row.iloc[0]["seas_rain_cov_prior"]) if pd.notna(row.iloc[0]["seas_rain_cov_prior"]) else None

    if not fin_compat["compatible"]:
        limitations.append(f"Financial compatibility warning: {fin_compat['status']}")

    return {
        "crop_id": crop_id,
        "canonical_crop_name": crop_info["canonical_crop_name"],
        "state_key": state_key,
        "district_key": district_key,
        "season_key": season_key,
        "land_area_acres": round(area_acres, 4),
        "land_area_hectares": round(area_ha, 4),
        "yield_supported": True,
        "prediction_mode": mode,
        "predicted_yield_per_hectare": round(pred_yield, 4),
        "yield_unit": crop_info["yield_unit"],
        "estimated_total_production": round(total_prod, 4),
        "production_unit": crop_info["production_unit"],
        "interval_80_yield_per_ha": i80_y,
        "interval_90_yield_per_ha": i90_y,
        "interval_80_total_production": i80_p,
        "interval_90_total_production": i90_p,
        "evidence_freshness_years": freshness,
        "regional_climate_completeness": round(clim_cov, 4) if clim_cov is not None else None,
        "financial_unit_compatibility": fin_compat,
        "confidence_tier": conf_tier,
        "limitations": limitations,
    }
