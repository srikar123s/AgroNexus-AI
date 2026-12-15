"""
Phase 4A: Research-Only Acreage-Aware Cultivation Cost Estimation Interface.
Not connected to the deployed A0-A6 / ADIE-1 recommendation engine.
"""
from __future__ import annotations

import json
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_v2.economics.cost_lookup import lookup_cultivation_cost

ROOT = Path(__file__).resolve().parents[3]
REPLAY_STATS_PATH = ROOT / "models" / "crop_recommender_v2" / "economics" / "cost" / "replay_stats.json"
ACRE_TO_HA = 0.40468564224
CONDITIONAL_CROPS = {"rice", "cottonlint", "jute", "coconut"}


@lru_cache(maxsize=1)
def _load_replay_stats() -> dict[str, Any]:
    if REPLAY_STATS_PATH.exists():
        return json.loads(REPLAY_STATS_PATH.read_text(encoding="utf-8"))
    return {}


@lru_cache(maxsize=1)
def _load_crop_season_defaults() -> dict[str, str]:
    p = ROOT / "PHYSICAL_YIELD_TRAINING_DATASET_V2.parquet"
    if not p.exists():
        return {}
    df = pd.read_parquet(p, columns=["crop_id", "season_key"])
    return df.groupby("crop_id")["season_key"].agg(lambda s: s.mode().iloc[0]).to_dict()


def estimate_cultivation_cost(
    *,
    state: str,
    district: str | None = None,
    crop_id: str,
    season: str | None = None,
    land_area_acres: float | None = None,
    land_area_hectares: float | None = None,
    as_of_date: str | date | None = None,
    cost_concept: str = "A2",
    unit: str = "INR/Hectare",
) -> dict[str, Any]:
    """
    Estimate cultivation cost for a state/district/crop/area using verified
    historical DES records without fabricating missing or present-day adjusted costs.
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

    resolved_season = season or _load_crop_season_defaults().get(crop_id)
    lkp = lookup_cultivation_cost(
        state=state,
        crop_id=crop_id,
        district=district,
        season=resolved_season,
        cost_concept=cost_concept,
        unit=unit,
        as_of_date=as_of_date,
    )

    if not lkp["found"]:
        return {
            "crop_id": crop_id,
            "state": lkp["state_key"],
            "district": lkp["district_key"],
            "season": resolved_season,
            "land_area_acres": round(area_acres, 4),
            "land_area_hectares": round(area_ha, 4),
            "cost_concept": cost_concept,
            "historical_cost_per_hectare": None,
            "historical_cost_per_acre": None,
            "historical_observation_year": None,
            "adjusted_cost_per_hectare": None,
            "adjusted_cost_per_acre": None,
            "estimated_total_cost": None,
            "estimated_cost_lower": None,
            "estimated_cost_upper": None,
            "estimate_type": "unavailable",
            "adjustment_method": "none",
            "adjustment_factor": None,
            "geographic_resolution": None,
            "publication_date": None,
            "source": None,
            "evidence_freshness": None,
            "uncertainty_status": "uncertainty_unavailable",
            "cost_estimation_status": "unavailable",
            "limitations": lkp["limitations"],
        }

    latest = lkp["latest"]
    cost_ha = float(latest["cost_inr_per_hectare"]) if latest["cost_inr_per_hectare"] is not None else None
    cost_acre = float(latest["cost_inr_per_acre"]) if latest["cost_inr_per_acre"] is not None else None

    if cost_ha is None or not np.isfinite(cost_ha) or cost_ha < 0:
        return {
            "crop_id": crop_id,
            "state": lkp["state_key"],
            "district": lkp["district_key"],
            "season": resolved_season,
            "land_area_acres": round(area_acres, 4),
            "land_area_hectares": round(area_ha, 4),
            "cost_concept": cost_concept,
            "historical_cost_per_hectare": None,
            "historical_cost_per_acre": None,
            "historical_observation_year": latest["agricultural_year"],
            "adjusted_cost_per_hectare": None,
            "adjusted_cost_per_acre": None,
            "estimated_total_cost": None,
            "estimated_cost_lower": None,
            "estimated_cost_upper": None,
            "estimate_type": "incompatible_unit",
            "adjustment_method": "none",
            "adjustment_factor": None,
            "geographic_resolution": latest["geographic_level"],
            "publication_date": latest["publication_date"],
            "source": latest["source_name"],
            "evidence_freshness": lkp["freshness_years"],
            "uncertainty_status": "uncertainty_unavailable",
            "cost_estimation_status": "unit_incompatible",
            "limitations": lkp["limitations"] + [f"Unit '{latest['original_cost_unit']}' cannot be scaled per hectare."],
        }

    total_hist = cost_ha * area_ha
    replay = _load_replay_stats().get(cost_concept)
    if replay and "rel_err_p80" in replay:
        band = float(replay["rel_err_p80"])
        lo = max(0.0, total_hist * (1.0 - band))
        hi = total_hist * (1.0 + band)
        unc_status = "historical_yoy_replay_p80_approx"
    else:
        lo, hi = None, None
        unc_status = "uncertainty_unavailable"

    limitations = list(lkp["limitations"])
    limitations.append("Linear acreage scaling applied to state-level per-hectare average cost (fixed vs variable scale effects approximate).")
    if crop_id in CONDITIONAL_CROPS:
        limitations.append("Financial compatibility warning: crop is conditional for revenue pairing due to market product-form/unit mismatch.")

    fresh_yrs = lkp["freshness_years"]
    est_status = "stale_historical_state_annual" if fresh_yrs >= 2 else "verified_historical_state_annual"

    return {
        "crop_id": crop_id,
        "state": lkp["state_key"],
        "district": lkp["district_key"],
        "season": resolved_season,
        "land_area_acres": round(area_acres, 4),
        "land_area_hectares": round(area_ha, 4),
        "cost_concept": cost_concept,
        "historical_cost_per_hectare": round(cost_ha, 2),
        "historical_cost_per_acre": round(cost_acre, 2) if cost_acre is not None else round(cost_ha * ACRE_TO_HA, 2),
        "historical_observation_year": latest["agricultural_year"],
        "adjusted_cost_per_hectare": None,
        "adjusted_cost_per_acre": None,
        "estimated_total_cost": round(total_hist, 2),
        "estimated_cost_lower": round(lo, 2) if lo is not None else None,
        "estimated_cost_upper": round(hi, 2) if hi is not None else None,
        "estimate_type": "verified_historical_cost",
        "adjustment_method": "none_stale_evidence_preserved",
        "adjustment_factor": None,
        "geographic_resolution": latest["geographic_level"],
        "publication_date": latest["publication_date"],
        "source": latest["source_name"],
        "evidence_freshness": fresh_yrs,
        "uncertainty_status": unc_status,
        "cost_estimation_status": est_status,
        "limitations": limitations,
    }
