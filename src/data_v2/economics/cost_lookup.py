"""
Phase 4A: Geographical and As-Of-Date Cultivation Cost Lookup Service.
Enforces strict hierarchy (district-crop-season -> district-crop ->
state-crop-season -> state-crop-annual -> unavailable) and strict
availability_date <= as_of_date temporal filtering.
"""
from __future__ import annotations

import re
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from src.preprocessing import resolve_district_scope

ROOT = Path(__file__).resolve().parents[3]
COSTS_PARQUET = ROOT / "data" / "processed_v2" / "economics" / "cultivation_costs.parquet"

VALID_TOTAL_CONCEPTS = {"A1", "A2", "A2+FL", "B1", "B2", "C1", "C2", "C2_Revised", "C3", "Annuity"}


@lru_cache(maxsize=1)
def load_cultivation_costs() -> pd.DataFrame:
    df = pd.read_parquet(COSTS_PARQUET)
    df["avail_dt"] = pd.to_datetime(df["availability_date"], errors="coerce").dt.date
    return df


def lookup_cultivation_cost(
    *,
    state: str,
    crop_id: str,
    district: str | None = None,
    season: str | None = None,
    cost_concept: str = "A2",
    unit: str = "INR/Hectare",
    as_of_date: str | date | None = None,
) -> dict[str, Any]:
    """
    Look up all temporally eligible cultivation cost observations using the
    5-tier geographic hierarchy without cross-state or national fallback.
    """
    if cost_concept not in VALID_TOTAL_CONCEPTS:
        raise ValueError(f"Unsupported total cost_concept '{cost_concept}'. Use one of {sorted(VALID_TOTAL_CONCEPTS)}.")

    df = load_cultivation_costs()
    sc = resolve_district_scope(state, district or "")
    state_key = sc["state_key"]
    district_key = (sorted(sc["district_candidates"])[0] if sc["match_status"] == "alias_matched" else sc["district_key"]) if district else None
    season_key = re.sub(r"[^a-z0-9_]", "", season.strip().lower()) if season else None

    if as_of_date is None:
        cutoff = date.today()
    elif isinstance(as_of_date, str):
        cutoff = date.fromisoformat(as_of_date)
    else:
        cutoff = as_of_date

    sub = df[
        (df["state_key"] == state_key)
        & (df["crop_id"] == crop_id)
        & (df["cost_concept"] == cost_concept)
        & (df["original_cost_unit"] == unit)
        & (df["avail_dt"].notna())
        & (df["avail_dt"] <= cutoff)
    ].copy()

    if sub.empty:
        return {
            "found": False,
            "state_key": state_key,
            "district_key": district_key,
            "crop_id": crop_id,
            "season_key": season_key,
            "cost_concept": cost_concept,
            "unit": unit,
            "as_of_date": cutoff.isoformat(),
            "hierarchy_level": "unavailable",
            "geographic_resolution": None,
            "observations": [],
            "latest": None,
            "limitations": [f"No {cost_concept} ({unit}) cost record available for {state_key}/{crop_id} as of {cutoff.isoformat()}."],
        }

    # Hierarchy checks:
    # 1. district-crop-season
    # 2. district-crop
    # 3. state-crop-season
    # 4. state-crop-annual
    chosen = pd.DataFrame()
    level = "unavailable"
    if district_key and season_key:
        c1 = sub[(sub["district_key"] == district_key) & (sub["season"] == season_key)]
        if not c1.empty:
            chosen, level = c1, "district_crop_season"
    if chosen.empty and district_key:
        c2 = sub[(sub["district_key"] == district_key) & (sub["season"].isna())]
        if not c2.empty:
            chosen, level = c2, "district_crop"
    if chosen.empty and season_key:
        c3 = sub[(sub["district_key"].isna()) & (sub["season"] == season_key)]
        if not c3.empty:
            chosen, level = c3, "state_crop_season"
    if chosen.empty:
        c4 = sub[(sub["district_key"].isna()) & (sub["season"].isna())]
        if not c4.empty:
            chosen, level = c4, "state_crop_annual"

    if chosen.empty:
        return {
            "found": False,
            "state_key": state_key,
            "district_key": district_key,
            "crop_id": crop_id,
            "season_key": season_key,
            "cost_concept": cost_concept,
            "unit": unit,
            "as_of_date": cutoff.isoformat(),
            "hierarchy_level": "unavailable",
            "geographic_resolution": None,
            "observations": [],
            "latest": None,
            "limitations": [f"No compatible geographic level found for {state_key}/{crop_id} as of {cutoff.isoformat()}."],
        }

    chosen = chosen.sort_values("agricultural_year")
    obs = chosen[
        [
            "agricultural_year",
            "original_cost_value",
            "original_cost_unit",
            "cost_inr_per_hectare",
            "cost_inr_per_acre",
            "geographic_level",
            "estimate_type",
            "source_name",
            "publication_date",
            "availability_date",
        ]
    ].to_dict("records")

    latest = obs[-1]
    latest_yr_end = int(latest["agricultural_year"].split("-")[0]) + 1
    freshness_years = max(0, cutoff.year - latest_yr_end)

    limitations = []
    if level == "state_crop_annual":
        limitations.append("State-level annual DES estimate only; district-level and season-level cost granularity is unavailable.")
    if freshness_years >= 2:
        limitations.append(f"Stale historical cost observation ({latest['agricultural_year']}, published {latest['publication_date']}); {freshness_years} years old relative to {cutoff.isoformat()}.")

    return {
        "found": True,
        "state_key": state_key,
        "district_key": district_key,
        "crop_id": crop_id,
        "season_key": season_key,
        "cost_concept": cost_concept,
        "unit": unit,
        "as_of_date": cutoff.isoformat(),
        "hierarchy_level": level,
        "geographic_resolution": latest["geographic_level"],
        "freshness_years": freshness_years,
        "observations": obs,
        "latest": latest,
        "limitations": limitations,
    }


def lookup_itemized_components(
    *,
    state: str,
    crop_id: str,
    agricultural_year: str,
    unit: str = "INR/Hectare",
    as_of_date: str | date | None = None,
) -> list[dict[str, Any]]:
    """Return itemized expenditure components without double-counting subtotals."""
    df = load_cultivation_costs()
    state_key = resolve_district_scope(state, "").get("state_key")
    cutoff = date.today() if as_of_date is None else (date.fromisoformat(as_of_date) if isinstance(as_of_date, str) else as_of_date)

    sub = df[
        (df["state_key"] == state_key)
        & (df["crop_id"] == crop_id)
        & (df["agricultural_year"] == agricultural_year)
        & (df["cost_concept"] == "Itemized")
        & (df["original_cost_unit"] == unit)
        & (df["avail_dt"].notna())
        & (df["avail_dt"] <= cutoff)
    ]
    return sub[["cost_component", "original_cost_value", "cost_inr_per_hectare", "cost_inr_per_acre"]].to_dict("records")
