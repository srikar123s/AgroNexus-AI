"""
Phase 5B Checkpoints 3-4: Regional Irrigation & Corrected CGWB Groundwater Intelligence.
Enforces strict availability_date <= as_of_date filtering and never conflates
regional statistics with confirmed plot-level irrigation access.
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
IRR_SRC_PATH = ROOT / "data" / "processed_v2" / "water" / "irrigation_source_district.parquet"
IRR_CRP_PATH = ROOT / "data" / "processed_v2" / "water" / "irrigation_crop_district.parquet"
GW_CORR_PATH = ROOT / "models" / "crop_recommender_v2" / "water" / "groundwater_district_2025_corrected.parquet"


@lru_cache(maxsize=1)
def _load_irr_source() -> pd.DataFrame:
    df = pd.read_parquet(IRR_SRC_PATH)
    df["avail_dt"] = pd.to_datetime(df["availability_date"], errors="coerce").dt.date
    return df


@lru_cache(maxsize=1)
def _load_irr_crop() -> pd.DataFrame:
    df = pd.read_parquet(IRR_CRP_PATH)
    df["avail_dt"] = pd.to_datetime(df["availability_date"], errors="coerce").dt.date
    return df


@lru_cache(maxsize=1)
def _load_gw_corrected() -> pd.DataFrame:
    df = pd.read_parquet(GW_CORR_PATH)
    df["avail_dt"] = pd.to_datetime(df["availability_date"], errors="coerce").dt.date
    return df


def get_regional_irrigation_evidence(
    *,
    state_key: str,
    district_key: str,
    crop_id: str,
    season: str,
    as_of_date: date,
) -> dict[str, Any]:
    src = _load_irr_source()
    sub_s = src[
        (src["state_key"] == state_key)
        & (src["district_key"] == district_key)
        & (~src["is_provisional"])
        & (src["avail_dt"].notna())
        & (src["avail_dt"] <= as_of_date)
    ].sort_values("agricultural_year")

    source_dist = None
    net_irr_ha = None
    gross_irr_ha = None
    src_year = None
    if not sub_s.empty:
        r = sub_s.iloc[-1]
        src_year = str(r["agricultural_year"])
        net_irr_ha = float(r["net_irrigated_area_ha"]) if pd.notna(r["net_irrigated_area_ha"]) else None
        gross_irr_ha = float(r["gross_irrigated_area_ha"]) if pd.notna(r["gross_irrigated_area_ha"]) else None
        if net_irr_ha and net_irr_ha > 0:
            source_dist = {
                "agricultural_year": src_year,
                "canal_share": round(float(r["net_canal_total_ha"] or 0.0) / net_irr_ha, 4),
                "tank_share": round(float(r["net_tank_ha"] or 0.0) / net_irr_ha, 4),
                "tubewell_share": round(float(r["net_tubewell_ha"] or 0.0) / net_irr_ha, 4),
                "other_well_share": round(float(r["net_other_well_ha"] or 0.0) / net_irr_ha, 4),
                "other_source_share": round(float(r["net_other_source_ha"] or 0.0) / net_irr_ha, 4),
            }

    crp = _load_irr_crop()
    sub_c = crp[
        (crp["state_key"] == state_key)
        & (crp["district_key"] == district_key)
        & (crp["crop_id"] == crop_id)
        & (~crp["is_provisional"])
        & (crp["avail_dt"].notna())
        & (crp["avail_dt"] <= as_of_date)
    ].sort_values("agricultural_year")

    crop_irr_ha = float(sub_c.iloc[-1]["crop_irrigated_area_ha"]) if not sub_c.empty and pd.notna(sub_c.iloc[-1]["crop_irrigated_area_ha"]) else None
    crop_irr_yr = str(sub_c.iloc[-1]["agricultural_year"]) if not sub_c.empty else None

    # Compatible net_sown_area / gross_cropped_area / crop_total_area denominators are absent in DES LUS irrigation tables
    return {
        "regional_net_irrigated_area_ha": net_irr_ha,
        "regional_gross_irrigated_area_ha": gross_irr_ha,
        "regional_net_irrigation_coverage": None,
        "regional_gross_irrigation_coverage": None,
        "crop_irrigated_area_ha": crop_irr_ha,
        "crop_specific_irrigation_coverage": None,
        "irrigation_source_distribution": source_dist,
        "irrigation_source_year": src_year,
        "crop_irrigation_year": crop_irr_yr,
        "denominator_limitation": "DES LUS irrigation tables provide irrigated hectares without compatible net_sown_area or gross_cropped_area denominators; coverage ratios kept null.",
    }


def get_groundwater_evidence(
    *,
    state_key: str,
    district_key: str,
    as_of_date: date,
) -> dict[str, Any]:
    gw = _load_gw_corrected()
    sub = gw[
        (gw["state_key"] == state_key)
        & (gw["district_key"] == district_key)
        & (gw["avail_dt"].notna())
        & (gw["avail_dt"] <= as_of_date)
    ]
    if sub.empty:
        return {
            "available": False,
            "groundwater_extraction_stage": None,
            "groundwater_assessment_status": None,
            "total_annual_recharge_ham": None,
            "annual_extractable_resource_ham": None,
            "total_annual_extraction_ham": None,
            "extraction_irrigation_ham": None,
            "assessment_year": None,
        }

    r = sub.iloc[0]
    return {
        "available": True,
        "groundwater_extraction_stage": float(r["stage_of_extraction_pct"]),
        "groundwater_assessment_status": str(r["assessment_category"]),
        "total_annual_recharge_ham": float(r["total_annual_recharge"]),
        "annual_extractable_resource_ham": float(r["annual_extractable_resource"]),
        "total_annual_extraction_ham": float(r["total_annual_extraction"]),
        "extraction_irrigation_ham": float(r["extraction_irrigation"]),
        "assessment_year": int(r["assessment_year"]),
        "unit": "Ham",
    }
