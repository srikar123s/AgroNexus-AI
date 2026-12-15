"""
Phase 5B Checkpoint 7: Combined Crop Water & Irrigation Research Interface.
Not connected to the deployed A0-A6 / ADIE-1 recommendation engine.
"""
from __future__ import annotations

from datetime import date
from typing import Any, Callable

import numpy as np

from src.data_v2.water.crop_water_demand import (
    ACRE_TO_HA,
    compute_water_demand_and_volumes,
    estimate_growth_stage_and_kc,
)
from src.data_v2.water.irrigation_groundwater import (
    get_groundwater_evidence,
    get_regional_irrigation_evidence,
)
from src.data_v2.weather.weather_inference import get_crop_weather_evidence


def get_crop_water_evidence(
    *,
    state: str,
    district: str,
    crop_id: str,
    decision_date: str | date | None = None,
    land_area_acres: float = 1.0,
    season: str | None = None,
    today_date: date | None = None,
    fetch_fn: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Combine Phase 5A weather/ET0, FAO-56 growth-stage Kc, DES regional irrigation,
    and corrected CGWB 2025 groundwater evidence with strict as_of_date filtering.
    """
    if not np.isfinite(land_area_acres) or land_area_acres <= 0:
        raise ValueError("land_area_acres must be a positive finite number.")

    dt = date.today() if decision_date is None else (date.fromisoformat(decision_date) if isinstance(decision_date, str) else decision_date)
    area_ha = float(land_area_acres) * ACRE_TO_HA

    w_ev = get_crop_weather_evidence(
        state=state,
        district=district,
        crop_id=crop_id,
        decision_date=dt,
        season=season,
        today_date=today_date,
        fetch_fn=fetch_fn,
    )
    st_key = w_ev["canonical_state_id"]
    dist_key = w_ev["canonical_district_id"]
    res_season = w_ev["season"]

    pw = w_ev.get("estimated_planting_window")
    plant_start = date.fromisoformat(pw["start"]) if pw and pw.get("start") else None

    kc_info = estimate_growth_stage_and_kc(crop_id=crop_id, decision_date=dt, planting_start=plant_start)
    stf = w_ev.get("short_term_forecast") or {}
    et0_7d = stf.get("cumulative_et0_mm")
    precip_7d = stf.get("cumulative_precipitation_mm")

    dem = compute_water_demand_and_volumes(
        kc=kc_info["crop_coefficient"],
        et0_7d_mm=et0_7d,
        precip_7d_mm=precip_7d,
        area_ha=area_ha,
    )
    irr = get_regional_irrigation_evidence(
        state_key=st_key,
        district_key=dist_key,
        crop_id=crop_id,
        season=res_season,
        as_of_date=dt,
    )
    gw = get_groundwater_evidence(
        state_key=st_key,
        district_key=dist_key,
        as_of_date=dt,
    )

    missing = []
    if not kc_info["supported"]:
        missing.append("fao56_crop_parameters")
    if et0_7d is None:
        missing.append("short_term_et0_forecast")
    if irr["regional_net_irrigated_area_ha"] is None:
        missing.append("regional_irrigation")
    if not gw["available"]:
        missing.append("groundwater_assessment")
    missing.extend(["soil_available_water_capacity", "plot_level_irrigation_access", "full_season_et0"])

    if not kc_info["supported"]:
        status = "unsupported_crop_parameters"
    elif gw.get("groundwater_assessment_status") in ("Critical", "Over-Exploited"):
        status = "regional_groundwater_stress"
    elif dem["potential_water_deficit_mm"] is not None and dem["potential_water_deficit_mm"] > 0:
        status = "potential_water_deficit"
    elif dem["potential_water_deficit_mm"] == 0.0:
        status = "regional_rainfed_evidence_favorable"
    else:
        status = "insufficient_water_evidence"

    limitations = [
        "Regional irrigation and groundwater statistics do not confirm individual plot-level irrigation access.",
        "Soil Health Card nutrient summaries do not provide soil available water capacity; effective rainfall is a simplified 80% climatic proxy.",
        "Full-season ET0 is unavailable; seasonal_water_demand kept null (never extrapolated from 7-day ET0).",
    ]

    return {
        "crop_id": crop_id,
        "state": st_key,
        "district": dist_key,
        "season": res_season,
        "decision_date": dt.isoformat(),
        "land_area_acres": round(float(land_area_acres), 4),
        "land_area_hectares": round(area_ha, 4),
        "estimated_growth_stage": kc_info["estimated_growth_stage"],
        "crop_coefficient": kc_info["crop_coefficient"],
        "crop_coefficient_source": kc_info["crop_coefficient_source"],
        "reference_evapotranspiration": {"et0_7d_mm": et0_7d, "horizon_days": stf.get("horizon_days")} if et0_7d is not None else None,
        "crop_evapotranspiration": {"etc_7d_mm": dem["crop_evapotranspiration_7d_mm"], "horizon_days": stf.get("horizon_days")} if dem["crop_evapotranspiration_7d_mm"] is not None else None,
        "forecast_water_demand_mm": dem["forecast_water_demand_mm"],
        "forecast_water_demand_litres": dem["forecast_water_demand_litres"],
        "effective_rainfall_estimate": dem["effective_rainfall_estimate"],
        "potential_water_deficit_mm": dem["potential_water_deficit_mm"],
        "potential_water_deficit_litres": dem["potential_water_deficit_litres"],
        "seasonal_water_demand": None,
        "regional_net_irrigation_coverage": irr["regional_net_irrigation_coverage"],
        "regional_gross_irrigation_coverage": irr["regional_gross_irrigation_coverage"],
        "crop_specific_irrigation_coverage": irr["crop_specific_irrigation_coverage"],
        "irrigation_source_distribution": irr["irrigation_source_distribution"],
        "groundwater_extraction_stage": gw["groundwater_extraction_stage"],
        "groundwater_assessment_status": gw["groundwater_assessment_status"],
        "actual_plot_irrigation_status": "unknown_not_provided",
        "geographic_resolution": w_ev["geographic_resolution"],
        "evidence_freshness": {
            "weather": w_ev["evidence_freshness"],
            "irrigation_source_year": irr["irrigation_source_year"],
            "groundwater_year": gw["assessment_year"],
        },
        "water_evidence_status": status,
        "missing_evidence": missing,
        "source_provenance": {
            "et0": w_ev["weather_source"],
            "kc": kc_info["crop_coefficient_source"],
            "irrigation": "DES_LUS" if irr["regional_net_irrigated_area_ha"] is not None else None,
            "groundwater": "CGWB_GWRA_2025_Corrected" if gw["available"] else None,
        },
        "limitations": limitations,
    }
