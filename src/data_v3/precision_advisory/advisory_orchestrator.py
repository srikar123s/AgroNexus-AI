"""Phase A: Unified Precision Advisory Orchestrator.

Coordinates:
1. Pre-planting precision summary (water demand, Kc, irrigation, nutrient/pH notes)
   for supplementary display inside Find a Crop (NEVER modifies ADIE-1 J(a,c)).
2. Cultivation-stage precision advisory (growth stage, irrigation, fertilizer, risks,
   perennial lifecycle, and deduplicated actionable task candidates).
"""
from __future__ import annotations

import hashlib
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.data_v3.precision_advisory.cultivation_risk_engine import assess_cultivation_risks
from src.data_v3.precision_advisory.fertilizer_intelligence import compute_fertilizer_guidance
from src.data_v3.precision_advisory.irrigation_intelligence import (
    compute_irrigation_advisory,
    estimate_crop_stage_v3,
    lookup_groundwater_v3,
    resolve_crop_id,
)

ROOT = Path(__file__).resolve().parents[3]
LIFECYCLE_PATH = ROOT / "data" / "processed_v3" / "production" / "perennial_lifecycle_profiles_v3.parquet"
AGRO_PATH = ROOT / "data" / "processed_v3" / "agronomy" / "crop_agronomic_profiles_v3.parquet"
ORCH_VERSION = "phase_a_precision_advisory_v1"


@lru_cache(maxsize=1)
def _lifecycle_df() -> pd.DataFrame:
    if not LIFECYCLE_PATH.exists():
        return pd.DataFrame()
    return pd.read_parquet(LIFECYCLE_PATH).set_index("canonical_crop_id")


@lru_cache(maxsize=1)
def _agro_df() -> pd.DataFrame:
    return pd.read_parquet(AGRO_PATH).set_index("canonical_crop_id")


def _deterministic_task_id(cultivation_id: str, key: str) -> str:
    digest = hashlib.sha256(f"{cultivation_id}:phase_a:{key}".encode("utf-8")).hexdigest()[:16]
    return f"pa-{digest}"


def build_pre_planting_precision_summary(
    *,
    crop_id: str,
    state_name: str,
    district_name: str,
) -> dict[str, Any]:
    """Lightweight supplementary pre-planting water & nutrient summary (post-ranking only)."""
    cid = resolve_crop_id(crop_id) or crop_id
    stage_info = estimate_crop_stage_v3(crop_id=cid, decision_date=date.today(), planting_start=None)
    gw = lookup_groundwater_v3(state_name, district_name)
    adf = _agro_df()
    agro = adf.loc[cid] if cid in adf.index else None
    ph_range = (
        [float(agro["soil_ph_min"]), float(agro["soil_ph_max"])]
        if (agro is not None and pd.notna(agro["soil_ph_min"]) and pd.notna(agro["soil_ph_max"]))
        else None
    )
    return {
        "water_assessment": {
            "kc_mid": stage_info["kc_mid"],
            "supported_fao56_kc": stage_info["supported_kc"],
            "total_duration_days": stage_info["total_duration_days"],
            "max_root_depth_m": stage_info["max_root_depth_m"],
            "ky_drought_sensitivity": stage_info["ky_drought_sensitivity"],
            "groundwater_category": gw["category"],
            "groundwater_extraction_pct": gw["stage_of_extraction_pct"],
            "plot_irrigation_status": "unknown_not_provided",
        },
        "nutrient_considerations": {
            "crop_ph_range": ph_range,
            "plot_soil_test_note": "Add a Soil Health Card or lab test under My fields for soil-adjusted nutrient planning.",
            "salinity_ece_threshold_ds_m": float(agro["salinity_ece_threshold_ds_m"]) if (agro is not None and pd.notna(agro["salinity_ece_threshold_ds_m"])) else None,
        },
    }


def _build_task_candidates(
    *,
    cultivation_id: str,
    decision_date: date,
    irrigation: dict[str, Any],
    fertilizer: dict[str, Any],
    risks: dict[str, Any],
) -> list[dict[str, Any]]:
    stage = (irrigation.get("growth_stage") or {}).get("estimated_growth_stage", "monitoring")
    tasks: list[dict[str, Any]] = []

    if not (fertilizer.get("soil_evidence") or {}).get("plot_soil_test_provided"):
        tasks.append({
            "task_id": _deterministic_task_id(cultivation_id, "soil_test"),
            "category": "soil_testing",
            "stage": stage,
            "label": "Add a plot Soil Health Card or lab soil test under My fields",
            "earliest_date": decision_date.isoformat(),
            "latest_date": (decision_date + timedelta(days=14)).isoformat(),
        })

    irr_action = irrigation.get("recommended_action")
    if irr_action == "conditional_irrigation_recommended":
        tasks.append({
            "task_id": _deterministic_task_id(cultivation_id, f"irr:{stage}"),
            "category": "irrigation",
            "stage": stage,
            "label": "Check root-zone moisture and plan conditional irrigation if dry",
            "earliest_date": decision_date.isoformat(),
            "latest_date": (decision_date + timedelta(days=3)).isoformat(),
        })
    elif irr_action == "waterlogging_caution_hold_irrigation":
        tasks.append({
            "task_id": _deterministic_task_id(cultivation_id, "drainage_rain"),
            "category": "weather_precaution",
            "stage": stage,
            "label": "Inspect field drainage channels ahead of heavy rain and hold irrigation",
            "earliest_date": decision_date.isoformat(),
            "latest_date": (decision_date + timedelta(days=2)).isoformat(),
        })

    if fertilizer.get("product_estimate") and not fertilizer.get("timing_caution"):
        tasks.append({
            "task_id": _deterministic_task_id(cultivation_id, f"fert:{stage}"),
            "category": "fertilizer",
            "stage": stage,
            "label": f"Review split nutrient plan for {stage.replace('_', ' ')} stage before application",
            "earliest_date": decision_date.isoformat(),
            "latest_date": (decision_date + timedelta(days=7)).isoformat(),
        })

    if any(r["risk_type"] == "heat_stress" for r in risks.get("risks", [])):
        tasks.append({
            "task_id": _deterministic_task_id(cultivation_id, "heat_monitor"),
            "category": "monitoring",
            "stage": stage,
            "label": "Inspect crop canopy for midday heat stress during peak temperatures",
            "earliest_date": decision_date.isoformat(),
            "latest_date": (decision_date + timedelta(days=3)).isoformat(),
        })

    return tasks


def build_cultivation_precision_advisory(
    *,
    cultivation_id: str,
    crop_name_or_id: str,
    state_name: str,
    district_name: str,
    area_acres: float,
    planting_start: Optional[date] = None,
    decision_date: Optional[date] = None,
    plot_soil_test: Optional[dict[str, Any]] = None,
    et0_7d_mm: Optional[float] = None,
    precip_7d_mm: Optional[float] = None,
    tmax_7d_c: Optional[float] = None,
    tmin_7d_c: Optional[float] = None,
    weather_source: Optional[str] = None,
    overdue_tasks_count: int = 0,
    soil_test_unit: str = "kg/ha",
) -> dict[str, Any]:
    """Build complete validated Phase A precision advisory payload for an active cultivation."""
    dt = decision_date or date.today()
    cid = resolve_crop_id(crop_name_or_id) or crop_name_or_id.strip().lower().replace("-", "")

    irrigation = compute_irrigation_advisory(
        crop_id=cid,
        state_name=state_name,
        district_name=district_name,
        area_acres=area_acres,
        decision_date=dt,
        planting_start=planting_start,
        et0_7d_mm=et0_7d_mm,
        precip_7d_mm=precip_7d_mm,
        tmax_7d_c=tmax_7d_c,
        weather_source=weather_source,
    )
    stage_name = (irrigation.get("growth_stage") or {}).get("estimated_growth_stage")
    fertilizer = compute_fertilizer_guidance(
        crop_id=cid,
        area_acres=area_acres,
        decision_date=dt,
        state_name=state_name,
        plot_soil_test=plot_soil_test,
        growth_stage=stage_name,
        precip_7d_mm=precip_7d_mm,
        soil_test_unit=soil_test_unit,
    )
    risks = assess_cultivation_risks(
        crop_id=cid,
        decision_date=dt,
        irrigation_advisory=irrigation,
        fertilizer_guidance=fertilizer,
        tmax_7d_c=tmax_7d_c,
        tmin_7d_c=tmin_7d_c,
        precip_7d_mm=precip_7d_mm,
        overdue_tasks_count=overdue_tasks_count,
    )
    lc_df = _lifecycle_df()
    lifecycle = None
    if cid in lc_df.index:
        lr = lc_df.loc[cid]
        lifecycle = {
            "classification": str(lr["classification"]),
            "establishment_period_years": str(lr["establishment_period_years"]) if pd.notna(lr["establishment_period_years"]) else None,
            "first_commercial_harvest": str(lr["first_commercial_harvest"]) if pd.notna(lr["first_commercial_harvest"]) else None,
            "full_bearing_maturity": str(lr["full_bearing_maturity"]) if pd.notna(lr["full_bearing_maturity"]) else None,
            "harvest_product_form": str(lr["harvest_product_form"]) if pd.notna(lr["harvest_product_form"]) else None,
        }

    recommended_tasks = _build_task_candidates(
        cultivation_id=cultivation_id,
        decision_date=dt,
        irrigation=irrigation,
        fertilizer=fertilizer,
        risks=risks,
    )

    return {
        "advisory_version": ORCH_VERSION,
        "cultivation_id": cultivation_id,
        "crop_id": cid,
        "crop_name": crop_name_or_id,
        "state_name": state_name,
        "district_name": district_name,
        "area_acres": round(float(area_acres), 4),
        "decision_timestamp": dt.isoformat(),
        "irrigation": irrigation,
        "fertilizer": fertilizer,
        "risk_assessment": risks,
        "lifecycle": lifecycle,
        "recommended_tasks": recommended_tasks,
        "constraints_preserved": {
            "adie1_math_unchanged": True,
            "outcome_normalization_v1_unchanged": True,
            "no_fabricated_dosages_or_probabilities": True,
        },
    }
