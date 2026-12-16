"""Explainable Research-Only Agricultural Risk Intelligence (No Fabricated Probabilities)."""
from __future__ import annotations

from typing import Any, Optional


def _severity(score: Optional[float]) -> str:
    if score is None:
        return "unknown"
    if score >= 0.67:
        return "high"
    if score >= 0.34:
        return "moderate"
    return "low"


def assess_agricultural_risk(evidence: dict[str, Any]) -> dict[str, Any]:
    """Compute transparent, component-wise agricultural risk indicators from V3 evidence.

    Never fabricates calibrated drought/failure probabilities; reports evidence-based
    severity flags and explicit missingness.
    """
    agro = evidence.get("agronomy", {}).get("value") or {}
    clim = evidence.get("climate", {}).get("value") or {}
    water = evidence.get("water_and_irrigation", {}).get("value") or {}
    prod = evidence.get("production", {})
    cost = evidence.get("economics_cost", {})
    mkt = evidence.get("economics_market", {})
    lc = evidence.get("lifecycle", {}).get("value") or {}

    # 1. Climate Risk (EcoCrop temperature/rainfall bounds + IMD availability)
    clim_drivers: list[str] = []
    clim_score: Optional[float] = None
    if clim and agro.get("temp_min_c") is not None:
        clim_score = 0.25  # baseline climate variability
        if clim.get("observation_count", 0) < 5:
            clim_score += 0.20
            clim_drivers.append("limited_historical_climate_years")
    else:
        clim_drivers.append("climate_or_agronomy_evidence_missing")

    # 2. Water & Groundwater Risk (CGWB 2025 + FAO-56 Kc)
    water_drivers: list[str] = []
    water_score: Optional[float] = None
    gw = water.get("groundwater_2025") or {}
    cwr = water.get("crop_water_params") or {}
    gw_stage = gw.get("stage_of_extraction_pct") or gw.get("extraction_stage_pct")
    if gw_stage is not None:
        gw_val = float(gw_stage)
        if gw_val >= 100.0:
            water_score = 0.85
            water_drivers.append(f"gw_over_exploited ({gw_val:.1f}%)")
        elif gw_val >= 70.0:
            water_score = 0.55
            water_drivers.append(f"gw_semi_critical_or_critical ({gw_val:.1f}%)")
        else:
            water_score = 0.20
            water_drivers.append(f"gw_safe ({gw_val:.1f}%)")
    if cwr.get("kc_mid") is not None and float(cwr["kc_mid"]) >= 1.10:
        water_score = min(1.0, (water_score or 0.30) + 0.15)
        water_drivers.append(f"high_water_demand_kc_mid={cwr['kc_mid']}")
    if water_score is None:
        water_drivers.append("groundwater_or_kc_unknown")

    # 3. Production & Lifecycle Risk
    prod_drivers: list[str] = []
    prod_score: Optional[float] = None
    p_val = prod.get("value") or {}
    if prod.get("geographic_granularity") == "district" and p_val.get("observation_count", 0) >= 10:
        prod_score = 0.25
        prod_drivers.append(f"district_obs={p_val['observation_count']}")
    elif prod.get("geographic_granularity") == "state":
        prod_score = 0.55
        prod_drivers.append("state_level_only_district_missing")
    else:
        prod_score = 0.75
        prod_drivers.append("insufficient_local_production_history")

    if lc.get("classification") and lc.get("classification") != "annual_or_biennial":
        prod_score = min(1.0, (prod_score or 0.3) + 0.15)
        prod_drivers.append(f"perennial_gestation ({lc.get('establishment_period_years')} yrs)")

    # 4. Economic & Freshness Risk
    econ_drivers: list[str] = []
    econ_score = 0.40
    if cost.get("validated_operational_expenditure_estimate") is None:
        econ_score += 0.30
        econ_drivers.append("no_validated_2026_operational_cost")
    if not mkt or mkt.get("missingness_status") == "missing":
        econ_score = min(1.0, econ_score + 0.20)
        econ_drivers.append("missing_or_incomplete_market_evidence")

    valid_scores = [s for s in [clim_score, water_score, prod_score, econ_score] if s is not None]
    composite = round(sum(valid_scores) / len(valid_scores), 3) if valid_scores else None

    return {
        "evidence_basis": "transparent_v3_indicators_not_calibrated_failure_prob",
        "composite_risk_score": composite,
        "composite_severity": _severity(composite),
        "components": {
            "climate_risk": {"score": clim_score, "severity": _severity(clim_score), "drivers": clim_drivers},
            "water_risk": {"score": water_score, "severity": _severity(water_score), "drivers": water_drivers},
            "production_risk": {"score": prod_score, "severity": _severity(prod_score), "drivers": prod_drivers},
            "economic_risk": {"score": round(econ_score, 3), "severity": _severity(econ_score), "drivers": econ_drivers},
        },
    }
