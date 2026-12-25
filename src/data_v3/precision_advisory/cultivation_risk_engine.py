"""Phase A: Cultivation-Stage Dynamic Agricultural Risk Intelligence.

Complements `src/data_v3/risk_intelligence.py` (pre-planting) with live weather,
crop-stage, soil pH, nutrient evidence, groundwater, and overdue-task risks.
Never fabricates calibrated crop-failure or disease probabilities.
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
AGRO_V3_PATH = ROOT / "data" / "processed_v3" / "agronomy" / "crop_agronomic_profiles_v3.parquet"

RISK_VERSION = "phase_a_cultivation_risk_v1"


@lru_cache(maxsize=1)
def _agro_df() -> pd.DataFrame:
    return pd.read_parquet(AGRO_V3_PATH).set_index("canonical_crop_id")


def _risk_item(
    *,
    risk_type: str,
    severity: str,
    explanation: str,
    crop_id: str,
    growth_stage: str,
    source_evidence: str,
    observation_period: str,
    confidence: str,
    suggested_response: str,
    limitations: str = "Indicator-based agronomic assessment; not a calibrated failure probability.",
) -> dict[str, Any]:
    return {
        "risk_type": risk_type,
        "severity": severity,
        "explanation": explanation,
        "crop_id": crop_id,
        "growth_stage": growth_stage,
        "source_evidence": source_evidence,
        "observation_period": observation_period,
        "confidence_or_sufficiency": confidence,
        "suggested_response": suggested_response,
        "limitations": limitations,
    }


def assess_cultivation_risks(
    *,
    crop_id: str,
    decision_date: date,
    irrigation_advisory: dict[str, Any],
    fertilizer_guidance: dict[str, Any],
    tmax_7d_c: Optional[float] = None,
    tmin_7d_c: Optional[float] = None,
    precip_7d_mm: Optional[float] = None,
    overdue_tasks_count: int = 0,
) -> dict[str, Any]:
    """Generate transparent, non-probabilistic cultivation-stage risk indicators."""
    adf = _agro_df()
    agro = adf.loc[crop_id] if crop_id in adf.index else None
    t_min = float(agro["temp_min_c"]) if (agro is not None and pd.notna(agro["temp_min_c"])) else None
    t_max = float(agro["temp_max_c"]) if (agro is not None and pd.notna(agro["temp_max_c"])) else None
    stage = (irrigation_advisory.get("growth_stage") or {}).get("estimated_growth_stage", "unknown")
    period = f"{decision_date.isoformat()} (+7d forecast)"

    risks: list[dict[str, Any]] = []

    # 1. Heat stress
    if tmax_7d_c is not None and t_max is not None:
        if tmax_7d_c > t_max + 2.0:
            risks.append(_risk_item(
                risk_type="heat_stress", severity="high",
                explanation=f"Forecast peak {tmax_7d_c:.1f}°C exceeds EcoCrop upper bound ({t_max:.1f}°C) by >2°C.",
                crop_id=crop_id, growth_stage=stage, source_evidence="Open-Meteo + EcoCrop v3",
                observation_period=period, confidence="moderate",
                suggested_response="Prioritize morning monitoring and ensure adequate root-zone moisture if irrigating.",
            ))
        elif tmax_7d_c > t_max:
            risks.append(_risk_item(
                risk_type="heat_stress", severity="moderate",
                explanation=f"Forecast peak {tmax_7d_c:.1f}°C is slightly above EcoCrop upper bound ({t_max:.1f}°C).",
                crop_id=crop_id, growth_stage=stage, source_evidence="Open-Meteo + EcoCrop v3",
                observation_period=period, confidence="moderate",
                suggested_response="Check foliage for midday wilting during peak afternoon heat.",
            ))

    # 2. Cold / frost stress
    if tmin_7d_c is not None and t_min is not None:
        if tmin_7d_c <= 2.0 or tmin_7d_c < t_min - 2.0:
            risks.append(_risk_item(
                risk_type="cold_or_frost_stress", severity="high" if tmin_7d_c <= 2.0 else "moderate",
                explanation=f"Forecast minimum {tmin_7d_c:.1f}°C falls below crop lower bound ({t_min:.1f}°C).",
                crop_id=crop_id, growth_stage=stage, source_evidence="Open-Meteo + EcoCrop v3",
                observation_period=period, confidence="moderate",
                suggested_response="Monitor tender growth stages for chilling/frost injury.",
            ))

    # 3. Excess rainfall / waterlogging
    if precip_7d_mm is not None and precip_7d_mm >= 60.0:
        risks.append(_risk_item(
            risk_type="excess_rainfall_waterlogging",
            severity="high" if precip_7d_mm >= 100.0 else "moderate",
            explanation=f"Forecast 7-day precipitation is {precip_7d_mm:.1f} mm.",
            crop_id=crop_id, growth_stage=stage, source_evidence="Open-Meteo forecast",
            observation_period=period, confidence="moderate",
            suggested_response="Clear drainage channels and hold irrigation and top-dress fertilizer.",
        ))

    # 4. Water deficit
    dem = irrigation_advisory.get("crop_water_demand") or {}
    net_def = dem.get("net_irrigation_requirement_mm")
    if net_def is not None and net_def >= 25.0:
        is_crit = (irrigation_advisory.get("growth_stage") or {}).get("is_critical_water_stage", False)
        risks.append(_risk_item(
            risk_type="water_deficit",
            severity="high" if (net_def >= 40.0 or is_crit) else "moderate",
            explanation=f"Estimated 7-day net water deficit is {net_def:.1f} mm" + (" during a critical growth stage." if is_crit else "."),
            crop_id=crop_id, growth_stage=stage, source_evidence="FAO-56 Kc + Open-Meteo ET0",
            observation_period=period, confidence="moderate",
            suggested_response="Inspect soil moisture at root zone before deciding on irrigation.",
        ))

    # 5. Groundwater stress
    gw = irrigation_advisory.get("groundwater") or {}
    if gw.get("available") and gw.get("stage_of_extraction_pct") is not None:
        pct = float(gw["stage_of_extraction_pct"])
        if pct >= 100.0:
            risks.append(_risk_item(
                risk_type="groundwater_extraction_pressure", severity="high",
                explanation=f"District groundwater extraction is {pct:.1f}% ({gw.get('category')}).",
                crop_id=crop_id, growth_stage=stage, source_evidence="CGWB GWRA 2025",
                observation_period="2025 district assessment", confidence="high",
                suggested_response="Use water-saving irrigation practices and avoid over-irrigation.",
            ))
        elif pct >= 70.0:
            risks.append(_risk_item(
                risk_type="groundwater_extraction_pressure", severity="moderate",
                explanation=f"District groundwater extraction is {pct:.1f}% ({gw.get('category')}).",
                crop_id=crop_id, growth_stage=stage, source_evidence="CGWB GWRA 2025",
                observation_period="2025 district assessment", confidence="high",
                suggested_response="Monitor seasonal water availability closely.",
            ))

    # 6. Soil pH mismatch
    ph_status = (fertilizer_guidance.get("soil_evidence") or {}).get("ph_status")
    if ph_status in {"acidic_below_crop_range", "alkaline_above_crop_range"}:
        risks.append(_risk_item(
            risk_type="soil_ph_compatibility", severity="moderate",
            explanation=f"Saved plot soil pH is {ph_status.replace('_', ' ')}.",
            crop_id=crop_id, growth_stage=stage, source_evidence="Farmer plot soil test + EcoCrop v3",
            observation_period="Latest saved soil test", confidence="moderate",
            suggested_response="Consult a local soil adviser regarding amendment options before heavy fertilizer input.",
        ))

    # 7. Nutrient evidence gap
    if not (fertilizer_guidance.get("soil_evidence") or {}).get("plot_soil_test_provided"):
        risks.append(_risk_item(
            risk_type="missing_plot_soil_test", severity="moderate",
            explanation="No plot-level laboratory soil test is saved for this field.",
            crop_id=crop_id, growth_stage=stage, source_evidence="Field records",
            observation_period=decision_date.isoformat(), confidence="high",
            suggested_response="Add a Soil Health Card or lab soil test under My fields to unlock tailored nutrient guidance.",
        ))

    # 8. Overdue tasks
    if overdue_tasks_count > 0:
        risks.append(_risk_item(
            risk_type="delayed_cultivation_tasks",
            severity="moderate" if overdue_tasks_count < 3 else "high",
            explanation=f"{overdue_tasks_count} planned cultivation task(s) are past their target date without confirmation.",
            crop_id=crop_id, growth_stage=stage, source_evidence="Cultivation plan tasks",
            observation_period=decision_date.isoformat(), confidence="high",
            suggested_response="Review and confirm or reschedule overdue tasks under My crop → Tasks.",
        ))

    sev_rank = {"high": 3, "moderate": 2, "low": 1, "unknown": 0}
    highest = max((sev_rank.get(r["severity"], 0) for r in risks), default=0)
    overall = {3: "high", 2: "moderate", 1: "low", 0: "low"}[highest]

    return {
        "risk_version": RISK_VERSION,
        "evidence_basis": "transparent_agronomic_indicators_not_calibrated_failure_probabilities",
        "overall_severity": overall,
        "risk_count": len(risks),
        "risks": risks,
    }
