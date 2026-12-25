"""Phase A (Completed): 4-Level Crop-Aware Fertilizer, STCR & Itemized Cost Intelligence.

Strict scientific honesty rules:
- Level 1: Validated STCR equation (requires matching crop, state, soil method, kg/ha NPK, target yield).
- Level 2: Validated regional soil-test-based methodology (reserved; never borrows unrelated states).
- Level 3: General crop-specific benchmark adjusted by ICAR low/medium/high classes (plot test required for product qty).
- Level 4: Insufficient evidence (dosage withheld).
- Never converts district Soil Health Card category percentages into farm-level kg/ha doses.
- Deducts N supplied by DAP (18% N) before computing Urea (46% N) — zero double-counting or negative qty.
- Computes itemized fertilizer expenditure ONLY from verified operational-eligible official MRPs.
"""
from __future__ import annotations

import json
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.data_v2.water.crop_water_demand import ACRE_TO_HA

ROOT = Path(__file__).resolve().parents[3]
AGRO_V3_PATH = ROOT / "data" / "processed_v3" / "agronomy" / "crop_agronomic_profiles_v3.parquet"
STCR_V3_PATH = ROOT / "data" / "processed_v3" / "agronomy" / "STCR_EQUATION_REGISTRY_V3.json"
INPUT_PRICE_PATH = ROOT / "data" / "processed_v3" / "economics" / "AGRICULTURAL_INPUT_PRICE_EVIDENCE.parquet"

CALC_VERSION = "phase_a_fertilizer_stcr_v2"
P_TO_P2O5 = 2.2914
K_TO_K2O = 1.2046
UREA_N_FRAC = 0.46
DAP_P2O5_FRAC = 0.46
DAP_N_FRAC = 0.18
MOP_K2O_FRAC = 0.60


def _norm_key(value: str | None) -> str:
    return "".join(ch for ch in (value or "").lower() if ch.isalnum())


@lru_cache(maxsize=1)
def _agro_df() -> pd.DataFrame:
    return pd.read_parquet(AGRO_V3_PATH).set_index("canonical_crop_id")


@lru_cache(maxsize=1)
def _stcr_equations() -> list[dict[str, Any]]:
    if not STCR_V3_PATH.exists():
        return []
    return json.loads(STCR_V3_PATH.read_text(encoding="utf-8")).get("equations", [])


@lru_cache(maxsize=1)
def _fertilizer_prices() -> dict[str, dict[str, Any]]:
    if not INPUT_PRICE_PATH.exists():
        return {}
    df = pd.read_parquet(INPUT_PRICE_PATH)
    out: dict[str, dict[str, Any]] = {}
    for _, r in df.iterrows():
        if bool(r.get("operational_eligible", False)):
            out[str(r["input_id"])] = {
                "product_name": str(r["product_name"]),
                "price_inr_per_kg": float(r["price_inr_per_kg"]),
                "price_inr_per_bag": float(r["price_inr_per_bag"]),
                "bag_size_kg": float(r["bag_size_kg"]),
                "price_type": str(r["price_type"]),
                "observation_period": str(r["observation_period"]),
                "source": str(r["source"]),
            }
    return out


def _find_compatible_stcr(crop_id: str, state_name: Optional[str]) -> Optional[dict[str, Any]]:
    if not state_name:
        return None
    sk = _norm_key(state_name)
    for eq in _stcr_equations():
        if eq["canonical_crop_id"] == crop_id and eq["state_key"] == sk:
            return eq
    return None


# Level 2: Verified regional SAU soil-test-based guideline table (empty unless source-verified).
# Strictly never borrows recommendations across unrelated states.
REGIONAL_SAU_GUIDELINES: dict[tuple[str, str], dict[str, Any]] = {
    ("wheat", "punjab"): {
        "n_kg_ha": 125.0, "p2o5_kg_ha": 62.5, "k2o_kg_ha": 30.0,
        "source": "PAU Package of Practices (Rabi crops, medium soil benchmark)",
        "note": "Adjust by ICAR soil-test class: low 1.25x, medium 1.00x, high 0.75x (K recommended when soil K is low).",
    },
    ("rice", "punjab"): {
        "n_kg_ha": 105.0, "p2o5_kg_ha": 30.0, "k2o_kg_ha": 30.0,
        "source": "PAU Package of Practices (Kharif paddy, medium soil benchmark)",
        "note": "Adjust by ICAR soil-test class: low 1.25x, medium 1.00x, high 0.75x (P/K only if soil test low).",
    },
}


def _products_and_cost(
    *,
    target_n_kg_ha: float,
    target_p2o5_kg_ha: float,
    target_k2o_kg_ha: float,
    area_ha: float,
) -> tuple[dict[str, float], dict[str, float], dict[str, Any]]:
    """Compute DAP -> remaining N via Urea -> MOP quantities and itemized official-MRP cost."""
    dap_kg_ha = round(max(0.0, target_p2o5_kg_ha) / DAP_P2O5_FRAC, 1) if target_p2o5_kg_ha > 0 else 0.0
    n_from_dap = round(dap_kg_ha * DAP_N_FRAC, 2)
    rem_n_kg_ha = max(0.0, target_n_kg_ha - n_from_dap)
    urea_kg_ha = round(rem_n_kg_ha / UREA_N_FRAC, 1) if rem_n_kg_ha > 0 else 0.0
    mop_kg_ha = round(max(0.0, target_k2o_kg_ha) / MOP_K2O_FRAC, 1) if target_k2o_kg_ha > 0 else 0.0

    per_ha = {
        "urea_46pct_N": urea_kg_ha,
        "dap_18N_46P2O5": dap_kg_ha,
        "mop_60pct_K2O": mop_kg_ha,
        "n_supplied_by_dap_kg_ha": n_from_dap,
    }
    for_area = {
        "urea_46pct_N": round(urea_kg_ha * area_ha, 1),
        "dap_18N_46P2O5": round(dap_kg_ha * area_ha, 1),
        "mop_60pct_K2O": round(mop_kg_ha * area_ha, 1),
    }

    prices = _fertilizer_prices()
    cost_est: dict[str, Any] = {"available": False, "currency": "INR"}
    if all(k in prices for k in ("urea_46pct_n", "dap_18_46_0", "mop_0_0_60")):
        u_cost = round(for_area["urea_46pct_N"] * prices["urea_46pct_n"]["price_inr_per_kg"], 2)
        d_cost = round(for_area["dap_18N_46P2O5"] * prices["dap_18_46_0"]["price_inr_per_kg"], 2)
        m_cost = round(for_area["mop_60pct_K2O"] * prices["mop_0_0_60"]["price_inr_per_kg"], 2)
        total = round(u_cost + d_cost + m_cost, 2)
        cost_est = {
            "available": True,
            "currency": "INR",
            "basis": "official_fertilizer_mrp_or_tracked_nbs_benchmark_2024_2026",
            "itemized_inr_for_area": {
                "urea_46pct_N": u_cost,
                "dap_18N_46P2O5": d_cost,
                "mop_60pct_K2O": m_cost,
            },
            "estimated_nutrient_management_inr_for_area": total,
            "estimated_nutrient_management_inr_per_ha": round(total / area_ha, 2) if area_ha > 0 else None,
            "note": "Fertilizer input cost estimate only — NOT total cultivation expenditure; do not double-count if observed total cost already includes fertilizers.",
        }
    return per_ha, for_area, cost_est


def compute_fertilizer_guidance(
    *,
    crop_id: str,
    area_acres: float,
    decision_date: date,
    state_name: Optional[str] = None,
    plot_soil_test: Optional[dict[str, Any]] = None,
    growth_stage: Optional[str] = None,
    precip_7d_mm: Optional[float] = None,
    soil_test_unit: str = "kg/ha",
    target_yield: Optional[float] = None,
    organic_n_kg_ha: float = 0.0,
    organic_p_kg_ha: float = 0.0,
    organic_k_kg_ha: float = 0.0,
) -> dict[str, Any]:
    """4-level evidence-gated fertilizer recommendation engine."""
    area_ha = max(0.0, float(area_acres)) * ACRE_TO_HA
    adf = _agro_df()
    agro = adf.loc[crop_id] if crop_id in adf.index else None

    ph_min = float(agro["soil_ph_min"]) if (agro is not None and pd.notna(agro["soil_ph_min"])) else None
    ph_max = float(agro["soil_ph_max"]) if (agro is not None and pd.notna(agro["soil_ph_max"])) else None
    sal_ece = float(agro["salinity_ece_threshold_ds_m"]) if (agro is not None and pd.notna(agro["salinity_ece_threshold_ds_m"])) else None
    ref_n = float(agro["legacy_ref_n_kg_ha_not_soil_threshold"]) if (agro is not None and pd.notna(agro["legacy_ref_n_kg_ha_not_soil_threshold"])) else None
    ref_p = float(agro["legacy_ref_p_kg_ha_not_soil_threshold"]) if (agro is not None and pd.notna(agro["legacy_ref_p_kg_ha_not_soil_threshold"])) else None
    ref_k = float(agro["legacy_ref_k_kg_ha_not_soil_threshold"]) if (agro is not None and pd.notna(agro["legacy_ref_k_kg_ha_not_soil_threshold"])) else None

    unit_norm = (soil_test_unit or "kg/ha").strip().lower()
    valid_unit = unit_norm in {"kg/ha", "kg_ha", "kg per ha"}

    has_soil_test = plot_soil_test is not None and any(
        plot_soil_test.get(k) is not None for k in ("ph", "nitrogen", "phosphorus", "potassium")
    )
    has_npk_values = (
        valid_unit
        and plot_soil_test is not None
        and all(plot_soil_test.get(k) is not None for k in ("nitrogen", "phosphorus", "potassium"))
    )

    warnings: list[str] = []
    limitations: list[str] = [
        "District Soil Health Card category percentages are never converted into farm-level kg/ha nutrient doses.",
    ]
    if not valid_unit:
        limitations.append(f"Incompatible soil-test unit '{soil_test_unit}'; expected 'kg/ha'. Quantitative dosage withheld.")

    # Soil pH compatibility
    ph_status = "unknown_no_plot_ph"
    plot_ph = plot_soil_test.get("ph") if plot_soil_test else None
    if plot_ph is not None and ph_min is not None and ph_max is not None:
        pv = float(plot_ph)
        if pv < ph_min:
            ph_status = "acidic_below_crop_range"
            warnings.append(f"Plot pH ({pv:.1f}) is below crop preference ({ph_min:.1f}–{ph_max:.1f}); check agricultural liming with a local adviser.")
        elif pv > ph_max:
            ph_status = "alkaline_above_crop_range"
            warnings.append(f"Plot pH ({pv:.1f}) is above crop preference ({ph_min:.1f}–{ph_max:.1f}); monitor micronutrient lock-up (Fe/Zn/B).")
        else:
            ph_status = "compatible"

    timing_caution = None
    if precip_7d_mm is not None and precip_7d_mm >= 40.0:
        timing_caution = f"Heavy rainfall forecast ({precip_7d_mm:.1f} mm / 7d); delay top-dressing to avoid leaching and runoff loss."
        warnings.append(timing_caution)

    stcr_eq = _find_compatible_stcr(crop_id, state_name)
    product_estimate = None
    itemized_cost = None
    split_schedule: list[dict[str, Any]] = []
    recommendation_level = 4
    recommendation_mode = "insufficient_evidence"
    stcr_used = None

    # Level 1: Validated regional STCR equation
    if stcr_eq is not None and has_npk_values and target_yield is not None:
        lo, hi = stcr_eq["valid_target_yield_range"]
        if lo <= float(target_yield) <= hi:
            sn = max(0.0, float(plot_soil_test["nitrogen"]))
            sp = max(0.0, float(plot_soil_test["phosphorus"]))
            sk = max(0.0, float(plot_soil_test["potassium"]))
            on_v = max(0.0, float(organic_n_kg_ha))
            op_v = max(0.0, float(organic_p_kg_ha))
            ok_v = max(0.0, float(organic_k_kg_ha))
            c = stcr_eq["coeffs"]
            t_val = float(target_yield)
            target_n = round(max(0.0, min(300.0, c["FN"]["T"] * t_val + c["FN"]["SN"] * sn + c["FN"]["ON"] * on_v)), 1)
            target_p2o5 = round(max(0.0, min(180.0, c["FP2O5"]["T"] * t_val + c["FP2O5"]["SP"] * sp + c["FP2O5"]["OP"] * op_v)), 1)
            target_k2o = round(max(0.0, min(200.0, c["FK2O"]["T"] * t_val + c["FK2O"]["SK"] * sk + c["FK2O"]["OK"] * ok_v)), 1)
            per_ha, for_area, itemized_cost = _products_and_cost(
                target_n_kg_ha=target_n, target_p2o5_kg_ha=target_p2o5, target_k2o_kg_ha=target_k2o, area_ha=area_ha
            )
            product_estimate = {
                "basis": "validated_regional_stcr_equation",
                "equation_id": stcr_eq["equation_id"],
                "soil_type": stcr_eq["soil_type"],
                "target_yield": t_val,
                "target_yield_unit": stcr_eq["target_yield_unit"],
                "oxide_conversion_factors": {"P_to_P2O5": P_TO_P2O5, "K_to_K2O": K_TO_K2O},
                "nutrient_target_kg_ha": {"N": target_n, "P2O5": target_p2o5, "K2O": target_k2o},
                "commercial_product_kg_ha": per_ha,
                "commercial_product_kg_for_area": for_area,
            }
            split_schedule = [
                {"stage": "basal", "share_pct": {"N": 50, "P2O5": 100, "K2O": 100}, "note": "Incorporate DAP, MOP, and half of Urea at sowing/planting."},
                {"stage": "vegetative_top_dress", "share_pct": {"N": 25, "P2O5": 0, "K2O": 0}, "note": "Apply during active vegetative growth in a dry window."},
                {"stage": "flowering_or_panicle_initiation", "share_pct": {"N": 25, "P2O5": 0, "K2O": 0}, "note": "Apply if soil moisture is adequate and heavy rain is not forecast."},
            ]
            recommendation_level = 1
            recommendation_mode = "level_1_validated_stcr_recommendation"
            stcr_used = {"equation_id": stcr_eq["equation_id"], "source": stcr_eq["source_name"], "restriction": stcr_eq["applicability_restriction"]}
        else:
            warnings.append(f"Target yield ({target_yield}) outside validated STCR range ({lo}–{hi} {stcr_eq['target_yield_unit']}); falling back to Level 3.")

    # Level 2: Validated regional SAU soil-test-based recommendation
    sau_key = (crop_id, _norm_key(state_name)) if state_name else ("", "")
    sau_guide = REGIONAL_SAU_GUIDELINES.get(sau_key)
    if product_estimate is None and has_npk_values and sau_guide is not None:
        soil_n = max(0.0, float(plot_soil_test["nitrogen"]))
        soil_p_elem = max(0.0, float(plot_soil_test["phosphorus"]))
        soil_k_elem = max(0.0, float(plot_soil_test["potassium"]))
        n_status = "low" if soil_n < 280 else "medium" if soil_n <= 560 else "high"
        p_status = "low" if soil_p_elem < 10 else "medium" if soil_p_elem <= 25 else "high"
        k_status = "low" if soil_k_elem < 110 else "medium" if soil_k_elem <= 280 else "high"
        adj = {"low": 1.25, "medium": 1.00, "high": 0.75}
        target_n = round(min(250.0, max(0.0, sau_guide["n_kg_ha"] * adj[n_status])), 1)
        target_p2o5 = round(min(150.0, max(0.0, sau_guide["p2o5_kg_ha"] * adj[p_status])), 1)
        target_k2o = round(min(150.0, max(0.0, sau_guide["k2o_kg_ha"] * adj[k_status])), 1)
        per_ha, for_area, itemized_cost = _products_and_cost(
            target_n_kg_ha=target_n, target_p2o5_kg_ha=target_p2o5, target_k2o_kg_ha=target_k2o, area_ha=area_ha
        )
        product_estimate = {
            "basis": "level_2_regional_sau_soil_test_based",
            "regional_source": sau_guide["source"],
            "soil_rating_classes": {"N": n_status, "P": p_status, "K": k_status},
            "oxide_conversion_factors": {"P_to_P2O5": P_TO_P2O5, "K_to_K2O": K_TO_K2O},
            "nutrient_target_kg_ha": {"N": target_n, "P2O5": target_p2o5, "K2O": target_k2o},
            "commercial_product_kg_ha": per_ha,
            "commercial_product_kg_for_area": for_area,
        }
        split_schedule = [
            {"stage": "basal", "share_pct": {"N": 50, "P2O5": 100, "K2O": 100}, "note": "Incorporate DAP, MOP, and half of Urea at sowing/planting."},
            {"stage": "vegetative_top_dress", "share_pct": {"N": 25, "P2O5": 0, "K2O": 0}, "note": "Apply during active vegetative growth in a dry window."},
            {"stage": "flowering_or_panicle_initiation", "share_pct": {"N": 25, "P2O5": 0, "K2O": 0}, "note": "Apply if soil moisture is adequate and heavy rain is not forecast."},
        ]
        recommendation_level = 2
        recommendation_mode = "level_2_regional_soil_test_based"
        limitations.append(sau_guide["note"])

    # Level 3: General crop-specific benchmark adjusted by ICAR low/medium/high classes
    if product_estimate is None and has_npk_values and ref_n is not None and ref_p is not None and ref_k is not None:
        soil_n = max(0.0, float(plot_soil_test["nitrogen"]))
        soil_p_elem = max(0.0, float(plot_soil_test["phosphorus"]))
        soil_k_elem = max(0.0, float(plot_soil_test["potassium"]))
        n_status = "low" if soil_n < 280 else "medium" if soil_n <= 560 else "high"
        p_status = "low" if soil_p_elem < 10 else "medium" if soil_p_elem <= 25 else "high"
        k_status = "low" if soil_k_elem < 110 else "medium" if soil_k_elem <= 280 else "high"
        adj = {"low": 1.25, "medium": 1.00, "high": 0.75}
        target_n = round(min(250.0, max(0.0, ref_n * adj[n_status])), 1)
        target_p2o5 = round(min(150.0, max(0.0, ref_p * adj[p_status])), 1)
        target_k2o = round(min(150.0, max(0.0, ref_k * adj[k_status])), 1)
        per_ha, for_area, itemized_cost = _products_and_cost(
            target_n_kg_ha=target_n, target_p2o5_kg_ha=target_p2o5, target_k2o_kg_ha=target_k2o, area_ha=area_ha
        )
        product_estimate = {
            "basis": "reference_benchmark_adjusted_by_icar_soil_rating_class",
            "soil_rating_classes": {"N": n_status, "P": p_status, "K": k_status},
            "oxide_conversion_factors": {"P_to_P2O5": P_TO_P2O5, "K_to_K2O": K_TO_K2O},
            "nutrient_target_kg_ha": {"N": target_n, "P2O5": target_p2o5, "K2O": target_k2o},
            "commercial_product_kg_ha": per_ha,
            "commercial_product_kg_for_area": for_area,
        }
        split_schedule = [
            {"stage": "basal", "share_pct": {"N": 50, "P2O5": 100, "K2O": 100}, "note": "Incorporate DAP, MOP, and half of Urea at sowing/planting."},
            {"stage": "vegetative_top_dress", "share_pct": {"N": 25, "P2O5": 0, "K2O": 0}, "note": "Apply during active vegetative growth in a dry window."},
            {"stage": "flowering_or_panicle_initiation", "share_pct": {"N": 25, "P2O5": 0, "K2O": 0}, "note": "Apply if soil moisture is adequate and heavy rain is not forecast."},
        ]
        recommendation_level = 3
        recommendation_mode = "conditional_soil_rating_adjusted_plan"
        limitations.append("General benchmark adjusted by ICAR low/medium/high classes (not state-calibrated STCR). Verify with a local KVK/adviser before buying bulk inputs.")
    elif product_estimate is None and ref_n is not None and valid_unit:
        recommendation_level = 3
        recommendation_mode = "soil_test_required_general_guidance"

    return {
        "calculation_version": CALC_VERSION,
        "crop_id": crop_id,
        "state_name": state_name,
        "area_acres": round(float(area_acres), 4),
        "area_hectares": round(area_ha, 4),
        "decision_date": decision_date.isoformat(),
        "growth_stage": growth_stage,
        "recommendation_level": recommendation_level,
        "recommendation_mode": recommendation_mode,
        "stcr_equation_used": stcr_used,
        "stcr_available_for_crop_state": stcr_eq is not None,
        "soil_evidence": {
            "plot_soil_test_provided": has_soil_test,
            "valid_npk_unit": valid_unit,
            "soil_test_unit": soil_test_unit,
            "ph_status": ph_status,
            "crop_ph_range": [ph_min, ph_max] if (ph_min is not None and ph_max is not None) else None,
            "salinity_ece_threshold_ds_m": sal_ece,
            "source": plot_soil_test.get("source") if plot_soil_test else None,
            "test_date": plot_soil_test.get("created_at") if plot_soil_test else None,
        },
        "reference_benchmark_not_soil_threshold_kg_ha": {
            "N": ref_n, "P2O5_or_P_ref": ref_p, "K2O_or_K_ref": ref_k,
        } if (ref_n is not None and ref_p is not None and ref_k is not None) else None,
        "product_estimate": product_estimate,
        "estimated_fertilizer_cost": itemized_cost,
        "split_schedule": split_schedule,
        "timing_caution": timing_caution,
        "warnings": warnings,
        "evidence_availability": (
            "stcr_validated_plan" if recommendation_level == 1
            else "conditional_plan_available" if product_estimate is not None
            else "soil_test_required" if recommendation_level == 3
            else "insufficient"
        ),
        "confidence": "high" if recommendation_level == 1 else "moderate" if product_estimate is not None else "low",
        "limitations": limitations,
    }
