"""
Phase 4C Checkpoints 2-3: Financial Evidence Freshness and Unit-Compatibility Gates.
Ensures stale historical costs/prices and incompatible commodity units never
silently drive operational affordability or profitability classifications.
"""
from __future__ import annotations

from datetime import date
from typing import Any

CONDITIONAL_CROPS = {"rice", "cottonlint", "jute", "coconut"}


def evaluate_financial_gates(
    *,
    crop_id: str,
    yield_res: dict[str, Any],
    cost_res: dict[str, Any],
    price_res: dict[str, Any],
) -> dict[str, Any]:
    """Validate unit compatibility, commodity form, and evidence freshness."""
    reasons: list[str] = []

    y_ok = bool(yield_res.get("yield_supported")) and yield_res.get("predicted_yield_per_hectare") is not None
    c_ok = cost_res.get("estimated_total_cost") is not None and cost_res.get("historical_cost_per_hectare") is not None
    p_ok = price_res.get("predicted_harvest_price") is not None

    if not y_ok:
        reasons.append("missing_physical_yield")
    if not c_ok:
        reasons.append("missing_cultivation_cost")
    if not p_ok:
        reasons.append("missing_market_price")

    # Unit compatibility: only Tonne/Hectare -> Quintals (*10) with INR/Quintal is direct
    y_unit = yield_res.get("yield_unit")
    p_unit = price_res.get("price_unit")
    c_status = cost_res.get("cost_estimation_status")
    unit_ok = (y_unit == "Tonne/Hectare") and (p_unit == "INR/Quintal") and (c_status != "unit_incompatible")
    is_conditional = crop_id in CONDITIONAL_CROPS

    if y_ok and p_ok and not unit_ok:
        reasons.append(f"incompatible_units:{y_unit}_vs_{p_unit}")
    if is_conditional:
        reasons.append("conditional_commodity_product_form_mismatch")

    # Freshness checks
    cost_fresh = (
        c_ok
        and cost_res.get("adjusted_cost_per_hectare") is not None
        and cost_res.get("cost_estimation_status") == "verified_historical_state_annual"
    )
    if c_ok and not cost_fresh:
        reasons.append("stale_cultivation_cost_no_2026_adjustment")

    last_obs_str = price_res.get("latest_observation_date")
    hw_end_str = price_res.get("harvest_window_end")
    effective_lead_days = None
    partial_month = False
    if last_obs_str and hw_end_str:
        last_dt = date.fromisoformat(last_obs_str)
        hw_dt = date.fromisoformat(hw_end_str)
        effective_lead_days = (hw_dt - last_dt).days
        if last_obs_str == "2026-04-21":
            partial_month = True
            reasons.append("partial_month_april_2026_price_archive")

    price_fresh = (
        p_ok
        and price_res.get("prediction_status") in ("verified_historical_forecast", "operational_forecast")
        and (effective_lead_days is None or effective_lead_days <= 395)
        and not partial_month
    )
    if p_ok and not price_fresh:
        reasons.append("stale_or_long_gap_market_price")

    if not y_ok:
        hist_status = "unsupported_physical_yield"
    elif is_conditional:
        hist_status = "conditional_commodity_compatibility"
    elif not c_ok and not p_ok:
        hist_status = "missing_cost_and_price"
    elif not c_ok:
        hist_status = "missing_cost_evidence"
    elif not p_ok:
        hist_status = "missing_price_forecast"
    elif not unit_ok:
        hist_status = "incompatible_units"
    else:
        hist_status = "historical_research_ready"

    if hist_status != "historical_research_ready":
        op_status = hist_status
    elif cost_fresh and price_fresh:
        op_status = "operational_ready"
    else:
        op_status = "unknown_stale_evidence"

    return {
        "yield_supported": y_ok,
        "cost_supported": c_ok,
        "price_supported": p_ok,
        "unit_compatible": unit_ok and not is_conditional,
        "is_conditional_commodity": is_conditional,
        "cost_fresh": cost_fresh,
        "price_fresh": price_fresh,
        "partial_month_april_2026": partial_month,
        "effective_lead_days": effective_lead_days,
        "historical_research_status": hist_status,
        "operational_financial_status": op_status,
        "gate_reasons": reasons,
    }
