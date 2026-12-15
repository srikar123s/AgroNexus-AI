"""
Phase 4C Checkpoints 4-5: Pure Financial Calculations, Budget Feasibility,
Scenario Uncertainty, and Stress Testing.
"""
from __future__ import annotations

from typing import Any

import numpy as np

ACRE_TO_HA = 0.40468564224
TONNE_TO_QUINTAL = 10.0


def _finite_pos(val: float | None) -> bool:
    return val is not None and np.isfinite(val) and val > 0.0


def _finite_nonneg(val: float | None) -> bool:
    return val is not None and np.isfinite(val) and val >= 0.0


def compute_gross_revenue(
    *,
    production_tonnes: float | None,
    price_per_quintal: float | None,
    saleable_fraction: float = 1.0,
    selling_expense_inr: float = 0.0,
) -> float | None:
    if not (_finite_nonneg(production_tonnes) and _finite_nonneg(price_per_quintal)):
        return None
    if not (0.0 <= saleable_fraction <= 1.0) or not _finite_nonneg(selling_expense_inr):
        return None
    qtl = float(production_tonnes) * TONNE_TO_QUINTAL * float(saleable_fraction)
    return round(qtl * float(price_per_quintal) - float(selling_expense_inr), 2)


def compute_returns(
    *,
    gross_revenue: float | None,
    cost_a2: float | None,
    cost_a2_fl: float | None,
    cost_c2: float | None,
    selected_cost: float | None,
) -> dict[str, float | None]:
    def _ret(c: float | None) -> float | None:
        if gross_revenue is None or not _finite_nonneg(c):
            return None
        return round(float(gross_revenue) - float(c), 2)

    r_a2 = _ret(cost_a2)
    r_fl = _ret(cost_a2_fl)
    r_c2 = _ret(cost_c2)
    r_sel = _ret(selected_cost)
    roi_pct = round((r_sel / float(selected_cost)) * 100.0, 2) if (r_sel is not None and _finite_pos(selected_cost)) else None
    return {
        "return_over_a2": r_a2,
        "return_over_a2_fl": r_fl,
        "return_over_c2": r_c2,
        "return_on_selected_cost_pct": roi_pct,
    }


def compute_budget_metrics(
    *,
    budget_inr: float,
    total_cost: float | None,
    cost_per_acre: float | None,
    fixed_cost: float = 0.0,
    variable_cost_per_acre: float | None = None,
) -> dict[str, float | None]:
    if not _finite_nonneg(budget_inr) or not _finite_nonneg(total_cost):
        return {
            "budget_utilization_pct": None,
            "remaining_budget": None,
            "additional_budget_required": None,
            "maximum_affordable_acres": None,
        }
    b = float(budget_inr)
    tc = float(total_cost)
    util = round((tc / b) * 100.0, 2) if b > 0.0 else None
    rem = round(b - tc, 2)
    add_req = round(max(0.0, tc - b), 2)

    if variable_cost_per_acre is not None and _finite_pos(variable_cost_per_acre):
        if b <= fixed_cost:
            max_ac = 0.0
        else:
            max_ac = round((b - fixed_cost) / float(variable_cost_per_acre), 4)
    elif _finite_pos(cost_per_acre):
        max_ac = round(b / float(cost_per_acre), 4)
    else:
        max_ac = None

    return {
        "budget_utilization_pct": util,
        "remaining_budget": rem,
        "additional_budget_required": add_req,
        "maximum_affordable_acres": max_ac,
    }


def classify_budget_feasibility(
    *,
    budget_inr: float,
    land_area_acres: float,
    total_cost: float | None,
    cost_lower: float | None,
    cost_upper: float | None,
    is_cost_fresh: bool,
) -> dict[str, str]:
    if not (_finite_nonneg(budget_inr) and _finite_pos(land_area_acres)):
        return {"historical_budget_feasibility": "invalid_input", "operational_budget_feasibility": "invalid_input"}
    if not _finite_nonneg(total_cost):
        return {"historical_budget_feasibility": "insufficient_cost_evidence", "operational_budget_feasibility": "insufficient_cost_evidence"}

    b = float(budget_inr)
    if _finite_nonneg(cost_lower) and _finite_nonneg(cost_upper):
        if float(cost_upper) <= b:
            hist_status = "estimated_within_budget"
        elif float(cost_lower) > b:
            hist_status = "estimated_over_budget"
        else:
            hist_status = "budget_feasibility_uncertain"
    else:
        hist_status = "budget_feasibility_uncertain"

    # Operational affordability MUST remain uncertain/unknown when cost is stale
    op_status = hist_status if is_cost_fresh else "budget_feasibility_uncertain"
    return {"historical_budget_feasibility": hist_status, "operational_budget_feasibility": op_status}


def compute_break_even(
    *,
    total_cost: float | None,
    production_tonnes: float | None,
    price_per_quintal: float | None,
    area_acres: float,
) -> dict[str, float | None]:
    qtl = float(production_tonnes) * TONNE_TO_QUINTAL if _finite_pos(production_tonnes) else None
    be_price = round(float(total_cost) / qtl, 2) if (_finite_nonneg(total_cost) and qtl is not None and qtl > 0.0) else None
    be_prod_qtl = round(float(total_cost) / float(price_per_quintal), 2) if (_finite_nonneg(total_cost) and _finite_pos(price_per_quintal)) else None
    be_yield_t_ha = (
        round((be_prod_qtl / TONNE_TO_QUINTAL) / (float(area_acres) * ACRE_TO_HA), 4)
        if (be_prod_qtl is not None and _finite_pos(area_acres))
        else None
    )
    return {
        "break_even_price_inr_qtl": be_price,
        "break_even_production_qtl": be_prod_qtl,
        "break_even_yield_t_ha": be_yield_t_ha,
    }


def compute_financial_scenarios(
    *,
    y_lo_t_ha: float | None,
    y_pt_t_ha: float | None,
    y_hi_t_ha: float | None,
    p_lo_qtl: float | None,
    p_pt_qtl: float | None,
    p_hi_qtl: float | None,
    c_lo: float | None,
    c_pt: float | None,
    c_hi: float | None,
    area_ha: float,
) -> dict[str, Any]:
    if not all(_finite_nonneg(x) for x in (y_lo_t_ha, y_pt_t_ha, y_hi_t_ha, p_lo_qtl, p_pt_qtl, p_hi_qtl, c_lo, c_pt, c_hi)):
        return {
            "base_scenario_net": None,
            "downside_scenario_net": None,
            "upside_scenario_net": None,
            "probability_of_loss": None,
            "probability_of_exceeding_budget": None,
            "uncertainty_status": "scenario_unavailable",
        }

    base = float(y_pt_t_ha) * area_ha * TONNE_TO_QUINTAL * float(p_pt_qtl) - float(c_pt)
    down = float(y_lo_t_ha) * area_ha * TONNE_TO_QUINTAL * float(p_lo_qtl) - float(c_hi)
    up = float(y_hi_t_ha) * area_ha * TONNE_TO_QUINTAL * float(p_hi_qtl) - float(c_lo)
    return {
        "base_scenario_net": round(base, 2),
        "downside_scenario_net": round(down, 2),
        "upside_scenario_net": round(up, 2),
        "probability_of_loss": None,
        "probability_of_exceeding_budget": None,
        "uncertainty_status": "deterministic_marginal_scenario_range_uncalibrated",
    }


def run_stress_test(
    *,
    production_tonnes: float,
    price_per_quintal: float,
    cultivation_cost: float,
    yield_shock_pct: float = -20.0,
    price_shock_pct: float = -20.0,
    cost_shock_pct: float = 15.0,
    saleable_fraction: float = 0.95,
    selling_expense_inr: float = 0.0,
) -> dict[str, Any]:
    """Configurable hypothetical stress test (separate from evidence-derived estimates)."""
    base_rev = production_tonnes * TONNE_TO_QUINTAL * price_per_quintal
    base_net = base_rev - cultivation_cost

    y_shocked_net = production_tonnes * (1.0 + yield_shock_pct / 100.0) * TONNE_TO_QUINTAL * price_per_quintal - cultivation_cost
    p_shocked_net = production_tonnes * TONNE_TO_QUINTAL * price_per_quintal * (1.0 + price_shock_pct / 100.0) - cultivation_cost
    c_shocked_net = base_rev - cultivation_cost * (1.0 + cost_shock_pct / 100.0)
    combined_net = (
        production_tonnes * (1.0 + yield_shock_pct / 100.0) * saleable_fraction * TONNE_TO_QUINTAL
        * price_per_quintal * (1.0 + price_shock_pct / 100.0)
        - selling_expense_inr
        - cultivation_cost * (1.0 + cost_shock_pct / 100.0)
    )

    impacts = {
        "yield_shock_delta": round(y_shocked_net - base_net, 2),
        "price_shock_delta": round(p_shocked_net - base_net, 2),
        "cost_shock_delta": round(c_shocked_net - base_net, 2),
    }
    dominant = max(impacts, key=lambda k: abs(impacts[k]))
    return {
        "scenario_type": "hypothetical_stress_test",
        "base_net": round(base_net, 2),
        "yield_shocked_net": round(y_shocked_net, 2),
        "price_shocked_net": round(p_shocked_net, 2),
        "cost_shocked_net": round(c_shocked_net, 2),
        "combined_stress_net": round(combined_net, 2),
        "dominant_sensitivity_driver": dominant,
        "impacts": impacts,
    }
