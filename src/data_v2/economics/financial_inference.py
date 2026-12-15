"""
Phase 4C Checkpoint 6: Combined Research-Only Financial Feasibility &
Profitability Estimation Interface.
Not connected to the deployed A0-A6 / ADIE-1 recommendation engine.
"""
from __future__ import annotations

from datetime import date
from typing import Any

from src.data_v2.economics.cost_inference import estimate_cultivation_cost
from src.data_v2.economics.financial_calculator import (
    ACRE_TO_HA,
    classify_budget_feasibility,
    compute_break_even,
    compute_budget_metrics,
    compute_financial_scenarios,
    compute_gross_revenue,
    compute_returns,
)
from src.data_v2.economics.financial_gates import evaluate_financial_gates
from src.data_v2.economics.market_price_inference import forecast_harvest_price
from src.data_v2.physical_yield_inference import estimate_physical_yield_and_production


def estimate_crop_financial_feasibility(
    *,
    state: str,
    district: str,
    budget_inr: float,
    land_area_acres: float,
    crop_id: str,
    decision_date: str | date | None = None,
    cost_concept: str = "A2",
) -> dict[str, Any]:
    """
    Combine physical yield, cultivation cost, and harvest-price forecasts
    under strict freshness and unit-compatibility gates.
    """
    if land_area_acres <= 0 or budget_inr < 0:
        raise ValueError("land_area_acres must be > 0 and budget_inr must be >= 0.")

    dt = date.today() if decision_date is None else (date.fromisoformat(decision_date) if isinstance(decision_date, str) else decision_date)
    area_ha = float(land_area_acres) * ACRE_TO_HA

    y_res = estimate_physical_yield_and_production(
        state=state,
        district=district,
        crop_id=crop_id,
        land_area_acres=land_area_acres,
        as_of_year=min(dt.year, 2022),
    )
    c_sel = estimate_cultivation_cost(
        state=state,
        district=district,
        crop_id=crop_id,
        land_area_acres=land_area_acres,
        as_of_date=dt,
        cost_concept=cost_concept,
    )
    c_a2 = c_sel if cost_concept == "A2" else estimate_cultivation_cost(state=state, district=district, crop_id=crop_id, land_area_acres=land_area_acres, as_of_date=dt, cost_concept="A2")
    c_fl = c_sel if cost_concept == "A2+FL" else estimate_cultivation_cost(state=state, district=district, crop_id=crop_id, land_area_acres=land_area_acres, as_of_date=dt, cost_concept="A2+FL")
    c_c2 = c_sel if cost_concept == "C2" else estimate_cultivation_cost(state=state, district=district, crop_id=crop_id, land_area_acres=land_area_acres, as_of_date=dt, cost_concept="C2")

    p_res = forecast_harvest_price(
        state=state,
        district=district,
        crop_id=crop_id,
        season=y_res.get("season_key"),
        decision_date=dt,
    )

    gates = evaluate_financial_gates(crop_id=crop_id, yield_res=y_res, cost_res=c_sel, price_res=p_res)

    # Budget feasibility & metrics (available whenever cost evidence exists)
    b_metrics = compute_budget_metrics(
        budget_inr=budget_inr,
        total_cost=c_sel.get("estimated_total_cost"),
        cost_per_acre=c_sel.get("historical_cost_per_acre"),
    )
    b_class = classify_budget_feasibility(
        budget_inr=budget_inr,
        land_area_acres=land_area_acres,
        total_cost=c_sel.get("estimated_total_cost"),
        cost_lower=c_sel.get("estimated_cost_lower"),
        cost_upper=c_sel.get("estimated_cost_upper"),
        is_cost_fresh=gates["cost_fresh"],
    )

    # Revenue, returns, break-even, scenarios ONLY when unit_compatible
    if gates["unit_compatible"]:
        gross_rev = compute_gross_revenue(
            production_tonnes=y_res.get("estimated_total_production"),
            price_per_quintal=p_res.get("predicted_harvest_price"),
        )
        rets = compute_returns(
            gross_revenue=gross_rev,
            cost_a2=c_a2.get("estimated_total_cost"),
            cost_a2_fl=c_fl.get("estimated_total_cost"),
            cost_c2=c_c2.get("estimated_total_cost"),
            selected_cost=c_sel.get("estimated_total_cost"),
        )
        be = compute_break_even(
            total_cost=c_sel.get("estimated_total_cost"),
            production_tonnes=y_res.get("estimated_total_production"),
            price_per_quintal=p_res.get("predicted_harvest_price"),
            area_acres=land_area_acres,
        )
        yi = y_res.get("interval_90_yield_per_ha") or [None, None]
        scen = compute_financial_scenarios(
            y_lo_t_ha=yi[0],
            y_pt_t_ha=y_res.get("predicted_yield_per_hectare"),
            y_hi_t_ha=yi[1],
            p_lo_qtl=p_res.get("lower_price_estimate"),
            p_pt_qtl=p_res.get("predicted_harvest_price"),
            p_hi_qtl=p_res.get("upper_price_estimate"),
            c_lo=c_sel.get("estimated_cost_lower"),
            c_pt=c_sel.get("estimated_total_cost"),
            c_hi=c_sel.get("estimated_cost_upper"),
            area_ha=area_ha,
        )
    else:
        gross_rev = None
        rets = {"return_over_a2": None, "return_over_a2_fl": None, "return_over_c2": None, "return_on_selected_cost_pct": None}
        be = {"break_even_price_inr_qtl": None, "break_even_production_qtl": None, "break_even_yield_t_ha": None}
        scen = {"base_scenario_net": None, "downside_scenario_net": None, "upside_scenario_net": None, "probability_of_loss": None, "probability_of_exceeding_budget": None, "uncertainty_status": "scenario_unavailable"}

    limitations = list(dict.fromkeys(y_res.get("limitations", []) + c_sel.get("limitations", []) + p_res.get("limitations", []) + gates["gate_reasons"]))
    if gross_rev is not None:
        limitations.append("Gross revenue assumes 100% full-production sale at wholesale mandi reference price; post-harvest losses and selling expenses excluded.")

    return {
        "crop_id": crop_id,
        "state": y_res.get("state_key"),
        "district": y_res.get("district_key"),
        "season": y_res.get("season_key"),
        "decision_date": dt.isoformat(),
        "land_area_acres": round(float(land_area_acres), 4),
        "land_area_hectares": round(area_ha, 4),
        "budget_inr": round(float(budget_inr), 2),
        "predicted_yield": y_res.get("predicted_yield_per_hectare"),
        "yield_unit": y_res.get("yield_unit"),
        "expected_production": y_res.get("estimated_total_production"),
        "production_unit": y_res.get("production_unit"),
        "predicted_harvest_price": p_res.get("predicted_harvest_price"),
        "price_unit": p_res.get("price_unit"),
        "estimated_cultivation_cost": c_sel.get("estimated_total_cost"),
        "cost_concept": cost_concept,
        "gross_revenue_estimate": gross_rev,
        "return_over_a2": rets["return_over_a2"],
        "return_over_a2_fl": rets["return_over_a2_fl"],
        "return_over_c2": rets["return_over_c2"],
        "return_on_selected_cost_pct": rets["return_on_selected_cost_pct"],
        "budget_utilization_pct": b_metrics["budget_utilization_pct"],
        "remaining_budget": b_metrics["remaining_budget"],
        "additional_budget_required": b_metrics["additional_budget_required"],
        "maximum_affordable_acres": b_metrics["maximum_affordable_acres"],
        "break_even_price": be["break_even_price_inr_qtl"],
        "break_even_yield": be["break_even_yield_t_ha"],
        "downside_scenario": scen["downside_scenario_net"],
        "upside_scenario": scen["upside_scenario_net"],
        "probability_of_loss": scen["probability_of_loss"],
        "probability_of_exceeding_budget": scen["probability_of_exceeding_budget"],
        "budget_feasibility_status": b_class["operational_budget_feasibility"],
        "historical_budget_feasibility_status": b_class["historical_budget_feasibility"],
        "operational_financial_status": gates["operational_financial_status"],
        "historical_research_status": gates["historical_research_status"],
        "financial_uncertainty_status": scen["uncertainty_status"],
        "source_provenance": {
            "yield": y_res.get("prediction_mode"),
            "cost": c_sel.get("source"),
            "price": p_res.get("forecast_method"),
        },
        "geographic_resolution": {
            "yield": y_res.get("prediction_mode"),
            "cost": c_sel.get("geographic_resolution"),
            "price": p_res.get("geographic_resolution"),
        },
        "evidence_freshness": {
            "yield_years": y_res.get("evidence_freshness_years"),
            "cost_years": c_sel.get("evidence_freshness"),
            "price_status": p_res.get("freshness_status"),
            "effective_price_lead_days": gates["effective_lead_days"],
        },
        "model_versions": {
            "yield_model": "physical_yield_v2",
            "price_model": "market_price_v2",
            "cost_contract": "4A.1.0",
        },
        "limitations": limitations,
    }


def compare_candidate_crops(
    *,
    state: str,
    district: str,
    budget_inr: float,
    land_area_acres: float,
    candidate_crop_ids: list[str],
    decision_date: str | date | None = None,
    cost_concept: str = "A2",
) -> list[dict[str, Any]]:
    """Evaluate a list of agronomically eligible candidates without altering rankings."""
    return [
        estimate_crop_financial_feasibility(
            state=state,
            district=district,
            budget_inr=budget_inr,
            land_area_acres=land_area_acres,
            crop_id=cid,
            decision_date=decision_date,
            cost_concept=cost_concept,
        )
        for cid in candidate_crop_ids
    ]
