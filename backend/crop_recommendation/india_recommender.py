"""Explainable seasonal screening. This module never fits a serving model."""

from datetime import date
from math import fsum, isclose

from .catalog import CATALOG_PATH, CATALOG_VERSION, NUTRIENTS, catalog, catalog_summary, finite, key
from .local_evidence import SOURCE_DIR, crosswalk, district_identity, file_sha256, historical_climate, historical_context, soil_categories

ENGINE_VERSION = "evidence-ranker-v1"
WEIGHTS = {
    "balanced": {"history": .25, "soil": .20, "climate": .20, "risk": .15, "water": .10, "economics": .10},
    "short_duration": {"history": .20, "soil": .20, "climate": .15, "risk": .10, "duration": .25, "water": .05, "economics": .05},
    "soil_compatibility": {"history": .20, "soil": .45, "climate": .15, "risk": .10, "water": .05, "economics": .05},
    "diversification": {"history": .25, "soil": .20, "climate": .20, "risk": .15, "water": .10, "economics": .10},
}
if any(not isclose(fsum(weights.values()), 1.0) or min(weights.values()) < 0 for weights in WEIGHTS.values()):
    raise ValueError("Crop objective weights must be nonnegative and sum to one.")
OBJECTIVES = (*WEIGHTS, "yield", "stability", "profit", "low_water", "climate_resilience", "budget")
UNAVAILABLE_OBJECTIVES = {
    "yield": "Verified yield units and a validated model are needed.",
    "stability": "Repeated comparable crop yield observations are needed.",
    "profit": "Comparable yield, cost and market price data are needed.",
    "low_water": "Crop water needs and local effective water supply are needed.",
    "climate_resilience": "Crop-specific risk response and future climate projections are needed.",
    "budget": "Crop-specific costs for this area and season are needed.",
}


def _range_fit(value, requirement):
    if value is None:
        return None
    lo, hi = requirement["min"], requirement["max"]
    if lo <= value <= hi:
        return 100.0
    width = hi - lo
    return max(0.0, 100.0 * (1.0 - max(lo - value, value - hi) / width)) if width else 0.0


def nutrient_compatibility(measurements, requirements, categories):
    """Compare available soil nutrients only on identical documented analytical bases."""
    comparisons = {}
    for nutrient in NUTRIENTS:
        measurement = measurements.get(nutrient, {})
        target = requirements.get(nutrient, {})
        value = finite(measurement.get("value"))
        values = [finite(target.get(bound)) for bound in ("min", "max")]
        compatible = (
            target.get("status") == "verified"
            and bool(target.get("source") and measurement.get("source"))
            and value is not None and value >= 0
            and target.get("basis") == "available_soil_nutrient"
            and all(target.get(field) and target[field] == measurement.get(field) for field in ("unit", "basis", "method"))
            and all(bound is not None for bound in values) and 0 <= values[0] <= values[1]
        )
        if compatible:
            lo, hi = values
            comparisons[nutrient] = {
                "status": "below_range" if value < lo else "above_range" if value > hi else "within_range",
                "score": _range_fit(value, {"min": lo, "max": hi}), "unit": target["unit"],
                "gap_to_min": max(0, lo - value), "excess_over_max": max(0, value - hi),
                "reference": {"min": lo, "max": hi, "optimal": finite(target.get("optimal")), "source": target["source"]},
                "guidance": "Review the compatible plot test with local extension before changing inputs.",
            }
        else:
            category = categories.get(nutrient, {}).get("status")
            comparisons[nutrient] = {
                "status": "measurement_basis_unverified" if measurement else "compatible_measurement_unavailable",
                "soil_health_card_category": category, "score": None,
                "guidance": "Confirm the reported low category with a plot soil test." if category == "Low" else None,
            }
    return comparisons


def _history_score(crop_years, surveyed_years, year, diversify):
    if not crop_years:
        return None
    recency = {record_year: 1 / (1 + (year - 1 - record_year) / 10) for record_year in surveyed_years}
    support = fsum(recency[y] for y in crop_years) / fsum(recency.values())
    if diversify:
        return 100 * (1 - support) if len(crop_years) >= 2 else None
    return 100 * support


def _history_support(years, year):
    return min(1.0, len(years) / 3) / (1 + (year - 1 - max(years)) / 10) if years else 0.0


def _combine(components, weights, supports):
    effective = {name: weights[name] * supports.get(name, 1) for name in weights if components.get(name) is not None}
    coverage = fsum(effective.values())
    if not coverage:
        return None, 0.0
    return fsum(components[name] * weight for name, weight in effective.items()) / coverage, coverage


def _crop_row(crop, history, climate_temperature, soil_ph, npk_tests, categories, objective, year):
    ranges = crop["ranges"]
    years = history["crop_years"].get(crop["crop_id"], [])
    ph = _range_fit(soil_ph, ranges["soil_ph"])
    nutrient = nutrient_compatibility(npk_tests, crop["verified_soil_nutrient_ranges"], categories)
    soil_parts = [value for value in (ph, *(entry["score"] for entry in nutrient.values())) if value is not None]
    # pH is half of the soil evidence budget; each compatible nutrient covers one sixth.
    soil_weights = ([.5] if ph is not None else []) + [1 / 6] * sum(entry["score"] is not None for entry in nutrient.values())
    soil_coverage = fsum(soil_weights)
    temperature_fit = _range_fit(climate_temperature, ranges["temperature"])
    components = {
        "history": _history_score(years, history["ranking_years"], year, objective == "diversification"),
        "soil": fsum(x * w for x, w in zip(soil_parts, soil_weights)) / soil_coverage if soil_parts else None,
        "climate": temperature_fit, "risk": None, "water": None, "economics": None,
    }
    if objective == "short_duration":
        # Provisional utility scale for maximum catalog duration, with a 365-day planning horizon.
        components["duration"] = max(0.0, 100 * (1 - ranges["duration"]["max"] / 365))
    supports = {
        "soil": soil_coverage,
        "history": _history_support(years, year),
        # The season proxy and crop tolerance statistics have limited comparability.
        "climate": .5,
    }
    score, coverage = _combine(components, WEIGHTS[objective], supports)
    local_signal = (components["history"] is not None or soil_coverage > 0 or temperature_fit is not None) and ph != 0
    strengths = []
    limitations = []
    if years:
        strengths.append(f"Cultivation reported in {len(years)} surveyed years for the selected district and season.")
    else:
        limitations.append("No comparable district cultivation records for this crop and season.")
    if ph == 100:
        strengths.append("Reported plot pH falls within the catalog range.")
    elif ph is not None:
        limitations.append("Reported plot pH falls outside the catalog range.")
    if temperature_fit == 100:
        strengths.append("The available temperature proxy falls within the catalog screening range.")
    elif temperature_fit is not None:
        limitations.append("The temperature proxy falls outside the catalog screening range.")
    if not soil_parts:
        limitations.append("Compatible plot soil measurements are unavailable.")
    if not crop["verified_soil_nutrient_ranges"]:
        limitations.append("Crop NPK requirements need verified units and methods.")
    if objective == "diversification" and components["history"] is None:
        local_signal = False
    return {
        "crop": crop["display_name"], "crop_id": crop["crop_id"], "source_crop": crop["source_name"],
        "suitability_score": round(score * coverage, 2) if score is not None and score > 0 and local_signal else None,
        "observed_component_fit": round(score, 2) if score is not None and local_signal else None,
        "score_coverage": round(coverage, 4) if local_signal else 0,
        "confidence": "Moderate" if local_signal and coverage >= .40 else "Limited",
        "historical_median_yield_t_ha": None, "historical_mean_yield_t_ha": None, "historical_yield_std_t_ha": None,
        "historical_years": years, "historical_observations": len(years),
        "historical_last_year": max(years, default=None),
        "historical_recent_five_years": [record_year for record_year in years if record_year >= year - 5],
        "growth_duration_days": [ranges["duration"]["min"], ranges["duration"]["max"]],
        "water_mm_season": None, "crop_water_reference": crop["indicative_crop_water_need"],
        "base_npk_kg_ha": None, "nutrient_compatibility": nutrient,
        "why_this_crop": strengths, "limitations": limitations,
        "score_components": {name: None if value is None else round(value, 4) for name, value in components.items()},
    }


def recommend_crops(
    *, state_name, district_name, season=None, village_name=None, block_name=None,
    soil_ph=None, nitrogen=None, phosphorus=None, potassium=None, temperature=None, rainfall=None,
    npk_tests=None, objective="balanced", area_hectares=None, budget=None, water_source=None, top_k=5,
):
    if objective not in OBJECTIVES:
        raise ValueError(f"Unsupported crop objective: {objective}")
    today = date.today()
    identity = district_identity(state_name, district_name, today)
    history = historical_context(state_name, identity, season, today.year)
    climate = historical_climate(state_name, identity, season, today.year)
    soil = soil_categories(state_name, district_name, village_name, block_name)
    exact = bool(key(state_name) and key(district_name) and (
        key(district_name) in map(key, history["original_district_names"])
        or soil["district_match"] or soil["village_match"] == "exact"
        or (climate["status"] == "available" and identity["match_type"] == "name")
    ))
    regional_evidence = exact or (identity["match_type"] == "rename" and bool(history["rows"] or climate["source"]))
    effective_objective = objective if objective in WEIGHTS else "balanced"
    soil_ph, temperature, rainfall = map(finite, (soil_ph, temperature, rainfall))
    temperature_used = temperature if temperature is not None else climate["seasonal_temperature_c"]
    rows = [_crop_row(crop, history, temperature_used, soil_ph, npk_tests or {}, soil["measurements"], effective_objective, today.year)
            for crop in catalog() if crop["rankable"]]
    eligible = [row for row in rows if row["suitability_score"] is not None]
    eligible.sort(key=lambda row: (-row["suitability_score"], -row["score_coverage"], row["crop"].casefold()))
    selected = eligible[:top_k]
    for index, row in enumerate(selected, 1):
        row["rank"] = index
    if not selected:
        selected = sorted(rows, key=lambda row: row["crop"].casefold())[:top_k]
    return {
        "status": "screened" if eligible else "insufficient_evidence",
        "methodology": "Provisional suitability screening using comparable district-season records, plot soil evidence and a temperature proxy.",
        "versions": {"engine": ENGINE_VERSION, "catalog": CATALOG_VERSION, "crosswalk": crosswalk()["version"],
                     "catalog_sha256": file_sha256(CATALOG_PATH),
                     "crosswalk_sha256": file_sha256(SOURCE_DIR / "district_crosswalk.json")},
        "score_is_probability": False,
        "objective": {"requested": objective, "applied": effective_objective,
                      "status": "fallback" if objective != effective_objective else "applied",
                      "reason": UNAVAILABLE_OBJECTIVES.get(objective), "weights": WEIGHTS[effective_objective]},
        "location": {"state": state_name, "district": district_name, "block": block_name, "village": village_name,
                     "exact_match": exact, "regional_evidence": regional_evidence, "archive_match": identity,
                     "village_match": soil["village_match"], "village_coordinate_status": "unverified"},
        "inputs": {"season": season, "soil": {"pH": soil_ph, "N": finite(nitrogen), "P": finite(phosphorus), "K": finite(potassium)},
                   "legacy_npk_use": "unscored_unitless_observations", "typed_npk": npk_tests or {},
                   "scenario_temperature_c": temperature, "scenario_rainfall_mm_unscored": rainfall, "as_of_year": today.year},
        "evidence": {
            "catalog": catalog_summary(), "history": {name: value for name, value in history.items() if name != "crop_years"},
            "historical_rows": history["rows"], "production_history_district_match": bool(history["rows"]),
            "climate": climate, "climate_source": climate["source"] or "unavailable",
            "temperature_input_source": "user_scenario" if temperature is not None else climate["source"],
            "future_climate": {"status": "unavailable", "candidate_source": "NASA NEX-GDDP-CMIP6",
                               "reason": "A region-matched ensemble, scenario, baseline and projection period have not been validated."},
            "live_weather": {"status": "separate", "endpoint": "/api/weather", "used_in_ranking": False},
            "soil": soil, "soil_source": soil["status"],
            "model": {"name": None, "deployed": False, "metrics": None, "decision": "Verified targets and comparative held-out evaluation are required."},
            "coverage_rules": "Screening points are the sum of supported weighted components. Evidence coverage reports their share of the full weight budget.",
            "confidence_rules": "Moderate at 40% evidence coverage. Limited below 40%. These are provisional evidence labels.",
        },
        "feasibility": {"status": "unavailable", "area_hectares": finite(area_hectares), "budget_inr": finite(budget),
                        "water_source": water_source, "estimated_net_return_inr": None,
                        "missing": ["compatible price and yield", "crop and season input costs", "available irrigation volume"]},
        "recommendations": selected, "top_crops": selected,
    }
