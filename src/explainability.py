"""Per-crop structured Explainable AI (XAI) generator referencing concrete numbers."""
from __future__ import annotations


def build_crop_explanation(
    *,
    crop: dict,
    rank: int | None,
    final_score: float | None,
    agronomic: dict,
    confidence: dict,
    climate: dict,
    history_crop: dict | None,
    farmer_soil: dict,
    district_shc: dict,
    season: str,
    irrigation_method: str | None,
    water_availability: str | None,
    ml_details: dict,
) -> dict:
    """Build 7-section farmer- and scientist-readable explanations without fabricated claims."""
    name = crop["crop_name"]
    strengths: list[str] = []
    limitations: list[str] = list(agronomic.get("ineligible_reasons", []))
    risks: list[str] = []

    # B. Soil explanation
    if farmer_soil.get("status") == "available":
        f_parts = []
        if farmer_soil.get("ph") is not None:
            f_parts.append(f"pH {farmer_soil['ph']:.1f} ({farmer_soil['ph_category']})")
        if farmer_soil.get("nitrogen") is not None:
            f_parts.append(f"N {farmer_soil['nitrogen']:.0f} kg/ha ({farmer_soil['nitrogen_category']})")
        if farmer_soil.get("phosphorus") is not None:
            f_parts.append(f"P {farmer_soil['phosphorus']:.0f} kg/ha ({farmer_soil['phosphorus_category']})")
        if farmer_soil.get("potassium") is not None:
            f_parts.append(f"K {farmer_soil['potassium']:.0f} kg/ha ({farmer_soil['potassium_category']})")
        soil_text = (
            f"Farmer plot soil test ({', '.join(f_parts)}) evaluated against {name} optimal pH "
            f"{crop['ph_min']:.1f}–{crop['ph_max']:.1f} (status: {agronomic['soil_ph_status'].replace('_', ' ')})."
        )
        if agronomic["soil_ph_status"] == "optimal":
            strengths.append(f"Plot soil pH ({farmer_soil['ph']:.1f}) fits {name} ({crop['ph_min']:.1f}–{crop['ph_max']:.1f}).")
        elif agronomic["soil_score"] is not None and agronomic["soil_score"] < 55:
            limitations.append(f"Soil pH {farmer_soil['ph']:.1f} deviates from {name} range ({crop['ph_min']:.1f}–{crop['ph_max']:.1f}).")
    elif district_shc.get("status") == "available":
        nutrients = district_shc.get("nutrients", {})
        top_summary = ", ".join(
            f"{k}: {v['dominant_category']} ({v['dominant_percent']:.0f}%)"
            for k, v in list(nutrients.items())[:4]
        )
        soil_text = (
            f"No plot lab test provided; showing {district_shc.get('survey_year', 'recent')} district Soil Health Card "
            f"sample distributions ({top_summary}). These are district sample shares, not plot measurements."
        )
        if agronomic.get("shc_notes"):
            risks.extend(agronomic["shc_notes"])
        limitations.append("Enter an individual plot soil test for plot-specific pH and nutrient verification.")
    else:
        soil_text = (
            f"{name} prefers pH {crop['ph_min']:.1f}–{crop['ph_max']:.1f}. Both individual soil test and regional "
            "Soil Health Card context are unavailable for this location."
        )
        limitations.append("Soil measurements and regional Soil Health Card coverage are missing.")

    # C. Climate explanation
    tmean = climate.get("seasonal_tmean_c")
    rain = climate.get("seasonal_rainfall_mm")
    rain_scope = climate.get("rain_scope")
    scope_labels = {
        "kharif_jun_sep": "Kharif seasonal rainfall (Jun-Sep)",
        "monsoon": "monsoon seasonal rainfall",
        "rabi_oct_mar": "Rabi cross-year seasonal rainfall (Oct-Mar)",
        "summer_mar_may": "Summer/Zaid seasonal rainfall (Mar-May)",
        "post_monsoon_oct_dec": "Post-monsoon seasonal rainfall (Oct-Dec)",
        "annual": "annual rainfall",
    }
    if tmean is not None and rain is not None:
        rain_label = scope_labels.get(rain_scope, "seasonal rainfall")
        s_rmin = agronomic.get("seasonal_rain_min_mm", crop["rain_min"])
        s_rmax = agronomic.get("seasonal_rain_max_mm", crop["rain_max"])
        climate_text = (
            f"{season} district median temperature {tmean:.1f}°C (catalog {crop['temp_min']:.0f}–{crop['temp_max']:.0f}°C) "
            f"and {rain_label} {rain:.0f} mm (window-scaled catalog {s_rmin:.0f}–{s_rmax:.0f} mm)."
        )
        if (agronomic.get("temperature_score") or 0) >= 85:
            strengths.append(f"{season} temperature ({tmean:.1f}°C) matches {name} requirements.")
        elif (agronomic.get("temperature_score") or 100) < 60:
            risks.append(f"{season} temperature ({tmean:.1f}°C) nears stress boundaries for {name}.")
        if (climate.get("rainfall_cv") or 0) >= 0.30:
            risks.append(f"High inter-annual rainfall variability (CV {climate['rainfall_cv']:.2f}).")
        if (climate.get("dry_days") or 0) >= 240:
            risks.append(f"High annual dry-day frequency ({climate['dry_days']:.0f} days/yr median).")
    elif tmean is not None and rain is None:
        climate_text = (
            f"{season} district median temperature {tmean:.1f}°C (catalog {crop['temp_min']:.0f}–{crop['temp_max']:.0f}°C), "
            f"but seasonal rainfall data is unavailable ({rain_scope or 'missing_seasonal'})."
        )
        limitations.append(f"{season} seasonal rainfall observations are missing for this district.")
    else:
        climate_text = (
            f"District historical climate data is unavailable; {name} catalog requires "
            f"{crop['temp_min']:.0f}–{crop['temp_max']:.0f}°C and {crop['rain_min']:.0f}–{crop['rain_max']:.0f} mm."
        )
        limitations.append("District historical climate series unavailable.")

    # D. Historical performance explanation
    if history_crop and history_crop.get("years_grown"):
        yrs = history_crop["years_grown"]
        med_r = history_crop.get("median_yield_ratio")
        y_trend = history_crop.get("yield_trend_pct_per_yr")
        pct = history_crop.get("within_crop_percentile")
        hist_text = (
            f"Cultivated in {len(yrs)} historical {season} years ({min(yrs)}–{max(yrs)})."
        )
        if med_r is not None:
            hist_text += (
                f" Median provisional ratio {med_r:.2f} production-units/area-unit"
                + (f" ({pct:.0f}th percentile nationally for {name})" if pct is not None else "")
                + "."
            )
        if y_trend is not None:
            hist_text += f" Historical ratio trend {y_trend:+.1f}%/yr."
            if y_trend >= 1.0:
                strengths.append(f"Positive district productivity trend ({y_trend:+.1f}%/yr) across {len(yrs)} years.")
            elif y_trend <= -2.0:
                risks.append(f"Declining historical yield ratio trend ({y_trend:+.1f}%/yr).")
        strengths.append(f"Established local track record ({len(yrs)} {season} seasons recorded through {max(yrs)}).")
    else:
        hist_text = f"No historical {season} cultivation records found for {name} in this district archive (1997–2015)."
        limitations.append(f"No prior district {season} archive observations for {name}.")

    # E. Water & irrigation explanation
    irr_disp = irrigation_method or "Not specified"
    wat_disp = water_availability or "Not specified"
    fao_note = f" Reference water need: {crop['water_need_json']['min']}–{crop['water_need_json']['max']} mm." if crop.get("water_need_json") else ""
    water_text = (
        f"Irrigation: {irr_disp}; Water availability: {wat_disp}. Seasonal rainfall moisture score "
        f"{agronomic.get('water_score', 'N/A')}/100 against {crop['rain_min']:.0f}–{crop['rain_max']:.0f} mm catalog band.{fao_note}"
    )

    # F. Growth duration explanation
    duration_text = (
        f"Catalog growth cycle {crop['duration_min']:.0f}–{crop['duration_max']:.0f} days "
        f"(season fit score: {agronomic.get('duration_score', 'N/A')}/100 for {season})."
    )
    if (agronomic.get("duration_score") or 100) < 60:
        limitations.append(f"Long minimum cycle ({crop['duration_min']:.0f} days) exceeds typical {season} window.")

    # Concise executive summary
    summary = (
        f"{name} (Rank {rank if rank else '-'}, score {final_score if final_score is not None else 'N/A'}/100, "
        f"{confidence['level']} evidence): "
        + (strengths[0] if strengths else f"Screened with {agronomic.get('agronomic_score', 'N/A')}/100 agronomic fit.")
    )

    if ml_details.get("suitability_prob") is not None:
        ml_text = (
            f"ML suitability signal: {ml_details['suitability_prob']*100:.1f}% seasonal viability pattern"
            + (
                f"; relative crop productivity index {ml_details['rel_yield_pct']:.0f}/100."
                if ml_details.get("rel_yield_pct") is not None else "."
            )
        )
    else:
        ml_text = "Ranked with transparent agronomic + historical rules (ML signal unavailable for missing history)."

    return {
        "summary": summary,
        "soil": soil_text,
        "climate": climate_text,
        "historical_performance": hist_text,
        "water_irrigation": water_text,
        "duration": duration_text,
        "ml_insight": ml_text,
        "strengths": strengths[:4],
        "limitations": list(dict.fromkeys(limitations))[:4],
        "risk_factors": list(dict.fromkeys(risks))[:4],
        "missing_indicators": confidence.get("missing_indicators", []),
    }
