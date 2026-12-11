"""Independent evidence-confidence evaluator decoupled from suitability scores."""
from __future__ import annotations


def assess_evidence_confidence(
    *,
    scope: dict,
    climate: dict,
    history_crop: dict | None,
    farmer_soil: dict,
    district_shc: dict,
    irrigation_supplied: bool = False,
    water_supplied: bool = False,
) -> dict:
    """
    Compute standalone evidence confidence ('High', 'Moderate', 'Limited') from 0-100 points:
      - Geographic match quality (0-25)
      - Historical climate coverage (0-25)
      - Historical district-crop records (0-25)
      - Soil provenance & completeness (0-15)
      - Farmer water/irrigation input & reference completeness (0-10)
    """
    points = 0
    missing: list[str] = []
    factors: list[str] = []

    # 1. Geographic matching (25)
    m_status = scope.get("match_status", "exact_name")
    has_any_data = climate.get("coverage_years", 0) > 0 or bool(history_crop) or district_shc.get("status") == "available"
    if not has_any_data or m_status == "boundary_review":
        geo_pts = 8 if m_status == "boundary_review" else 0
        if m_status == "boundary_review":
            missing.append("Administrative boundary split detected; historical & SHC averages not borrowed.")
        else:
            missing.append("No matching district datasets located for this state/district pair.")
    elif m_status == "alias_matched":
        geo_pts = 22
        factors.append("Matched via verified Indian district rename/spelling crosswalk.")
    else:
        geo_pts = 25
        factors.append("Exact district alignment across available layers.")
    points += geo_pts

    # 2. Climate coverage (25)
    clim_yrs = climate.get("coverage_years", 0)
    if clim_yrs >= 8 and climate.get("seasonal_tmean_c") is not None:
        clim_pts = 25
        factors.append(f"{clim_yrs} valid seasonal climate years available.")
    elif clim_yrs >= 5:
        clim_pts = 18
        factors.append(f"{clim_yrs} valid seasonal climate years available (moderate window).")
    elif clim_yrs > 0:
        clim_pts = 9
        missing.append("Limited seasonal climate year coverage (<5 years).")
    else:
        clim_pts = 0
        missing.append("District historical climate data unavailable.")
    points += clim_pts

    # 3. Historical cultivation & yield records (25)
    hist_yrs = len((history_crop or {}).get("years_grown", []))
    has_yield = (history_crop or {}).get("median_yield_ratio") is not None
    if hist_yrs >= 5 and has_yield:
        hist_pts = 25
        factors.append(f"Crop observed in {hist_yrs} historical district-season years.")
    elif hist_yrs >= 2:
        hist_pts = 16
        factors.append(f"Crop observed in {hist_yrs} historical district-season years.")
    elif hist_yrs == 1:
        hist_pts = 8
        missing.append("Only 1 historical crop-year observed for this district and season.")
    else:
        hist_pts = 0
        missing.append("No prior district-season cultivation record for this crop.")
    points += hist_pts

    # 4. Soil provenance (15)
    if farmer_soil.get("status") == "available":
        comp = float(farmer_soil.get("completeness", 0.25))
        soil_pts = round(10 + 5 * comp)
        factors.append("Farmer-provided plot soil measurements used.")
    elif district_shc.get("status") == "available":
        soil_pts = 8
        missing.append("Plot soil test not entered (using district Soil Health Card context only).")
    else:
        soil_pts = 0
        missing.append("Neither plot soil test nor district Soil Health Card summary available.")
    points += soil_pts

    # 5. Water/irrigation & reference inputs (10)
    if irrigation_supplied and water_supplied:
        water_pts = 10
        factors.append("Irrigation method and water availability specified.")
    elif irrigation_supplied or water_supplied:
        water_pts = 6
        missing.append("Either irrigation method or water availability was left unspecified.")
    else:
        water_pts = 3
        missing.append("Irrigation method and water availability defaulted to seasonal norms.")
    points += water_pts

    level = "High" if points >= 70 else "Moderate" if points >= 42 else "Limited"
    return {
        "level": level,
        "confidence_score": int(points),
        "factors": factors,
        "missing_indicators": missing,
    }
