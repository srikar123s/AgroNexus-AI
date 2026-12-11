"""Agronomic eligibility and suitability scoring using catalog bounds and local conditions."""
from __future__ import annotations

import numpy as np

from .preprocessing import norm_season
from .soil_analysis import score_soil_suitability

SEASON_HORIZONS_DAYS = {
    "kharif": (80.0, 175.0),
    "rabi": (75.0, 160.0),
    "summer": (45.0, 120.0),
    "autumn": (75.0, 150.0),
    "winter": (75.0, 155.0),
    "wholeyear": (150.0, 400.0),
}

IRRIGATED_METHODS = {"canal", "borewell", "openwell", "drip", "sprinkler", "mixed", "irrigated"}


def seasonal_rain_bounds(
    rain_min: float,
    rain_max: float,
    season: str,
    dur_min: float,
    dur_max: float,
) -> tuple[float, float]:
    """
    Scale FAO EcoCrop annual-equivalent rainfall requirements [rain_min, rain_max]
    to the crop's active seasonal growing window (clipped to [0.25, 1.0]) so seasonal
    rainfall totals (Kharif/Rabi/Summer) are compared on compatible time scales.
    """
    s_key = norm_season(season)
    if s_key == "wholeyear" or float(dur_min) >= 240.0:
        return float(rain_min), float(rain_max)
    _, h_hi = SEASON_HORIZONS_DAYS.get(s_key, (75.0, 160.0))
    crop_mid = 0.5 * (float(dur_min) + float(dur_max))
    eff_days = max(30.0, min(crop_mid, float(h_hi)))
    frac = float(np.clip(eff_days / 365.0, 0.25, 1.0))
    return round(float(rain_min) * frac, 2), round(float(rain_max) * frac, 2)


def range_suitability(value: float | None, low: float, high: float, *, soft_margin: float = 0.0) -> float | None:
    """Piecewise range fit (0-100): 100 inside [low, high] peaking near midpoint, decaying outside."""
    if value is None or not np.isfinite(value):
        return None
    low, high = float(low), float(high)
    if low > high:
        return None
    width = max(high - low, 1e-6)
    if low <= value <= high:
        mid = (low + high) / 2.0
        half = width / 2.0
        return round(float(100.0 - 15.0 * abs(value - mid) / half), 2)
    effective_lo = low - soft_margin
    if effective_lo <= value < low:
        return round(float(max(45.0, 88.0 - 35.0 * (low - value) / max(soft_margin, 1.0))), 2)
    dist = (effective_lo - value) if value < effective_lo else (value - high)
    return round(float(max(0.0, 75.0 - 75.0 * dist / max(width, 1.0))), 2)


def evaluate_agronomic_suitability(
    crop: dict,
    climate: dict,
    farmer_soil: dict,
    district_shc: dict,
    *,
    season: str = "Kharif",
    irrigation_method: str | None = None,
    water_availability: str | None = None,
) -> dict:
    """Compute rule-based agronomic eligibility and sub-scores (0-100) cleanly across available layers."""
    ineligible_reasons: list[str] = []

    # 1. Thermal fit
    tmean = climate.get("seasonal_tmean_c")
    tmin = climate.get("seasonal_tmin_c")
    tmax = climate.get("seasonal_tmax_c")
    temp_min, temp_max = float(crop["temp_min"]), float(crop["temp_max"])
    raw_temp_score = range_suitability(tmean, temp_min, temp_max)
    temp_score = raw_temp_score
    if temp_score is not None:
        if tmin is not None and tmin < temp_min - 5.0:
            temp_score = max(0.0, temp_score - 15.0)
        if tmax is not None and tmax > temp_max + 6.0:
            temp_score = max(0.0, temp_score - 15.0)
        if tmean < temp_min - 9.0 or tmean > temp_max + 9.0:
            ineligible_reasons.append(
                f"Seasonal temperature ({tmean:.1f}°C) is far outside {crop['crop_name']} bounds ({temp_min:.0f}–{temp_max:.0f}°C)."
            )

    # 2. Rainfall + Irrigation / Water compatibility (strictly on compatible seasonal window)
    rain_mm = climate.get("seasonal_rainfall_mm")
    raw_rain_min, raw_rain_max = float(crop["rain_min"]), float(crop["rain_max"])
    rain_min, rain_max = seasonal_rain_bounds(
        raw_rain_min,
        raw_rain_max,
        season=season,
        dur_min=float(crop["duration_min"]),
        dur_max=float(crop["duration_max"]),
    )
    irr_norm = (irrigation_method or "").strip().lower().replace(" ", "").replace("_", "")
    water_norm = (water_availability or "").strip().lower()
    has_irrigation = irr_norm in IRRIGATED_METHODS
    water_high = water_norm in {"high", "reliable year-round", "reliable"}
    water_low = water_norm in {"low", "rain-dependent"}

    # Irrigated farms can compensate for lower natural rainfall when moderate/high water exists
    irr_buffer_mm = 0.0
    if has_irrigation and not water_low:
        irr_buffer_mm = max(120.0, 0.55 * rain_min) if water_high else max(75.0, 0.35 * rain_min)

    raw_rain_score = range_suitability(rain_mm, rain_min, rain_max, soft_margin=0.0)
    rain_score = range_suitability(rain_mm, rain_min, rain_max, soft_margin=irr_buffer_mm)
    water_score = rain_score
    if water_score is not None:
        if has_irrigation and water_high and rain_mm is not None and rain_mm < rain_min:
            water_score = round(min(92.0, max(water_score, 68.0)), 2)
        elif not has_irrigation and water_low and rain_mm is not None and rain_mm < rain_min * 0.65:
            water_score = round(max(0.0, water_score - 18.0), 2)
            if rain_mm < rain_min * 0.35:
                ineligible_reasons.append(
                    f"Rainfed low-water setting ({rain_mm:.0f} mm) falls well below {crop['crop_name']} moisture range ({rain_min:.0f}–{rain_max:.0f} mm)."
                )
        if rain_mm is not None and rain_mm > rain_max * 1.8 and crop["crop_id"] not in {"rice", "jute", "mesta", "arecanut"}:
            water_score = round(max(15.0, water_score - 12.0), 2)

    # 3. Soil suitability (Farmer test > 12-nutrient District SHC > unavailable)
    soil_res = score_soil_suitability(crop, farmer_soil, district_shc)
    if not soil_res["eligible"]:
        ineligible_reasons.append(
            f"Farmer soil pH ({farmer_soil['ph']:.1f}) lies far outside {crop['crop_name']} tolerance ({crop['ph_min']:.1f}–{crop['ph_max']:.1f})."
        )

    # 4. Duration / Season compatibility
    s_key = norm_season(season)
    h_lo, h_hi = SEASON_HORIZONS_DAYS.get(s_key, (70.0, 175.0))
    dur_min, dur_max = float(crop["duration_min"]), float(crop["duration_max"])
    if s_key != "wholeyear" and dur_min > h_hi + 45.0:
        duration_score = round(max(15.0, 65.0 - 0.35 * (dur_min - h_hi)), 2)
    elif dur_max < h_lo - 25.0:
        duration_score = 75.0
    else:
        overlap = max(0.0, min(dur_max, h_hi) - max(dur_min, h_lo))
        span = max(dur_max - dur_min, 1.0)
        duration_score = round(float(np.clip(72.0 + 28.0 * min(1.0, overlap / min(span, h_hi - h_lo)), 55.0, 100.0)), 2)

    # Aggregate over available components only (never count missing as 100)
    parts = [
        ("climate", temp_score, 0.35),
        ("water", water_score, 0.25),
        ("soil", soil_res["soil_score"], 0.25),
        ("duration", duration_score, 0.15),
    ]
    supported = [(val, w) for _, val, w in parts if val is not None]
    if supported:
        w_sum = sum(w for _, w in supported)
        agronomic_score = round(sum(v * w for v, w in supported) / w_sum, 2)
    else:
        agronomic_score = None

    # Climate combined score (temperature + seasonal moisture alignment)
    clim_parts = [v for v in (temp_score, rain_score) if v is not None]
    climate_score = round(sum(clim_parts) / len(clim_parts), 2) if clim_parts else None

    return {
        "agronomic_score": agronomic_score,
        "climate_score": climate_score,
        "temperature_score": round(temp_score, 2) if temp_score is not None else None,
        "raw_temperature_score": round(raw_temp_score, 2) if raw_temp_score is not None else None,
        "rainfall_score": round(rain_score, 2) if rain_score is not None else None,
        "raw_rainfall_score": round(raw_rain_score, 2) if raw_rain_score is not None else None,
        "seasonal_rain_min_mm": rain_min,
        "seasonal_rain_max_mm": rain_max,
        "water_score": round(water_score, 2) if water_score is not None else None,
        "soil_score": soil_res["soil_score"],
        "soil_provenance": soil_res["provenance"],
        "soil_ph_status": soil_res["ph_status"],
        "shc_notes": soil_res["shc_notes"],
        "duration_score": duration_score,
        "eligible": len(ineligible_reasons) == 0,
        "ineligible_reasons": ineligible_reasons,
    }
