"""Phase A: Irrigation & Crop Water Intelligence (FAO-56 + V3 Repository + Weather).

Reuses the existing 53-crop FAO-56 Kc / 39-crop growth stage / 46-crop root depth &
depletion-fraction dataset in `data/processed_v3/water/crop_water_requirements_v3.parquet`,
EcoCrop duration fallback (`74/74` crops), CGWB 2025 groundwater (with unique-district
fallback), and Open-Meteo ET0/precipitation forecasts.

Never fabricates soil moisture, soil AWC, full-season ET0, or plot irrigation access.
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.data_v2.water.crop_water_demand import ACRE_TO_HA

ROOT = Path(__file__).resolve().parents[3]
WATER_V3_PATH = ROOT / "data" / "processed_v3" / "water" / "crop_water_requirements_v3.parquet"
AGRO_V3_PATH = ROOT / "data" / "processed_v3" / "agronomy" / "crop_agronomic_profiles_v3.parquet"
GW_2025_PATH = ROOT / "data" / "processed_v2" / "water" / "groundwater_district_2025.parquet"
SOIL_V3_PATH = ROOT / "data" / "processed_v3" / "soil" / "district_soil_v3.parquet"

CALC_VERSION = "phase_a_irrigation_fao56_v1"
EFFECTIVE_RAINFALL_FACTOR = 0.80


@lru_cache(maxsize=1)
def _water_df() -> pd.DataFrame:
    return pd.read_parquet(WATER_V3_PATH).set_index("crop_id")


@lru_cache(maxsize=1)
def _agro_df() -> pd.DataFrame:
    return pd.read_parquet(AGRO_V3_PATH).set_index("canonical_crop_id")


@lru_cache(maxsize=1)
def _gw_df() -> pd.DataFrame:
    if not GW_2025_PATH.exists():
        return pd.DataFrame()
    return pd.read_parquet(GW_2025_PATH)


@lru_cache(maxsize=1)
def _soil_df() -> pd.DataFrame:
    if not SOIL_V3_PATH.exists():
        return pd.DataFrame()
    return pd.read_parquet(SOIL_V3_PATH)


def _norm_key(value: str | None) -> str:
    return "".join(ch for ch in (value or "").lower() if ch.isalnum())


def _parse_numeric_or_midpoint(value: Any) -> Optional[float]:
    """Parse a scalar float or FAO-56 range string like '1.0-1.5' to midpoint float."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace("–", "-").replace("—", "-")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        parts = [p.strip() for p in text.split("-") if p.strip()]
        if len(parts) == 2:
            try:
                return round((float(parts[0]) + float(parts[1])) / 2.0, 3)
            except ValueError:
                return None
        return None


def lookup_groundwater_v3(state_name: str | None, district_name: str | None) -> dict[str, Any]:
    """Lookup CGWB 2025 groundwater with safe unique-district fallback."""
    df = _gw_df()
    if df.empty or not district_name:
        return {"available": False, "stage_of_extraction_pct": None, "category": None, "source": None}
    sk = _norm_key(state_name)
    dk = _norm_key(district_name)
    row = None
    if sk and "state_key" in df.columns:
        m = df[(df["state_key"].fillna("").map(_norm_key) == sk) & (df["district_key"].fillna("").map(_norm_key) == dk)]
        if len(m) >= 1:
            row = m.iloc[0]
    if row is None and "district_key" in df.columns:
        m = df[df["district_key"].fillna("").map(_norm_key) == dk]
        if len(m) == 1:
            row = m.iloc[0]
    if row is None:
        return {"available": False, "stage_of_extraction_pct": None, "category": None, "source": None}
    stage_pct = None
    for col in ("stage_of_extraction_pct", "extraction_stage_pct"):
        if col in row.index and pd.notna(row[col]):
            stage_pct = round(float(row[col]), 2)
            break
    cat = str(row["category"]) if "category" in row.index and pd.notna(row["category"]) else None
    if cat is None and stage_pct is not None:
        cat = "Over-Exploited" if stage_pct >= 100 else "Critical" if stage_pct >= 90 else "Semi-Critical" if stage_pct >= 70 else "Safe"
    return {
        "available": stage_pct is not None,
        "stage_of_extraction_pct": stage_pct,
        "category": cat,
        "assessment_year": 2025,
        "source": "CGWB_GWRA_2025",
    }


def _lookup_soil_awc(state_name: str | None, district_name: str | None) -> Optional[float]:
    df = _soil_df()
    if df.empty or "awc_mm_per_m" not in df.columns or not district_name:
        return None
    dk = _norm_key(district_name)
    sk = _norm_key(state_name)
    m = df[df["district_key"].fillna("").map(_norm_key) == dk]
    if sk and len(m) > 1:
        m = m[m["state_key"].fillna("").map(_norm_key) == sk]
    vals = m["awc_mm_per_m"].dropna()
    return round(float(vals.iloc[0]), 2) if not vals.empty else None


def resolve_crop_id(crop_name_or_id: str) -> Optional[str]:
    """Resolve a canonical crop_id or display name to canonical_crop_id."""
    key = _norm_key(crop_name_or_id)
    if not key:
        return None
    agro = _agro_df()
    if key in {_norm_key(str(i)) for i in agro.index}:
        for idx in agro.index:
            if _norm_key(str(idx)) == key:
                return str(idx)
    for idx, row in agro.iterrows():
        if _norm_key(str(row.get("canonical_crop_name", ""))) == key:
            return str(idx)
    return None


def estimate_crop_stage_v3(
    *,
    crop_id: str,
    decision_date: date,
    planting_start: Optional[date],
) -> dict[str, Any]:
    """Determine crop growth stage & Kc using V3 FAO-56 (53 Kc, 39 stage) + EcoCrop duration fallback."""
    wdf = _water_df()
    adf = _agro_df()
    w = wdf.loc[crop_id] if crop_id in wdf.index else None
    a = adf.loc[crop_id] if crop_id in adf.index else None

    has_kc = w is not None and pd.notna(w["kc_mid"])
    has_stages = w is not None and all(pd.notna(w[c]) for c in ("l_ini_days", "l_dev_days", "l_mid_days", "l_late_days"))
    has_root = w is not None and pd.notna(w["max_root_depth_m"]) and pd.notna(w["depletion_fraction_p"])
    ky = float(w["ky_drought_sensitivity"]) if (w is not None and pd.notna(w["ky_drought_sensitivity"])) else None

    kc_ini = float(w["kc_ini"]) if (w is not None and pd.notna(w["kc_ini"])) else None
    kc_mid = float(w["kc_mid"]) if has_kc else None
    kc_end = float(w["kc_end"]) if (w is not None and pd.notna(w["kc_end"])) else None
    root_depth_m = _parse_numeric_or_midpoint(w["max_root_depth_m"]) if has_root else None
    depletion_p = _parse_numeric_or_midpoint(w["depletion_fraction_p"]) if has_root else None

    total_days = None
    if w is not None and pd.notna(w["total_duration_days"]):
        total_days = int(round(float(w["total_duration_days"])))
    elif a is not None and pd.notna(a["growth_cycle_min_days"]):
        hi = float(a["growth_cycle_max_days"]) if pd.notna(a["growth_cycle_max_days"]) else float(a["growth_cycle_min_days"])
        total_days = int(round((float(a["growth_cycle_min_days"]) + hi) / 2.0))

    dap = (decision_date - planting_start).days if planting_start is not None else None
    stage = "unknown"
    stage_method = "unavailable"
    kc = None
    is_critical_stage = False

    if planting_start is None or (dap is not None and dap < 0):
        stage = "pre_planting"
        stage_method = "pre_planting_mid_reference" if has_kc else "no_kc_reference"
        kc = kc_mid
    elif has_stages and dap is not None:
        l_ini = float(w["l_ini_days"])
        l_dev = float(w["l_dev_days"])
        l_mid = float(w["l_mid_days"])
        l_late = float(w["l_late_days"])
        stage_method = "fao56_stage_lengths"
        if dap <= l_ini:
            stage = "initial"
            kc = kc_ini
        elif dap <= l_ini + l_dev:
            stage = "development"
            frac = (dap - l_ini) / max(l_dev, 1.0)
            kc = kc_ini + frac * (kc_mid - kc_ini) if (kc_ini is not None and kc_mid is not None) else kc_mid
        elif dap <= l_ini + l_dev + l_mid:
            stage = "mid_season"
            kc = kc_mid
            is_critical_stage = True
        elif dap <= l_ini + l_dev + l_mid + l_late:
            stage = "late_season"
            frac = (dap - (l_ini + l_dev + l_mid)) / max(l_late, 1.0)
            kc = kc_mid + frac * (kc_end - kc_mid) if (kc_mid is not None and kc_end is not None) else kc_end
        else:
            stage = "post_maturity"
            kc = kc_end
    elif total_days and dap is not None and total_days > 0:
        stage_method = "duration_fraction_estimate"
        frac = dap / float(total_days)
        if frac <= 0.18:
            stage = "initial"
            kc = kc_ini
        elif frac <= 0.45:
            stage = "development"
            kc = kc_mid
        elif frac <= 0.80:
            stage = "mid_season"
            kc = kc_mid
            is_critical_stage = True
        elif frac <= 1.05:
            stage = "late_season"
            kc = kc_end
        else:
            stage = "post_maturity"
            kc = kc_end

    timeline: list[dict[str, Any]] = []
    if has_stages:
        l_ini = int(round(float(w["l_ini_days"])))
        l_dev = int(round(float(w["l_dev_days"])))
        l_mid = int(round(float(w["l_mid_days"])))
        l_late = int(round(float(w["l_late_days"])))
        timeline = [
            {"stage": "initial", "days": l_ini, "day_range": [0, l_ini], "kc": kc_ini, "critical_water_period": False},
            {"stage": "development", "days": l_dev, "day_range": [l_ini + 1, l_ini + l_dev], "kc": None, "critical_water_period": False},
            {"stage": "mid_season", "days": l_mid, "day_range": [l_ini + l_dev + 1, l_ini + l_dev + l_mid], "kc": kc_mid, "critical_water_period": True},
            {"stage": "late_season", "days": l_late, "day_range": [l_ini + l_dev + l_mid + 1, l_ini + l_dev + l_mid + l_late], "kc": kc_end, "critical_water_period": False},
        ]

    return {
        "crop_id": crop_id,
        "supported_kc": bool(has_kc),
        "supported_fao56_stages": bool(has_stages),
        "days_after_planting": dap,
        "estimated_growth_stage": stage,
        "stage_method": stage_method,
        "is_critical_water_stage": is_critical_stage,
        "crop_coefficient_kc": round(float(kc), 3) if kc is not None else None,
        "kc_ini": kc_ini,
        "kc_mid": kc_mid,
        "kc_end": kc_end,
        "total_duration_days": total_days,
        "max_root_depth_m": root_depth_m,
        "depletion_fraction_p": depletion_p,
        "ky_drought_sensitivity": ky,
        "stage_timeline": timeline,
        "source_name": str(w["source_name"]) if (w is not None and pd.notna(w["source_name"])) else "EcoCrop_v3",
    }


def compute_irrigation_advisory(
    *,
    crop_id: str,
    state_name: str,
    district_name: str,
    area_acres: float,
    decision_date: date,
    planting_start: Optional[date] = None,
    et0_7d_mm: Optional[float] = None,
    precip_7d_mm: Optional[float] = None,
    tmax_7d_c: Optional[float] = None,
    forecast_horizon_days: int = 7,
    irrigation_efficiency: Optional[float] = None,
    weather_source: Optional[str] = None,
) -> dict[str, Any]:
    """Compute evidence-based crop water demand and dynamic irrigation advice.

    Strictly separates crop water demand (ETc), effective rainfall proxy, net deficit,
    optional gross irrigation requirement, and confirmed plot irrigation availability.
    """
    area_ha = max(0.0, float(area_acres)) * ACRE_TO_HA
    stage_info = estimate_crop_stage_v3(crop_id=crop_id, decision_date=decision_date, planting_start=planting_start)
    gw = lookup_groundwater_v3(state_name, district_name)
    awc_mm_per_m = _lookup_soil_awc(state_name, district_name)

    kc = stage_info["crop_coefficient_kc"]
    etc_mm = round(max(0.0, kc * float(et0_7d_mm)), 2) if (kc is not None and et0_7d_mm is not None) else None
    etc_m3 = round(etc_mm * area_ha * 10.0, 2) if etc_mm is not None else None
    etc_litres = round(etc_m3 * 1000.0, 1) if etc_m3 is not None else None

    eff_rain_mm = round(EFFECTIVE_RAINFALL_FACTOR * max(0.0, float(precip_7d_mm)), 2) if precip_7d_mm is not None else None
    net_deficit_mm = round(max(0.0, etc_mm - eff_rain_mm), 2) if (etc_mm is not None and eff_rain_mm is not None) else None
    net_deficit_m3 = round(net_deficit_mm * area_ha * 10.0, 2) if net_deficit_mm is not None else None
    net_deficit_litres = round(net_deficit_m3 * 1000.0, 1) if net_deficit_m3 is not None else None

    gross_mm = gross_m3 = gross_litres = None
    if net_deficit_mm is not None and irrigation_efficiency is not None and 0.1 <= irrigation_efficiency <= 1.0:
        gross_mm = round(net_deficit_mm / irrigation_efficiency, 2)
        gross_m3 = round(gross_mm * area_ha * 10.0, 2)
        gross_litres = round(gross_m3 * 1000.0, 1)

    raw_mm = None
    if awc_mm_per_m is not None and stage_info["max_root_depth_m"] is not None and stage_info["depletion_fraction_p"] is not None:
        raw_mm = round(stage_info["depletion_fraction_p"] * awc_mm_per_m * stage_info["max_root_depth_m"], 2)

    limitations: list[str] = [
        "Actual plot-level soil moisture and farmer irrigation access are unknown unless explicitly recorded.",
        "Regional groundwater statistics do not confirm individual field irrigation availability.",
        "Full-season ET0 is unavailable; 7-day ETc is never extrapolated to a full-season total.",
    ]
    if awc_mm_per_m is None:
        limitations.append("District soil available water capacity (AWC) is unavailable; root-zone RAW balance cannot be computed.")
    if irrigation_efficiency is None:
        limitations.append("Irrigation application efficiency not supplied; gross irrigation requirement is withheld.")
    if et0_7d_mm is None:
        limitations.append("Reference evapotranspiration (ET0) forecast is unavailable; quantitative water demand withheld.")
    if not stage_info["supported_kc"]:
        limitations.append(f"FAO-56 crop coefficient (Kc) is unavailable for '{crop_id}'.")

    # Dynamic evidence-gated advisory action
    if not stage_info["supported_kc"] or et0_7d_mm is None:
        action = "insufficient_water_demand_evidence"
        advice_text = "Check soil moisture manually at 5–8 cm root-zone depth before irrigating; quantitative ETc demand is unavailable."
        confidence = "low"
    elif precip_7d_mm is not None and precip_7d_mm >= 60.0:
        action = "waterlogging_caution_hold_irrigation"
        advice_text = f"Heavy rainfall forecast ({precip_7d_mm:.1f} mm / {forecast_horizon_days}d). Hold irrigation and ensure field drainage."
        confidence = "moderate"
    elif net_deficit_mm is not None and net_deficit_mm == 0.0:
        action = "hold_irrigation_sufficient_rain"
        advice_text = f"Forecast effective rainfall (~{eff_rain_mm:.1f} mm) meets estimated {forecast_horizon_days}-day crop water demand ({etc_mm:.1f} mm). Hold irrigation."
        confidence = "moderate"
    elif net_deficit_mm is not None and net_deficit_mm >= 25.0:
        action = "conditional_irrigation_recommended"
        extra = " Critical water-sensitive stage." if stage_info["is_critical_water_stage"] else ""
        advice_text = f"Estimated {forecast_horizon_days}-day net water deficit is {net_deficit_mm:.1f} mm ({net_deficit_m3:.1f} m³ / {net_deficit_litres:,.0f} L for {area_acres:.2f} acres).{extra} Confirm root-zone moisture before applying."
        confidence = "moderate"
    else:
        action = "monitor_soil_moisture"
        advice_text = f"Moderate {forecast_horizon_days}-day crop demand ({etc_mm:.1f} mm). Inspect root-zone moisture before irrigating."
        confidence = "moderate"

    if tmax_7d_c is not None and tmax_7d_c >= 38.0:
        advice_text += f" Heat watch: forecast peak {tmax_7d_c:.1f}°C increases evaporative demand."

    return {
        "calculation_version": CALC_VERSION,
        "crop_id": crop_id,
        "area_acres": round(float(area_acres), 4),
        "area_hectares": round(area_ha, 4),
        "decision_date": decision_date.isoformat(),
        "forecast_horizon_days": forecast_horizon_days,
        "growth_stage": stage_info,
        "weather_inputs": {
            "et0_7d_mm": round(float(et0_7d_mm), 2) if et0_7d_mm is not None else None,
            "precip_7d_mm": round(float(precip_7d_mm), 2) if precip_7d_mm is not None else None,
            "tmax_7d_c": round(float(tmax_7d_c), 2) if tmax_7d_c is not None else None,
            "source": weather_source,
        },
        "crop_water_demand": {
            "etc_mm": etc_mm,
            "etc_m3_for_area": etc_m3,
            "etc_litres_for_area": etc_litres,
            "effective_rainfall_proxy_mm": eff_rain_mm,
            "effective_rainfall_method": "0.80_x_forecast_precip_climatic_proxy",
            "net_irrigation_requirement_mm": net_deficit_mm,
            "net_irrigation_requirement_m3_for_area": net_deficit_m3,
            "net_irrigation_requirement_litres_for_area": net_deficit_litres,
            "gross_irrigation_requirement_mm": gross_mm,
            "gross_irrigation_requirement_m3_for_area": gross_m3,
            "gross_irrigation_requirement_litres_for_area": gross_litres,
            "readily_available_water_raw_mm": raw_mm,
            "soil_awc_mm_per_m": awc_mm_per_m,
            "actual_soil_moisture": "unknown_not_provided",
            "actual_plot_irrigation_access": "unknown_not_provided",
        },
        "groundwater": gw,
        "recommended_action": action,
        "advice_summary": advice_text,
        "evidence_availability": "conditional_demand_estimate" if etc_mm is not None else "insufficient",
        "confidence": confidence,
        "source_provenance": {
            "kc_and_stages": stage_info["source_name"],
            "weather_et0": weather_source,
            "groundwater": gw["source"],
        },
        "limitations": limitations,
    }
