"""
Phase 5B Checkpoints 4-6: FAO-56 Crop Water Demand (ETc = Kc * ET0),
Growth-Stage Interpolation, Climatic Water Balance, and Acreage-Aware Volumes.
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
FAO_PATH = ROOT / "data" / "processed_v2" / "water" / "crop_water_requirements.parquet"
ACRE_TO_HA = 0.40468564224


@lru_cache(maxsize=1)
def _load_fao56() -> pd.DataFrame:
    return pd.read_parquet(FAO_PATH).set_index("crop_id")


def estimate_growth_stage_and_kc(
    *,
    crop_id: str,
    decision_date: date,
    planting_start: date | None,
) -> dict[str, Any]:
    fao = _load_fao56()
    if crop_id not in fao.index:
        return {
            "supported": False,
            "estimated_growth_stage": "unsupported_crop_parameters",
            "crop_coefficient": None,
            "crop_coefficient_source": None,
            "ky_drought_sensitivity": None,
        }

    r = fao.loc[crop_id]
    kc_ini = float(r["kc_ini"])
    kc_mid = float(r["kc_mid"])
    kc_end = float(r["kc_end"])
    l_ini = float(r["l_ini_days"])
    l_dev = float(r["l_dev_days"])
    l_mid = float(r["l_mid_days"])
    l_late = float(r["l_late_days"])

    if planting_start is None or decision_date < planting_start:
        stage = "pre_planting_mid_reference"
        kc = kc_mid
    else:
        dap = (decision_date - planting_start).days
        if dap <= l_ini:
            stage = "initial"
            kc = kc_ini
        elif dap <= l_ini + l_dev:
            stage = "development"
            frac = (dap - l_ini) / max(l_dev, 1.0)
            kc = kc_ini + frac * (kc_mid - kc_ini)
        elif dap <= l_ini + l_dev + l_mid:
            stage = "mid_season"
            kc = kc_mid
        elif dap <= l_ini + l_dev + l_mid + l_late:
            stage = "late_season"
            frac = (dap - (l_ini + l_dev + l_mid)) / max(l_late, 1.0)
            kc = kc_mid + frac * (kc_end - kc_mid)
        else:
            stage = "post_maturity_late_reference"
            kc = kc_end

    return {
        "supported": True,
        "estimated_growth_stage": stage,
        "crop_coefficient": round(float(kc), 3),
        "crop_coefficient_source": str(r["source_name"]),
        "ky_drought_sensitivity": float(r["ky_drought_sensitivity"]) if pd.notna(r["ky_drought_sensitivity"]) else None,
        "geographic_climatic_applicability": str(r["geographic_climatic_applicability"]),
    }


def compute_water_demand_and_volumes(
    *,
    kc: float | None,
    et0_7d_mm: float | None,
    precip_7d_mm: float | None,
    area_ha: float,
) -> dict[str, Any]:
    if kc is None or et0_7d_mm is None:
        return {
            "crop_evapotranspiration_7d_mm": None,
            "forecast_water_demand_mm": None,
            "forecast_water_demand_litres": None,
            "effective_rainfall_estimate": None,
            "potential_water_deficit_mm": None,
            "potential_water_deficit_litres": None,
        }

    etc_mm = max(0.0, float(kc) * float(et0_7d_mm))
    vol_m3 = etc_mm * area_ha * 10.0
    vol_litres = vol_m3 * 1000.0

    if precip_7d_mm is not None:
        # Simplified climatic effective rainfall proxy (80% of 7d precip; not root-zone water balance)
        eff_rain_mm = round(0.8 * max(0.0, float(precip_7d_mm)), 2)
        deficit_mm = round(max(0.0, etc_mm - eff_rain_mm), 2)
        deficit_litres = round(deficit_mm * area_ha * 10.0 * 1000.0, 1)
    else:
        eff_rain_mm = None
        deficit_mm = None
        deficit_litres = None

    return {
        "crop_evapotranspiration_7d_mm": round(etc_mm, 2),
        "forecast_water_demand_mm": round(etc_mm, 2),
        "forecast_water_demand_litres": round(vol_litres, 1),
        "effective_rainfall_estimate": eff_rain_mm,
        "potential_water_deficit_mm": deficit_mm,
        "potential_water_deficit_litres": deficit_litres,
    }
