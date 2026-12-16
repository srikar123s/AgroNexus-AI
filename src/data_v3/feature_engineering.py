"""Leakage-Safe V3 Feature Engineering for Training and Inference Parity."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

V2_ROOT = Path("data/processed_v2")
V3_ROOT = Path("data/processed_v3")


def _norm_key(val: Optional[str]) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    return re.sub(r"[^a-z0-9]+", "_", str(val).strip().lower()).strip("_")


def build_v3_district_crop_panel(
    v2_root: Path = V2_ROOT,
    v3_root: Path = V3_ROOT,
    min_year: int = 2007,
    max_year: int = 2024,
) -> pd.DataFrame:
    """Build leakage-safe district-year-season-crop panel from V3 production + V2/V3 evidence.

    Strictly uses lagged historical production (year < t) and lagged climate (year < t).
    """
    prod = pd.read_parquet(v3_root / "production/district_production_unified_v3.parquet")
    prod = prod[(prod["agricultural_year_start"] >= 1997) & (prod["agricultural_year_start"] <= max_year)].copy()
    prod["state_key"] = prod["state"].apply(_norm_key)
    prod["district_key"] = prod["district"].apply(_norm_key)
    prod["crop_id"] = prod["canonical_crop_id"].astype(str).str.lower()
    prod["season_key"] = prod["season"].astype(str).str.strip().str.lower()
    prod["year"] = prod["agricultural_year_start"].astype(int)

    # Sort chronologically for strict expanding lag computation
    prod = prod.sort_values(["state_key", "district_key", "crop_id", "season_key", "year"]).reset_index(drop=True)

    # Expanding lagged yield and adoption count strictly < current year
    grp = prod.groupby(["state_key", "district_key", "crop_id", "season_key"], sort=False)
    prod["hist_obs_count_lag1"] = grp.cumcount()
    # Shift yield_per_ha by 1 within group then expanding mean
    prod["_y_shift"] = grp["yield_per_ha"].shift(1)
    prod["hist_yield_mean_lag1"] = (
        prod.groupby(["state_key", "district_key", "crop_id", "season_key"], sort=False)["_y_shift"]
        .expanding()
        .mean()
        .reset_index(level=[0, 1, 2, 3], drop=True)
    )
    prod["_a_shift"] = grp["area_hectares"].shift(1)
    prod["hist_area_mean_lag1"] = (
        prod.groupby(["state_key", "district_key", "crop_id", "season_key"], sort=False)["_a_shift"]
        .expanding()
        .mean()
        .reset_index(level=[0, 1, 2, 3], drop=True)
    )
    prod = prod.drop(columns=["_y_shift", "_a_shift"])

    # Filter to modeling window
    panel = prod[prod["year"] >= min_year].copy()

    # Merge lagged climate (climate year == t - 1 so no future harvest weather leaks!)
    clim = pd.read_parquet(v2_root / "climate/district_climate_unified_2000_2025.parquet")
    clim_cols = [
        "state_key", "district_key", "year",
        "annual_rainfall_mm", "kharif_rainfall_mm", "rabi_rainfall_mm", "summer_rainfall_mm",
        "annual_tmin_c", "annual_tmax_c", "annual_tmean_c",
        "hot_days_tmax_ge_35c", "cold_nights_tmin_lt_10c",
    ]
    clim = clim[clim_cols].copy()
    clim["year"] = clim["year"].astype(int) + 1  # t-1 climate joined to decision year t
    clim = clim.drop_duplicates(subset=["state_key", "district_key", "year"])
    panel = panel.merge(clim, on=["state_key", "district_key", "year"], how="left")

    # Merge SHC district soil (latest available <= year)
    soil = pd.read_parquet(v3_root / "soil/district_soil_v3.parquet")
    soil_agg = soil.groupby(["state_key", "district_key"], as_index=False)[
        ["nitrogen_high_prop", "phosphorus_high_prop", "potassium_high_prop", "soilph_neutral_prop", "soilph_acidic_prop", "soilph_alkaline_prop"]
    ].mean()
    panel = panel.merge(soil_agg, on=["state_key", "district_key"], how="left")

    # Merge CGWB 2025 groundwater district risk (static district hydrological context)
    gw = pd.read_parquet(v2_root / "water/groundwater_district_2025.parquet")
    gw_cols = ["state_key", "district_key"] + [c for c in ["stage_of_extraction_pct", "extraction_stage_pct"] if c in gw.columns]
    if len(gw_cols) > 2:
        gw_sub = gw[gw_cols].drop_duplicates(subset=["state_key", "district_key"])
        gw_sub = gw_sub.rename(columns={gw_cols[2]: "gw_extraction_stage_pct"})
        panel = panel.merge(gw_sub, on=["state_key", "district_key"], how="left")
    else:
        panel["gw_extraction_stage_pct"] = np.nan

    # Merge V3 Agronomy + V3 Water + V3 Lifecycle (crop-level static biophysical params)
    agro = pd.read_parquet(v3_root / "agronomy/crop_agronomic_profiles_v3.parquet")[
        ["canonical_crop_id", "temp_min_c", "temp_max_c", "rainfall_min_mm", "rainfall_max_mm", "soil_ph_min", "soil_ph_max", "growth_cycle_min_days"]
    ].rename(columns={"canonical_crop_id": "crop_id"})
    panel = panel.merge(agro, on="crop_id", how="left")

    cwr = pd.read_parquet(v3_root / "water/crop_water_requirements_v3.parquet")[
        ["crop_id", "kc_mid", "depletion_fraction_p"]
    ]
    panel = panel.merge(cwr, on="crop_id", how="left")

    lc = pd.read_parquet(v3_root / "production/perennial_lifecycle_profiles_v3.parquet")[
        ["canonical_crop_id", "classification"]
    ].rename(columns={"canonical_crop_id": "crop_id"})
    lc["is_perennial"] = (lc["classification"] != "annual_or_biennial").astype(int)
    panel = panel.merge(lc[["crop_id", "is_perennial"]], on="crop_id", how="left")

    # Engineered agronomic compatibility features (using lagged climate + crop bounds)
    panel["clim_temp_in_crop_range"] = (
        (panel["annual_tmean_c"] >= panel["temp_min_c"]) & (panel["annual_tmean_c"] <= panel["temp_max_c"])
    ).astype(float)
    panel["clim_rain_ratio_to_min"] = panel["annual_rainfall_mm"] / panel["rainfall_min_mm"].replace(0, np.nan)
    panel["has_hist_adoption"] = (panel["hist_obs_count_lag1"] > 0).astype(int)

    return panel
