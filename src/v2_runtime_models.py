"""Runtime loader & feature adapter for the selected V2 Suitability & Productivity models."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
V2_DIR = REPO_ROOT / "models" / "crop_recommender_v2"


def _norm_key(val: Optional[str]) -> str:
    if not val:
        return ""
    return re.sub(r"[^a-z0-9]+", "_", str(val).strip().lower()).strip("_")


@lru_cache(maxsize=1)
def load_v2_models() -> dict[str, Any]:
    """Load and cache the 4 selected V2 Suitability & Productivity pipelines (n_jobs=1 for thread safety)."""
    paths = {
        "suit_full": V2_DIR / "suitability_full_model_v2.joblib",
        "suit_cold": V2_DIR / "suitability_coldstart_model_v2.joblib",
        "prod_full": V2_DIR / "productivity" / "productivity_model_v2.joblib",
        "prod_cold": V2_DIR / "productivity" / "productivity_coldstart_model_v2.joblib",
    }
    loaded: dict[str, Any] = {"paths": {k: str(v) for k, v in paths.items()}}
    for key, p in paths.items():
        if p.is_file():
            mdl = joblib.load(p)
            if hasattr(mdl, "named_steps"):
                for step_name in ("clf", "reg"):
                    if step_name in mdl.named_steps and hasattr(mdl.named_steps[step_name], "n_jobs"):
                        mdl.named_steps[step_name].n_jobs = 1
            loaded[key] = mdl
        else:
            loaded[key] = None

    unc_p = V2_DIR / "productivity" / "productivity_uncertainty_v2.json"
    loaded["prod_uncertainty"] = json.loads(unc_p.read_text(encoding="utf-8")) if unc_p.is_file() else {}
    return loaded


@lru_cache(maxsize=1)
def _load_cwr_lookup() -> dict[str, tuple[float, int]]:
    p = REPO_ROOT / "data" / "processed_v3" / "water" / "crop_water_requirements_v3.parquet"
    if not p.is_file():
        p = REPO_ROOT / "data" / "processed_v2" / "water" / "crop_water_requirements.parquet"
    df = pd.read_parquet(p)
    out: dict[str, tuple[float, int]] = {}
    for _, r in df.iterrows():
        kc = float(r["kc_mid"]) if pd.notna(r.get("kc_mid")) else np.nan
        has_p = 1 if pd.notna(r.get("kc_mid")) else 0
        out[str(r["crop_id"]).strip().lower()] = (kc, has_p)
    return out


@lru_cache(maxsize=1)
def _load_irr_lookup() -> dict[tuple[str, str], tuple[float, float, float, int]]:
    p = REPO_ROOT / "data" / "processed_v2" / "water" / "irrigation_source_district.parquet"
    if not p.is_file():
        return {}
    df = pd.read_parquet(p)
    df["yr_num"] = pd.to_numeric(df["agricultural_year"].astype(str).str[:4], errors="coerce").fillna(0)
    df = df.sort_values("yr_num").drop_duplicates(subset=["state_key", "district_key"], keep="last")
    out: dict[tuple[str, str], tuple[float, float, float, int]] = {}
    for _, r in df.iterrows():
        net = float(r["net_irrigated_area_ha"]) if pd.notna(r.get("net_irrigated_area_ha")) else np.nan
        tub = float(r["net_tubewell_ha"]) if pd.notna(r.get("net_tubewell_ha")) else 0.0
        can = float(r["net_canal_total_ha"]) if pd.notna(r.get("net_canal_total_ha")) else 0.0
        tub_sh = (tub / net) if (pd.notna(net) and net > 0) else np.nan
        can_sh = (can / net) if (pd.notna(net) and net > 0) else np.nan
        out[(str(r["state_key"]), str(r["district_key"]))] = (net, tub_sh, can_sh, 1 if pd.notna(net) else 0)
    return out


def enrich_v2_feature_frame(
    df: pd.DataFrame,
    state_name: str,
    district_name: str,
    climate: dict[str, Any],
    history: dict[str, Any],
) -> pd.DataFrame:
    """Populate exact V2 Suitability (39/31) and Productivity (48/35) features onto candidate DataFrame."""
    out = df.copy()
    cwr = _load_cwr_lookup()
    irr = _load_irr_lookup()
    st_k = _norm_key(state_name)
    dt_k = _norm_key(district_name)
    irr_vals = irr.get((st_k, dt_k), (np.nan, np.nan, np.nan, 0))

    cids = out["crop_id"].astype(str).str.lower()
    out["kc_mid"] = [cwr.get(c, (np.nan, 0))[0] for c in cids]
    out["fao56_has_params"] = [cwr.get(c, (np.nan, 0))[1] for c in cids]
    out["reg_net_irrigated_ha_prior"] = irr_vals[0]
    out["reg_tubewell_share_prior"] = irr_vals[1]
    out["reg_canal_share_prior"] = irr_vals[2]
    out["has_regional_irrigation_prior"] = irr_vals[3]
    out["irr_evidence_age_yrs"] = 2.0 if irr_vals[3] == 1 else np.nan

    out["prev_yr_tmean_c"] = float(climate["latest_year_annual_tmean_c"]) if climate.get("latest_year_annual_tmean_c") is not None else out.get("seas_tmean_prior", np.nan)
    out["prev_yr_rain_mm"] = float(climate["latest_year_annual_rain_mm"]) if climate.get("latest_year_annual_rain_mm") is not None else out.get("seas_rain_prior", np.nan)
    out["clim_years_prior"] = float(climate.get("years_count", 15))
    out["seas_rain_cov_prior"] = 1.0 if climate.get("seasonal_rainfall_mm") is not None else 0.0
    out["hist_reporting_years"] = float(len(history.get("years_covered", [])))
    if "hist_area_share" not in out.columns:
        out["hist_area_share"] = np.nan
    if "cold_nights_10yr" not in out.columns:
        out["cold_nights_10yr"] = float(climate["cold_nights_lt_10c"]) if climate.get("cold_nights_lt_10c") is not None else np.nan
    if "heavy_rain_days_10yr" not in out.columns:
        out["heavy_rain_days_10yr"] = float(climate["heavy_rain_days"]) if climate.get("heavy_rain_days") is not None else np.nan
    if "duration_min" not in out.columns:
        out["duration_min"] = 90.0
    if "duration_max" not in out.columns:
        out["duration_max"] = 150.0
    if "duration_suitability_fit" not in out.columns:
        out["duration_suitability_fit"] = 0.85

    # Productivity-specific V2 columns
    if "prev_cal_yr_rel_yield_z" not in out.columns:
        out["prev_cal_yr_rel_yield_z"] = out.get("lag1_rel_yield_z", np.nan)
    if "prior_median_rel_yield_z" not in out.columns:
        out["prior_median_rel_yield_z"] = out.get("prior_mean_rel_yield_z", np.nan)
    if "prior_std_rel_yield_z" not in out.columns:
        out["prior_std_rel_yield_z"] = np.nan
    if "prior_trend_rel_yield_z" not in out.columns:
        out["prior_trend_rel_yield_z"] = 0.0
    if "years_since_last_yield" not in out.columns:
        out["years_since_last_yield"] = out.get("hist_years_since_last", 2.0)
    if "state_crop_season_prior_z" not in out.columns:
        out["state_crop_season_prior_z"] = 0.0
    if "lag1_log_area" not in out.columns:
        out["lag1_log_area"] = out.get("prior_mean_log_area", np.nan)
    if "prior_median_log_area" not in out.columns:
        out["prior_median_log_area"] = out.get("prior_mean_log_area", np.nan)
    if "prior_area_cv" not in out.columns:
        out["prior_area_cv"] = np.nan
    if "lag1_area_share" not in out.columns:
        out["lag1_area_share"] = np.nan
    return out
