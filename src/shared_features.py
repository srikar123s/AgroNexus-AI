"""Shared training-and-inference feature engineering helpers ensuring strict parity."""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .crop_suitability import SEASON_HORIZONS_DAYS, range_suitability, seasonal_rain_bounds
from .data_loader import MODELS_DIR
from .preprocessing import norm_season, resolve_district_scope

MAIN_SEASONS = ("kharif", "rabi", "summer")
NORM_ARTIFACT_V1 = MODELS_DIR / "outcome_normalization_v1.json"


@lru_cache(maxsize=1)
def load_outcome_norm_stats_v1() -> dict[str, tuple[float, float]]:
    """Read-only loader for frozen pre-2012 crop log1p normalization stats (mean_log, std_log)."""
    if not NORM_ARTIFACT_V1.is_file():
        return {}
    data = json.loads(NORM_ARTIFACT_V1.read_text(encoding="utf-8"))
    out: dict[str, tuple[float, float]] = {}
    for cid, meta in (data.get("crops") or {}).items():
        m = meta.get("mean_log")
        s = meta.get("std_log")
        if m is not None and s is not None and float(s) > 0:
            out[str(cid)] = (float(m), float(s))
    return out


def compute_rel_yield_log_z(yield_ratio: float | None, crop_id: str) -> float | None:
    """Compute exact pre-2012 normalized within-crop log1p z-score clipped to [-4, 4]."""
    if yield_ratio is None or not np.isfinite(yield_ratio) or yield_ratio < 0:
        return None
    stats = load_outcome_norm_stats_v1().get(str(crop_id))
    if not stats:
        return None
    mean_log, std_log = stats
    z = (float(np.log1p(max(0.0, float(yield_ratio)))) - mean_log) / max(std_log, 1e-6)
    return float(np.clip(z, -4.0, 4.0))


def compute_duration_fit(season: str, dur_min: float, dur_max: float) -> float:
    """Shared duration suitability fit (0-100) used identically in training and live inference."""
    s_key = norm_season(season)
    h_lo, h_hi = SEASON_HORIZONS_DAYS.get(s_key, (70.0, 175.0))
    d_min, d_max = float(dur_min), float(dur_max)
    if s_key != "wholeyear" and d_min > h_hi + 45.0:
        return round(float(max(15.0, 65.0 - 0.35 * (d_min - h_hi))), 2)
    if d_max < h_lo - 25.0:
        return 75.0
    overlap = max(0.0, min(d_max, h_hi) - max(d_min, h_lo))
    span = max(d_max - d_min, 1.0)
    return round(float(np.clip(72.0 + 28.0 * min(1.0, overlap / min(span, h_hi - h_lo)), 55.0, 100.0)), 2)


def compute_seasonal_rain_bounds_vectorized(
    rain_min: np.ndarray,
    rain_max: np.ndarray,
    season_keys: pd.Series,
    dur_min: np.ndarray,
    dur_max: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized mirror of seasonal_rain_bounds for batch training/evaluation."""
    s_arr = season_keys.astype(str).str.lower().to_numpy()
    h_hi = np.array([SEASON_HORIZONS_DAYS.get(s, (75.0, 160.0))[1] for s in s_arr], dtype=float)
    crop_mid = 0.5 * (dur_min + dur_max)
    eff_days = np.maximum(30.0, np.minimum(crop_mid, h_hi))
    frac = np.clip(eff_days / 365.0, 0.25, 1.0)
    is_whole = (s_arr == "wholeyear") | (dur_min >= 240.0)
    frac = np.where(is_whole, 1.0, frac)
    return np.round(rain_min * frac, 2), np.round(rain_max * frac, 2)


def compute_prevalence_maps(
    occ_df: pd.DataFrame,
    max_year_exclusive: int,
    lookback_years: int = 10,
) -> tuple[dict[tuple[str, str, str], float], dict[tuple[str, str], float]]:
    """
    Shared 10-year trailing deduplicated state-season & national-season prevalence maps
    over (canon_state, canon_district, season_key, Crop_Year, crop_id).
    """
    win = occ_df[
        (occ_df["Crop_Year"] < max_year_exclusive)
        & (occ_df["Crop_Year"] >= max_year_exclusive - lookback_years)
        & occ_df["season_key"].isin(MAIN_SEASONS)
    ]
    if win.empty:
        return {}, {}

    s_tot = (
        win.drop_duplicates(["canon_state", "canon_district", "season_key", "Crop_Year"])
        .groupby(["canon_state", "season_key"])
        .size()
        .to_dict()
    )
    s_obs = (
        win.drop_duplicates(["canon_state", "canon_district", "season_key", "Crop_Year", "crop_id"])
        .groupby(["canon_state", "season_key", "crop_id"])
        .size()
        .to_dict()
    )
    state_prev = {
        k: float(v / max(1, s_tot.get((k[0], k[1]), 1)))
        for k, v in s_obs.items()
    }

    n_tot = win.groupby("season_key")["canon_district"].nunique().to_dict()
    n_obs = win.groupby(["season_key", "crop_id"])["canon_district"].nunique().to_dict()
    nat_prev = {
        k: float(v / max(1, n_tot.get(k[0], 1)))
        for k, v in n_obs.items()
    }
    return state_prev, nat_prev


def canonical_state_district(state_name: str, district_name: str) -> tuple[str, str, str]:
    """Deterministic canonical (canon_state, canon_district, match_status) matching offline feature engineering."""
    sc = resolve_district_scope(state_name, district_name)
    canon_d = sorted(sc["district_candidates"])[0] if sc["match_status"] == "alias_matched" else sc["district_key"]
    return sc["state_key"], canon_d, sc["match_status"]


def build_raw_ml_range_fits(
    tmean: float | None,
    rain_mm: float | None,
    crop_meta: dict,
    season: str,
) -> tuple[float | None, float | None]:
    """Compute unpenalized, unbuffered raw temperature_fit and seasonal rain_fit matching training."""
    temp_fit = range_suitability(tmean, float(crop_meta["temp_min"]), float(crop_meta["temp_max"]))
    r_lo, r_hi = seasonal_rain_bounds(
        float(crop_meta["rain_min"]),
        float(crop_meta["rain_max"]),
        season=season,
        dur_min=float(crop_meta["duration_min"]),
        dur_max=float(crop_meta["duration_max"]),
    )
    rain_fit = range_suitability(rain_mm, r_lo, r_hi, soft_margin=0.0)
    return temp_fit, rain_fit
