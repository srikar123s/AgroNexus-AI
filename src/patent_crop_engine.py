"""Authoritative patent_v3 (A0–A6) domain adapter for India-wide Crop Selection & Harvest Lifecycle."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys
import time
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for _p in (BACKEND_DIR, REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from patent_v3 import reference as engine  # noqa: E402
from .climate_analysis import summarize_district_climate  # noqa: E402
from .data_loader import load_crop_catalog, load_production_history  # noqa: E402
from .historical_analysis import summarize_district_crop_history  # noqa: E402
from .hybrid_ranking import get_recommender  # noqa: E402
from .model_training import PROD_CAT_FEATURES, PROD_NUMERIC_FEATURES  # noqa: E402
from .preprocessing import india_season_for_date, norm_key, norm_season, resolve_district_scope  # noqa: E402
from .soil_analysis import analyze_district_shc, analyze_farmer_soil_test  # noqa: E402

CROP_PROFILE_ID = "crop_selection-india-v1"
CROP_OUTCOME_METRIC = "within_crop_rel_productivity_index_0_100"
CROP_NORM_VERSION = "des_pre2012_log1p_ddof1_clip4_v1"
NORM_ARTIFACT_PATH = REPO_ROOT / "models" / "crop_recommender" / "outcome_normalization_v1.json"

CROP_ATTRIBUTE_LABELS = {
    "district_scope": "Administrative district mapping",
    "seasonal_climate": "District seasonal climate baseline",
    "season_calendar": "Agricultural season window",
    "district_history": "Historical district crop archive",
    "district_shc_soil": "Regional Soil Health Card distribution",
    "plot_soil_test": "Verified farm plot soil lab test",
    "water_irrigation": "Irrigation & water availability profile",
    "cultivation_cost_budget": "Local crop cultivation cost registry",
}

ACRES_TO_HECTARES = 0.40468564224
CONFIGURED_OFFER_COSTS: dict[str, float] = {
    "district_history": 0.04,
    "district_shc_soil": 0.03,
    "plot_soil_test": 0.02,
    "water_irrigation": 0.02,
}


def rel_yield_z_to_index(z: float) -> float:
    """Map within-crop standardized log-productivity z-score monotonically to bounded [0, 100] index.

    Aligned 1-to-1 with feature_engineering.py (clip [-4.0, 4.0], ddof=1):
      z = 0.0 -> 50.0, z = +1.0 -> 62.5, z = -1.0 -> 37.5, z = +4.0 -> 100.0, z = -4.0 -> 0.0.
    Note: Dimensionless within-crop index, NEVER equivalent to tonnes/hectare across crops.
    """
    z_clamped = max(-4.0, min(4.0, float(z)))
    return round(max(0.0, min(100.0, 50.0 + 12.5 * z_clamped)), 4)


def build_crop_selection_profile(crop_id: str = "multi") -> dict:
    """Return authoritative patent_v3 ERP configuration for Indian crop selection (no denominator shrinkage)."""
    crop_key = (crop_id or "multi").strip().lower()
    return {
        "profile_id": CROP_PROFILE_ID,
        "scope": {
            "environment": "india_crop_selection",
            "crop": crop_key,
            "metric": CROP_OUTCOME_METRIC,
            "grouping": "district_season",
        },
        "metric": {
            "unit": CROP_OUTCOME_METRIC,
            "lower": 0.0,
            "upper": 100.0,
            "min_followup_seconds": 0,
            "max_followup_seconds": 365 * 86400,
            "method": "verified_harvest_or_replay",
        },
        "sources": {
            "admin_crosswalk_v1": {"reliability": 0.98, "attributes": ["district_scope"], "scope_kind": "zone"},
            "imd_weighted_climate_v1": {"reliability": 0.95, "attributes": ["seasonal_climate"], "scope_kind": "zone"},
            "india_calendar_v1": {"reliability": 0.96, "attributes": ["season_calendar"], "scope_kind": "zone"},
            "des_production_archive_v1": {"reliability": 0.90, "attributes": ["district_history"], "scope_kind": "zone"},
            "shc_district_summary_v1": {"reliability": 0.85, "attributes": ["district_shc_soil"], "scope_kind": "zone"},
            "farm_soil_lab_v1": {"reliability": 0.96, "attributes": ["plot_soil_test"], "scope_kind": "field"},
            "plot_water_profile_v1": {"reliability": 0.92, "attributes": ["water_irrigation"], "scope_kind": "field"},
            "verified_cost_registry_v1": {"reliability": 0.90, "attributes": ["cultivation_cost_budget"], "scope_kind": "zone"},
        },
        "quality_tiers": {"checked": 1.0, "incomplete": 0.5, "invalid": 0.0},
        "core": {
            "district_scope": {"weight": 0.35, "min_score": 0.55, "max_age": 3650 * 86400, "numeric": True, "unit": "fraction"},
            "seasonal_climate": {"weight": 0.45, "min_score": 0.45, "max_age": 3650 * 86400, "numeric": True, "unit": "fraction"},
            "season_calendar": {"weight": 0.20, "min_score": 0.55, "max_age": 365 * 86400, "numeric": True, "unit": "fraction"},
        },
        "core_threshold": 0.70,
        "optional": {
            "district_history": {"weight": 0.30, "max_age": 3650 * 86400, "min_context_score": 0.25, "numeric": True, "unit": "fraction"},
            "district_shc_soil": {"weight": 0.25, "max_age": 730 * 86400, "min_context_score": 0.25, "numeric": True, "unit": "fraction"},
            "plot_soil_test": {"weight": 0.20, "max_age": 365 * 86400, "min_context_score": 0.25, "numeric": True, "unit": "fraction"},
            "water_irrigation": {"weight": 0.15, "max_age": 365 * 86400, "min_context_score": 0.25, "numeric": True, "unit": "fraction"},
            "cultivation_cost_budget": {"weight": 0.10, "max_age": 365 * 86400, "min_context_score": 0.25, "numeric": True, "unit": "fraction"},
        },
        "optional_threshold": 0.40,
        "optional_min_count": 1,
        "geometry": {
            "reference": ["district_scope", "seasonal_climate", "season_calendar"],
            "base_weights": {
                "district_scope": 0.20,
                "seasonal_climate": 0.25,
                "season_calendar": 0.15,
                "district_history": 0.15,
                "district_shc_soil": 0.10,
                "plot_soil_test": 0.08,
                "water_irrigation": 0.04,
                "cultivation_cost_budget": 0.03,
            },
            "eta": 0.40,
            "sigma": 0.35,
            "sigma_ref": 0.35,
            "radius": 0.75,
            "k": 30,
            "min_weight": 1.0,
            "min_groups": 3,
            "group_cap": 1.0,
            "prior_strength": 2.0,
            "min_prior_groups": 3,
            "illustrative_prior": 50.0,
        },
        "acquisition": {
            "budget": 0.30,
            "max_calls": 5,
            "deadline_seconds": 30,
            "cost_coefficient": 0.10,
            "floor_enter": 0.08,
            "floor_exit": 0.05,
        },
        "actions": [],
        "decision": {
            "reserve": 0.15,
            "action_cost_coefficient": 0.15,
            "risk_coefficient": 0.50,
            "uncertainty_coefficient": 0.05,
        },
        "cnda": {
            "pair": ["district_history", "district_shc_soil"],
            "candidates": ["district_history", "district_shc_soil", "plot_soil_test", "water_irrigation", "cultivation_cost_budget"],
            "min_groups": 3,
            "min_weight": 1.5,
            "min_abs_rho": 0.35,
            "min_variance": 0.0001,
            "min_coverage": 0.75,
            "alpha_family": 0.05,
            "confirmation_comparisons": 1,
            "max_promotions_per_epoch": 2,
            "information_gain_margin": 0.01,
            "policy_gain_margin": 0.01,
            "outcome_noninferiority_margin": 0.03,
            "min_observations": 6,
            "promotion_min_coverage_delta": 0.0,
            "promotion_max_cost_delta": 0.05,
            "promotion_max_forecast_loss_delta": 0.03,
        },
        "transfer": {
            "step": 0.04,
            "epoch_total_variation": 0.12,
            "lower": 0.05,
            "upper": 0.60,
        },
    }


@lru_cache(maxsize=1)
def load_outcome_normalization_artifact() -> dict:
    """Load persisted versioned outcome normalization parameters (aligned with feature_engineering.py)."""
    if NORM_ARTIFACT_PATH.is_file():
        return json.loads(NORM_ARTIFACT_PATH.read_text(encoding="utf-8"))
    df = load_production_history()
    sub = df[(df["Crop_Year"] <= 2011) & df["has_positive_production"] & df["crop_id"].notna()].copy()
    sub["log_yield"] = np.log1p(sub["yield_ratio"].clip(lower=0.0))
    crops_out: dict[str, dict] = {}
    fiber_crops = {"cotton", "cottonlint", "jute", "mesta", "sannhamp"}
    nut_crops = {"coconut"}
    for cid, grp in sub.groupby("crop_id"):
        vals = grp["log_yield"].dropna()
        if len(vals) >= 5:
            mu = float(vals.mean())
            sd_raw = float(vals.std(ddof=1))
            sd = sd_raw if (math.isfinite(sd_raw) and sd_raw > 0) else 0.5
            ckey = str(cid)
            crops_out[ckey] = {
                "mean_log": round(mu, 8),
                "std_log": round(sd, 8),
                "train_count": int(len(vals)),
                "des_unit_category": ("nuts_per_ha" if ckey in nut_crops else "bales_per_ha" if ckey in fiber_crops else "tonnes_per_ha"),
                "accepted_farmer_units": (["nuts"] if ckey in nut_crops else ["bales"] if ckey in fiber_crops else ["tonnes", "tonne", "mt", "t", "quintals", "quintal", "qtl", "kg", "kilograms", "kilogram"]),
                "comparable_for_harvest_feedback": True,
            }
    return {
        "normalization_version": CROP_NORM_VERSION,
        "train_cutoff_year": 2011,
        "ddof": 1,
        "std_fallback": 0.5,
        "z_clip": [-4.0, 4.0],
        "index_scale": {"center": 50.0, "slope": 12.5, "lower": 0.0, "upper": 100.0},
        "crops": crops_out,
    }


@lru_cache(maxsize=1)
def _crop_reference_stats() -> dict[str, tuple[float, float]]:
    """Return mapping of crop_id -> (mean_log, std_log) using exact ddof=1 training artifact."""
    art = load_outcome_normalization_artifact()
    return {
        str(cid): (float(meta["mean_log"]), float(meta["std_log"]))
        for cid, meta in (art.get("crops") or {}).items()
    }


def _get_or_init_crop_erp(db: sqlite3.Connection | None, owner: str, profile: dict) -> tuple[engine.ERP, list[dict]]:
    weights = {k: float(v["weight"]) for k, v in profile["optional"].items()}
    default_included = sorted(engine.a1_inclusion(weights, frozenset(), profile))
    default_erp = engine.ERP(1, tuple(sorted(weights.items())), frozenset(default_included), 0.0, 0)
    if db is None or not owner:
        return default_erp, [{"version": 1, "parent_version": None, "active": True, "weights": sorted(weights.items()),
                             "included": default_included, "spent": 0.0, "promotions": 0, "note": "Initial crop selection ERP"}]

    rows = db.execute(
        """SELECT version, parent_version, is_active, payload_json, created_at
           FROM crop_selection_profiles WHERE owner_id = ? ORDER BY version ASC""",
        (owner,),
    ).fetchall()
    if not rows:
        payload = {
            "weights": sorted(weights.items()),
            "included": default_included,
            "spent": 0.0,
            "promotions": 0,
            "note": "Initial crop selection ERP",
        }
        db.execute(
            """INSERT OR IGNORE INTO crop_selection_profiles
               (owner_id, version, parent_version, is_active, payload_json)
               VALUES (?, 1, NULL, 1, ?)""",
            (owner, json.dumps(payload, sort_keys=True)),
        )
        return default_erp, [{"version": 1, "parent_version": None, "active": True, **payload}]

    history = []
    active_erp = default_erp
    for row in rows:
        p = json.loads(row["payload_json"])
        history.append({"version": row["version"], "parent_version": row["parent_version"],
                        "active": bool(row["is_active"]), "created_at": row["created_at"], **p})
        if row["is_active"]:
            active_erp = engine.ERP(
                row["version"],
                tuple((k, float(v)) for k, v in p["weights"]),
                frozenset(p["included"]),
                float(p["spent"]),
                int(p["promotions"]),
            )
    return active_erp, history


def _activate_crop_erp_version(
    db: sqlite3.Connection, owner: str, parent_version: int, next_erp: engine.ERP, note: str,
) -> dict:
    db.execute("UPDATE crop_selection_profiles SET is_active = 0 WHERE owner_id = ? AND is_active = 1", (owner,))
    payload = {
        "weights": [[k, round(float(v), 4)] for k, v in next_erp.weights],
        "included": sorted(next_erp.included),
        "spent": round(float(next_erp.spent), 4),
        "promotions": int(next_erp.promotions),
        "note": note,
    }
    db.execute(
        """INSERT INTO crop_selection_profiles
           (owner_id, version, parent_version, is_active, payload_json)
           VALUES (?, ?, ?, 1, ?)""",
        (owner, next_erp.version, parent_version, json.dumps(payload, sort_keys=True)),
    )
    return {"version": next_erp.version, **payload}


def _load_crop_cases(
    db: sqlite3.Connection | None, owner: str, profile: dict,
) -> tuple[engine.Case, ...]:
    if db is None or not owner:
        return ()
    rows = db.execute(
        """SELECT seq, owner_id, payload_json FROM crop_selection_events
           WHERE owner_id = ? AND kind = 'acer_record' ORDER BY seq ASC""",
        (owner,),
    ).fetchall()
    cases: list[engine.Case] = []
    for row in rows:
        p = json.loads(row["payload_json"])
        crop_key = str(p["crop_id"]).lower()
        pt = (CROP_PROFILE_ID, "india", crop_key, "cultivate_crop", 1, CROP_OUTCOME_METRIC)
        owner_tag = hashlib.sha256(str(row["owner_id"]).encode()).hexdigest()[:8]
        cases.append(
            engine.Case(
                episode=p["execution_id"],
                revision=int(p["revision"]),
                seq=int(row["seq"]),
                group=f"{owner_tag}:{p['group_id']}",
                partition=pt,
                context=tuple((k, v) for k, v in p["context"]),
                y=float(p["y"]) if p.get("eligible") else 0.0,
                residual_ref=p.get("deviation_ref"),
                eligible=bool(p.get("eligible")),
                quality=float(p.get("quality", 1.0)),
            )
        )
    return tuple(cases)


def _predict_prod_index_priors(
    state_name: str,
    season_key: str,
    crop_rows: list[dict],
    climate: dict,
    hist_crops: dict,
    max_year_exclusive: int | None = None,
    use_v2_models: bool = True,
    district_name: str = "",
    history: dict | None = None,
) -> dict[str, tuple[float, str]]:
    """Predict compatible within-crop productivity index [0, 100] from ExtraTreesRegressor (strictly separated from classifier probs)."""
    recommender = get_recommender()
    prod_model = recommender.prod_model
    catalog_by_id = {c["crop_id"]: c for c in load_crop_catalog()}
    priors: dict[str, tuple[float, str]] = {}
    if prod_model is None or not crop_rows:
        for row in crop_rows:
            cid = row["crop_id"]
            pct = (hist_crops.get(cid) or {}).get("within_crop_percentile")
            if pct is not None:
                priors[cid] = (rel_yield_z_to_index((float(pct) - 50.0) / 30.0), "historical_percentile_proxy")
            else:
                priors[cid] = (50.0, "neutral_crop_baseline")
        return priors

    canon_state = resolve_district_scope(state_name, "")["state_key"] if state_name else "unknown"
    feat_rows = []
    for row in crop_rows:
        cid = row["crop_id"]
        c_meta = catalog_by_id.get(cid, {})
        ranges = c_meta.get("ranges", {})
        hc = hist_crops.get(cid) or {}
        lag1_z = float(hc["lag1_rel_yield_z"]) if hc.get("lag1_rel_yield_z") is not None else np.nan
        lag2_z = float(hc["lag2_rel_yield_z"]) if hc.get("lag2_rel_yield_z") is not None else np.nan
        mean_z = float(hc["mean_rel_yield_z"]) if hc.get("mean_rel_yield_z") is not None else np.nan
        n_obs = int(hc.get("pos_obs_count", len(hc.get("years_grown", []))))
        latest_area = hc.get("latest_area_ha")
        tmean = climate.get("seasonal_tmean_c")
        rain_mm = climate.get("seasonal_rainfall_mm")
        prev_tmean = climate.get("latest_year_annual_tmean_c")
        prev_rain = climate.get("latest_year_annual_rain_mm")
        prev_hot = climate.get("latest_year_hot_days")
        temp_anom = climate.get("temp_anomaly_latest_yr")
        raw_t_fit = row.get("raw_temperature_score")
        raw_r_fit = row.get("raw_rainfall_score")
        tmin_b = float((ranges.get("temperature") or {}).get("min", 15.0))
        tmax_b = float((ranges.get("temperature") or {}).get("max", 35.0))
        rmin_b = float((ranges.get("rainfall") or {}).get("min", 300.0))
        rmax_b = float((ranges.get("rainfall") or {}).get("max", 1200.0))
        pmin_b = float((ranges.get("soil_ph") or {}).get("min", 5.5))
        pmax_b = float((ranges.get("soil_ph") or {}).get("max", 7.8))

        feat_rows.append({
            "lag1_rel_yield_z": lag1_z,
            "lag2_rel_yield_z": lag2_z,
            "prior_mean_rel_yield_z": mean_z,
            "prior_obs_count": float(n_obs),
            "lag1_log_area": float(np.log1p(latest_area)) if latest_area is not None else np.nan,
            "prev_yr_tmean_c": float(prev_tmean) if prev_tmean is not None else np.nan,
            "prev_yr_rain_mm": float(prev_rain) if prev_rain is not None else np.nan,
            "prev_yr_hot_days": float(prev_hot) if prev_hot is not None else np.nan,
            "temp_anomaly_prev_yr": float(temp_anom) if temp_anom is not None else np.nan,
            "seas_tmean_prior": float(tmean) if tmean is not None else np.nan,
            "seas_rain_prior": float(rain_mm) if rain_mm is not None else np.nan,
            "rain_cv_10yr": float(climate.get("rainfall_cv")) if climate.get("rainfall_cv") is not None else np.nan,
            "hot_days_10yr": float(climate.get("hot_days_ge_35c")) if climate.get("hot_days_ge_35c") is not None else np.nan,
            "dry_days_10yr": float(climate.get("dry_days")) if climate.get("dry_days") is not None else np.nan,
            "temp_suitability_fit": float(raw_t_fit) if raw_t_fit is not None else np.nan,
            "rain_suitability_fit": float(raw_r_fit) if raw_r_fit is not None else np.nan,
            "temp_min": tmin_b,
            "temp_max": tmax_b,
            "rain_min": rmin_b,
            "rain_max": rmax_b,
            "ph_min": pmin_b,
            "ph_max": pmax_b,
            "canon_state": str(canon_state).lower(),
            "season_key": season_key if season_key in {"kharif", "rabi", "summer"} else "kharif",
            "crop_id": cid,
        })

    df_all = pd.DataFrame(feat_rows)
    if use_v2_models:
        from .v2_runtime_models import enrich_v2_feature_frame, load_v2_models
        v2m = load_v2_models()
        p_full = v2m.get("prod_full")
        p_cold = v2m.get("prod_cold")
        if p_full is not None and p_cold is not None:
            v2_df = enrich_v2_feature_frame(df_all, state_name, district_name, climate, history or {})
            for idx, row in enumerate(crop_rows):
                cid = row["crop_id"]
                has_crop_hist = bool((hist_crops.get(cid) or {}).get("years_grown"))
                mdl = p_full if has_crop_hist else p_cold
                z_pred = float(mdl.predict(v2_df.iloc[[idx]][list(mdl.feature_names_in_)])[0])
                if np.isfinite(z_pred):
                    src = "v2_extratrees_productivity_full" if has_crop_hist else "v2_extratrees_productivity_coldstart"
                    priors[cid] = (rel_yield_z_to_index(z_pred), src)
                else:
                    priors[cid] = (50.0, "neutral_crop_baseline")
            return priors

    df = df_all[PROD_NUMERIC_FEATURES + PROD_CAT_FEATURES]
    preds = prod_model.predict(df)
    for row, z_pred in zip(crop_rows, preds):
        cid = row["crop_id"]
        if np.isfinite(z_pred):
            src = "extratrees_regressor_with_lag" if (hist_crops.get(cid) or {}).get("years_grown") else "extratrees_regressor_coldstart"
            priors[cid] = (rel_yield_z_to_index(float(z_pred)), src)
        else:
            priors[cid] = (50.0, "neutral_crop_baseline")
    return priors


def _persist_batch(
    db: sqlite3.Connection,
    owner: str,
    decision_batch_id: str,
    payload: dict,
    req_key: str | None = None,
    req_digest: str | None = None,
) -> None:
    db.execute(
        """INSERT OR IGNORE INTO crop_selection_events (owner_id, kind, id, payload_json)
           VALUES (?, 'decision_batch', ?, ?)""",
        (owner, decision_batch_id, json.dumps(payload, sort_keys=True)),
    )
    if req_key and req_digest:
        db.execute(
            """INSERT OR IGNORE INTO crop_selection_events (owner_id, kind, id, payload_json)
               VALUES (?, 'req_decision', ?, ?)""",
            (owner, req_key, json.dumps({"digest": req_digest, "decision_batch_id": decision_batch_id}, sort_keys=True)),
        )


def recommend_crops_patent(
    *,
    state_name: str,
    district_name: str,
    budget: float | None = None,
    area_acres: float | None = None,
    field_id: str | None = None,
    season: str | None = None,
    irrigation_method: str | None = None,
    water_availability: str | None = None,
    soil_ph: float | None = None,
    nitrogen: float | None = None,
    phosphorus: float | None = None,
    potassium: float | None = None,
    soil_source: str = "Farmer soil test",
    top_k: int = 5,
    db: sqlite3.Connection | None = None,
    owner: str | None = None,
    as_of_year: int | None = None,
    erp_override: engine.ERP | None = None,
    decision_key: str | None = None,
    engine_version: str | None = None,
) -> dict:
    """Execute complete A0 -> A1 -> ML Candidates -> A2 -> A3 ADIE-1 pipeline for crop selection."""
    import os
    selected_engine = (engine_version or os.environ.get("AGRONEXUS_ENGINE_VERSION", "v3_adie1")).strip().lower()
    use_v2_models = selected_engine != "phase1"
    state_clean = (state_name or "").strip()
    district_clean = (district_name or "").strip()
    if not state_clean or not district_clean:
        raise ValueError("Both state_name and district_name are required.")

    chosen_season = (season or "").strip() or india_season_for_date()
    season_source = "farmer_or_caller_specified" if (season or "").strip() else "agronexus_india_calendar_proxy"
    s_key = norm_season(chosen_season)
    scope = resolve_district_scope(state_clean, district_clean)

    profile = build_crop_selection_profile("multi")
    erp, erp_history = (erp_override, []) if erp_override is not None else _get_or_init_crop_erp(db, owner or "", profile)
    decision_batch_id = str(uuid4())
    now_ts = int(time.time()) if as_of_year is None else int(datetime(as_of_year, 6, 15, tzinfo=timezone.utc).timestamp())
    watermark = 1
    if db is not None:
        seq_row = db.execute("SELECT COALESCE(MAX(seq), 0) FROM crop_selection_events").fetchone()
        watermark = int(seq_row[0]) + 1

    climate = summarize_district_climate(state_clean, district_clean, season=chosen_season, max_year_exclusive=as_of_year)
    hist_cutoff = as_of_year if as_of_year is not None else 2025

    zone_id = f"{scope['state_key']}:{scope['district_key']}".strip(":") or "unknown-zone"
    scope_ctx = engine.EvidenceContext(
        field=field_id or zone_id,
        zone=zone_id,
        cutoff=now_ts,
        watermark=watermark,
        target_at=now_ts,
    )

    # A0 Evidence assembly for mandatory core ONLY (no eager optional reads!)
    has_climate = climate.get("coverage_years", 0) > 0 and climate.get("seasonal_tmean_c") is not None
    scope_score_val = (
        0.0 if (scope["match_status"] == "boundary_review" or not has_climate)
        else 0.88 if scope["match_status"] == "alias_matched"
        else 1.0
    )
    climate_cov_val = round(min(1.0, float(climate.get("coverage_years", 0)) / 10.0), 4) if has_climate else 0.0

    initial_evidence: list[engine.Evidence] = []
    if scope_score_val > 0:
        initial_evidence.append(engine.Evidence(
            id=f"scope-{decision_batch_id[:8]}",
            attribute="district_scope",
            value=scope_score_val,
            unit="fraction",
            source="admin_crosswalk_v1",
            source_version="crosswalk-2026",
            tier="checked" if scope_score_val >= 0.95 else "incomplete",
            scope=zone_id,
            observed_at=now_ts,
            available_at=now_ts,
            available_seq=watermark,
            payload_bytes=128,
        ))
    if has_climate:
        initial_evidence.append(engine.Evidence(
            id=f"clim-{decision_batch_id[:8]}",
            attribute="seasonal_climate",
            value=climate_cov_val,
            unit="fraction",
            source="imd_weighted_climate_v1",
            source_version="imd-weighted-2000-2024",
            tier="checked" if climate.get("coverage_years", 0) >= 5 else "incomplete",
            scope=zone_id,
            observed_at=now_ts,
            available_at=now_ts,
            available_seq=watermark,
            payload_bytes=512,
        ))
    initial_evidence.append(engine.Evidence(
        id=f"seas-{decision_batch_id[:8]}",
        attribute="season_calendar",
        value=1.0,
        unit="fraction",
        source="india_calendar_v1",
        source_version="agronexus-seasons-v1",
        tier="checked",
        scope=zone_id,
        observed_at=now_ts,
        available_at=now_ts,
        available_seq=watermark,
        payload_bytes=64,
    ))

    # A1 True Lazy Selective Acquisition + Claim 19 Independent Audit Sampling
    # Evaluate policy inclusion and Claim 19 audit mask BEFORE reading optional files/tables.
    audit_sample = set(engine.select_audit_attributes(decision_batch_id, erp, profile, sample_rate=0.25))
    active_optional = set(erp.included) | audit_sample
    deliveries: list[engine.RecordedDelivery] = []
    audit_evidence: list[engine.Evidence] = []
    offer_costs: dict[str, float] = {}
    telemetry = {
        "provider_calls_attempted": 0,
        "provider_calls_executed": 0,
        "provider_calls_skipped_by_erp": [],
        "bytes_transferred": 0,
        "bytes_avoided_estimate": 0,
        "elapsed_ms_by_provider": {},
    }

    if "district_history" in active_optional:
        t0 = time.perf_counter()
        telemetry["provider_calls_attempted"] += 1
        history = summarize_district_crop_history(state_clean, district_clean, season=chosen_season, max_year_exclusive=hist_cutoff)
        telemetry["elapsed_ms_by_provider"]["district_history"] = round((time.perf_counter() - t0) * 1000.0, 3)
        telemetry["provider_calls_executed"] += 1
        has_history = history.get("status") == "available" and len(history.get("crops", {})) > 0
        if has_history:
            hist_yrs_cov = min(1.0, len(history.get("years_covered", [])) / 10.0)
            hist_ev = engine.Evidence(
                id=f"hist-{decision_batch_id[:8]}",
                attribute="district_history",
                value=max(0.25, round(hist_yrs_cov, 4)),
                unit="fraction",
                source="des_production_archive_v1",
                source_version="des-1997-2015",
                tier="checked",
                scope=zone_id,
                observed_at=now_ts,
                available_at=now_ts,
                available_seq=watermark,
                payload_bytes=1024,
            )
            offer_costs["district_history"] = CONFIGURED_OFFER_COSTS["district_history"]
            telemetry["bytes_transferred"] += 1024
            if "district_history" in erp.included:
                deliveries.append(engine.RecordedDelivery(
                    engine.Offer("local_history_archive", (("district_history", 0.90),), CONFIGURED_OFFER_COSTS["district_history"], 1, bytes_estimate=1024, cached=True),
                    (hist_ev,),
                ))
            elif "district_history" in audit_sample:
                audit_evidence.append(hist_ev)
    else:
        history = {"status": "withheld_by_erp_policy", "crops": {}, "years_covered": [], "note": "Skipped by ERP lazy acquisition"}
        telemetry["provider_calls_skipped_by_erp"].append("district_history")
        telemetry["bytes_avoided_estimate"] += 1024

    if "district_shc_soil" in active_optional:
        t0 = time.perf_counter()
        telemetry["provider_calls_attempted"] += 1
        district_shc = analyze_district_shc(state_clean, district_clean, as_of_year=as_of_year)
        telemetry["elapsed_ms_by_provider"]["district_shc_soil"] = round((time.perf_counter() - t0) * 1000.0, 3)
        telemetry["provider_calls_executed"] += 1
        if district_shc.get("status") == "available":
            shc_cov = min(1.0, float(district_shc.get("nutrient_count", 0)) / 12.0)
            shc_ev = engine.Evidence(
                id=f"shc-{decision_batch_id[:8]}",
                attribute="district_shc_soil",
                value=max(0.25, round(shc_cov, 4)),
                unit="fraction",
                source="shc_district_summary_v1",
                source_version="shc-2023-25",
                tier="checked",
                scope=zone_id,
                observed_at=now_ts,
                available_at=now_ts,
                available_seq=watermark,
                payload_bytes=768,
            )
            offer_costs["district_shc_soil"] = CONFIGURED_OFFER_COSTS["district_shc_soil"]
            telemetry["bytes_transferred"] += 768
            if "district_shc_soil" in erp.included:
                deliveries.append(engine.RecordedDelivery(
                    engine.Offer("local_shc_category_summary", (("district_shc_soil", 0.85),), CONFIGURED_OFFER_COSTS["district_shc_soil"], 1, bytes_estimate=768, cached=True),
                    (shc_ev,),
                ))
            elif "district_shc_soil" in audit_sample:
                audit_evidence.append(shc_ev)
    else:
        district_shc = {"status": "withheld_by_erp_policy", "nutrients": {}, "note": "Skipped by ERP lazy acquisition"}
        telemetry["provider_calls_skipped_by_erp"].append("district_shc_soil")
        telemetry["bytes_avoided_estimate"] += 768

    if "plot_soil_test" in active_optional:
        t0 = time.perf_counter()
        telemetry["provider_calls_attempted"] += 1
        farmer_soil = analyze_farmer_soil_test(
            ph=soil_ph, nitrogen=nitrogen, phosphorus=phosphorus, potassium=potassium, source=soil_source,
        )
        telemetry["elapsed_ms_by_provider"]["plot_soil_test"] = round((time.perf_counter() - t0) * 1000.0, 3)
        telemetry["provider_calls_executed"] += 1
        if farmer_soil.get("status") == "available":
            comp = float(farmer_soil.get("completeness", 0.25))
            plot_ev = engine.Evidence(
                id=f"plotsoil-{decision_batch_id[:8]}",
                attribute="plot_soil_test",
                value=round(max(0.25, comp), 4),
                unit="fraction",
                source="farm_soil_lab_v1",
                source_version="plot-soil-test-v1",
                tier="checked",
                scope=scope_ctx.field,
                observed_at=now_ts,
                available_at=now_ts,
                available_seq=watermark,
                payload_bytes=256,
            )
            offer_costs["plot_soil_test"] = CONFIGURED_OFFER_COSTS["plot_soil_test"]
            telemetry["bytes_transferred"] += 256
            if "plot_soil_test" in erp.included:
                deliveries.append(engine.RecordedDelivery(
                    engine.Offer("saved_farm_plot_soil_test", (("plot_soil_test", 0.90),), CONFIGURED_OFFER_COSTS["plot_soil_test"], 1, bytes_estimate=256, cached=True),
                    (plot_ev,),
                ))
            elif "plot_soil_test" in audit_sample:
                audit_evidence.append(plot_ev)
    else:
        farmer_soil = {"status": "withheld_by_erp_policy", "completeness": 0.0, "note": "Skipped by ERP lazy acquisition"}
        telemetry["provider_calls_skipped_by_erp"].append("plot_soil_test")
        telemetry["bytes_avoided_estimate"] += 256

    if "water_irrigation" in active_optional:
        if irrigation_method or water_availability:
            w_comp = 1.0 if (irrigation_method and water_availability) else 0.65
            w_ev = engine.Evidence(
                id=f"water-{decision_batch_id[:8]}",
                attribute="water_irrigation",
                value=w_comp,
                unit="fraction",
                source="plot_water_profile_v1",
                source_version="optional-plot-water-v1",
                tier="checked" if w_comp == 1.0 else "incomplete",
                scope=scope_ctx.field,
                observed_at=now_ts,
                available_at=now_ts,
                available_seq=watermark,
                payload_bytes=128,
            )
            offer_costs["water_irrigation"] = CONFIGURED_OFFER_COSTS["water_irrigation"]
            telemetry["provider_calls_attempted"] += 1
            telemetry["provider_calls_executed"] += 1
            telemetry["bytes_transferred"] += 128
            if "water_irrigation" in erp.included:
                deliveries.append(engine.RecordedDelivery(
                    engine.Offer("saved_plot_water_profile", (("water_irrigation", 0.80),), CONFIGURED_OFFER_COSTS["water_irrigation"], 1, bytes_estimate=128),
                    (w_ev,),
                ))
            elif "water_irrigation" in audit_sample:
                audit_evidence.append(w_ev)
    else:
        telemetry["provider_calls_skipped_by_erp"].append("water_irrigation")
        telemetry["bytes_avoided_estimate"] += 128

    # Cost registry offer: always failed/empty until verified crop/season cultivation cost dataset exists (honest deficit).
    if "cultivation_cost_budget" in erp.included:
        telemetry["provider_calls_attempted"] += 1
        deliveries.append(engine.RecordedDelivery(
            engine.Offer("verified_cost_registry", (("cultivation_cost_budget", 0.50),), 0.01, 1, bytes_estimate=0, failed=True),
            (),
        ))
    else:
        telemetry["provider_calls_skipped_by_erp"].append("cultivation_cost_budget")

    trace = engine.a1_replay(tuple(initial_evidence), tuple(deliveries), scope_ctx, erp, 0.0, profile)
    facts = dict(trace.selected_facts)
    readiness = trace.readiness
    query_ctx = engine.a2_context(facts, readiness, profile)
    audit_facts = engine.a0_resolve(tuple(audit_evidence), scope_ctx, profile)
    audit_context = {
        k: v.value for k, v in audit_facts.items()
        if k in profile["optional"] and v.score >= profile["optional"][k]["min_context_score"]
    }

    budget_feasibility = {
        "status": "unverified",
        "budget_inr": budget,
        "area_acres": area_acres,
        "area_hectares": round(area_acres * ACRES_TO_HECTARES, 6) if area_acres is not None else None,
        "reason": "Budget feasibility cannot be verified because crop- and season-specific cultivation cost data is unavailable for this district.",
    }

    evidence_deficits = []
    for k, rule in profile["core"].items():
        sc = facts.get(k, engine.Fact(None, 0.0, (), "missing")).score
        if sc < rule["min_score"]:
            evidence_deficits.append({"tier": "mandatory", "attribute": k, "label": CROP_ATTRIBUTE_LABELS[k],
                                      "score": round(sc, 4), "deficit": round(rule["min_score"] - sc, 4)})
    for k, rule in profile["optional"].items():
        sc = facts.get(k, engine.Fact(None, 0.0, (), "missing")).score
        if k not in readiness.usable_optional:
            evidence_deficits.append({"tier": "optional", "attribute": k, "label": CROP_ATTRIBUTE_LABELS[k],
                                      "weight": dict(erp.weights)[k], "score": round(sc, 4),
                                      "suppressed": k in trace.suppressed_attributes})

    provider_stats = dict(trace.provider_stats)
    base_patent_meta = {
        "decision_batch_id": decision_batch_id,
        "erp_version": erp.version,
        "erp_weights": dict(erp.weights),
        "advisory_pathway": readiness.pathway,
        "mandatory_readiness_score": round(readiness.core_score, 4),
        "optional_sufficiency_score": round(readiness.optional_score, 4) if readiness.optional_score is not None else None,
        "missing_core_attributes": list(readiness.missing_core),
        "usable_optional_attributes": sorted(readiness.usable_optional),
        "suppressed_attributes": list(trace.suppressed_attributes),
        "evidence_deficits": evidence_deficits,
        "provider_stats": provider_stats,
        "acquisition_telemetry": telemetry,
        "audit_sampled_attributes": sorted(audit_sample),
        "outcome_unit": CROP_OUTCOME_METRIC,
        "normalization_version": CROP_NORM_VERSION,
        "outcome_contract_note": "Within-crop standardized productivity index (50 = historical crop baseline, 0-100 scale); NOT physical tonnes/ha.",
        "budget_feasibility": budget_feasibility,
    }

    # Pathway Gate: DEFER when mandatory readiness fails (Option A never fabricates!)
    if readiness.pathway == "defer" or not query_ctx:
        return {
            "status": "insufficient_evidence",
            "methodology": "Mandatory district mapping or seasonal climate evidence is unavailable or ambiguous; recommendation deferred under patent A1 readiness gate.",
            "location": {
                "state": state_clean, "district": district_clean, "season": chosen_season, **scope,
            },
            "inputs": {
                "state_name": state_clean,
                "district_name": district_clean,
                "budget": budget,
                "area_acres": area_acres,
                "season_source": season_source,
            },
            "soil_profile": {"farmer_soil": farmer_soil, "district_shc": district_shc},
            "climate_summary": climate,
            "feasibility": budget_feasibility,
            "patent_framework": base_patent_meta,
            "model_info": {
                "architecture": "Patent A0-A3 + Hybrid Agronomic + ML",
                "ml_model_used": None,
                "score_is_probability": False,
            },
            "recommendations": [],
            "top_crops": [],
        }

    # Generate candidate crops using preserved ML + Agronomic recommender
    # Pass already-acquired (or lazy-withheld) providers so suppressed datasets are not read twice.
    ml_output = get_recommender().recommend(
        state_name=state_clean,
        district_name=district_clean,
        season=chosen_season,
        soil_ph=soil_ph,
        nitrogen=nitrogen,
        phosphorus=phosphorus,
        potassium=potassium,
        soil_source=soil_source,
        irrigation_method=irrigation_method if "water_irrigation" in active_optional else None,
        water_availability=water_availability if "water_irrigation" in active_optional else None,
        top_k=20,
        as_of_year=as_of_year,
        history_override=history,
        shc_override=district_shc,
        climate_override=climate,
        farmer_soil_override=farmer_soil,
        use_v2_models=use_v2_models,
    )
    raw_candidates = ml_output.get("recommendations", [])
    hist_crops = history.get("crops", {}) if history.get("status") == "available" else {}
    prod_priors = _predict_prod_index_priors(
        state_clean, s_key, raw_candidates, climate, hist_crops, as_of_year,
        use_v2_models=use_v2_models, district_name=district_clean, history=history,
    )
    past_cases = _load_crop_cases(db, owner or "", profile)
    ref_core_ctx = tuple((k, dict(query_ctx)[k]) for k in profile["geometry"]["reference"])

    evaluated: list[dict] = []
    decision_records_by_crop: dict[str, dict] = {}
    for item in raw_candidates:
        cid = item["crop_id"]
        # ADIE-1 Hard Constraint Checks (do NOT elevate ineligible or soil-incompatible crops)
        soil_score_val = item.get("soil_score")
        soil_contraindicated = (
            farmer_soil.get("status") == "available"
            and soil_score_val is not None
            and float(soil_score_val) < 20.0
        )
        if not item.get("eligible") or soil_contraindicated:
            continue

        prior_mu0, prior_src = prod_priors.get(cid, (50.0, "neutral_crop_baseline"))
        pt = (CROP_PROFILE_ID, "india", cid, "cultivate_crop", 1, CROP_OUTCOME_METRIC)
        cohort_prior = engine.a3_prior(past_cases, watermark, pt, profile)
        effective_prior = cohort_prior if cohort_prior is not None else prior_mu0

        est_live = engine.a3_estimate(
            query_ctx, past_cases, watermark, pt, dict(erp.weights), effective_prior, profile, mode="adie",
        )
        est_ref = engine.a3_estimate(
            ref_core_ctx, past_cases, watermark, pt, {}, effective_prior, profile, mode="reference",
        )
        # ADIE-1 domain utility J(a, c) via exact reference.a3_candidate_score:
        # Combines within-crop relative outcome estimate R_W(a,c)/100 with documented
        # agronomic/climate incompatibility risk (no unsupported 0.35*episodic_delta heuristic).
        suitability_risk = max(0.0, min(1.0, 1.0 - float(item["final_score"]) / 100.0))
        climate_risk = 0.30 if (climate.get("rainfall_cv") or 0.0) >= 0.35 else 0.08
        combined_risk = round(max(0.0, min(1.0, 0.75 * suitability_risk + 0.25 * climate_risk)), 6)
        action_spec = {"id": "cultivate_crop", "version": 1, "risk": combined_risk, "action_cost": 0.0}
        score_terms = engine.a3_candidate_score(action_spec, est_live, profile)
        if score_terms is None or score_terms["score"] < profile["decision"]["reserve"]:
            continue

        adie_utility = float(score_terms["score"])
        final_adie_score = round(max(0.0, min(100.0, adie_utility * 100.0)), 2)

        unknown_constraints = ["cultivation_cost_unavailable"]
        if farmer_soil.get("status") != "available":
            unknown_constraints.append("plot_soil_ph_unmeasured")
        if not (irrigation_method or water_availability):
            unknown_constraints.append("farm_irrigation_unmeasured")

        ml_suit_prob = item.get("ml_suitability_prob")
        if ml_suit_prob is None:
            ml_suit_prob = (item.get("explanation") or {}).get("details", {}).get("suitability_prob")
        enriched = {
            **item,
            "final_score": final_adie_score,
            "adie_utility": round(adie_utility, 6),
            "adie_utility_terms": {k: round(float(v), 6) for k, v in score_terms.items()},
            "ml_hybrid_score": round(float(item["final_score"]), 2),
            "ml_suitability_prob": ml_suit_prob,
            "expected_outcome_index": round(float(est_live.mean), 2) if est_live.mean is not None else round(float(effective_prior), 2),
            "expected_ref_index": round(float(est_ref.mean), 2) if est_ref.mean is not None else round(float(effective_prior), 2),
            "expected_outcome_unit": CROP_OUTCOME_METRIC,
            "normalization_version": CROP_NORM_VERSION,
            "outcome_prior_source": "empirical_harvest_cohort" if cohort_prior is not None else prior_src,
            "uncertainty_indicator": round(float(score_terms["uncertainty"]), 4),
            "historical_support_groups": int(est_live.groups),
            "historical_support_status": est_live.reason,
            "advisory_pathway": readiness.pathway,
            "erp_version": erp.version,
            "unknown_constraints": unknown_constraints,
            "budget_feasibility_status": "unverified_missing_cost_data",
            "utility_contract": "Ranked strictly by patent ADIE-1 J(a,c) (normalized within-crop productivity minus suitability+climate risk & uncertainty); NOT physical tonnes/ha.",
        }
        evaluated.append(enriched)
        decision_records_by_crop[cid] = {
            "decision_batch_id": decision_batch_id,
            "decision_id": f"{decision_batch_id}:{cid}",
            "partition": list(pt),
            "scope": owner or "anonymous",
            "group": f"dist:{zone_id}",
            "context": [[k, v] for k, v in query_ctx],
            "audit_context": audit_context,
            "history_cutoff": watermark,
            "decided_at": now_ts,
            "erp_version": erp.version,
            "metric_version": CROP_OUTCOME_METRIC,
            "normalization_version": CROP_NORM_VERSION,
            "mandatory_readiness_ok": readiness.pathway != "defer",
            "hard_constraint_violation": False,
            "expected_live": float(est_live.mean) if est_live.mean is not None else float(effective_prior),
            "expected_ref": float(est_ref.mean) if est_ref.mean is not None else float(effective_prior),
            "recorded_evidence_cost": float(trace.total_cost),
            "recorded_offer_costs": offer_costs,
            "configured_offer_costs": {k: float(v) for k, v in CONFIGURED_OFFER_COSTS.items()},
            "action_cost": float(action_spec["action_cost"]),
            "action_risk": float(action_spec["risk"]),
            "ml_hybrid_score": float(item["final_score"]),
        }

    # Sort strictly by authoritative patent ADIE-1 utility J(a, c)
    evaluated.sort(key=lambda r: (-r["adie_utility"], -r["ml_hybrid_score"], r["crop"]))
    top = evaluated[:top_k]
    for rank_idx, row in enumerate(top, 1):
        row["rank"] = rank_idx
        row["explanation"]["summary"] = row["explanation"]["summary"].replace(f"Rank {row['ml_hybrid_score']}", f"Rank {rank_idx}")
        if "summary" in row["explanation"] and row["explanation"]["summary"].startswith("Rank "):
            parts = row["explanation"]["summary"].split(":", 1)
            if len(parts) == 2:
                row["explanation"]["summary"] = f"Rank {rank_idx}:{parts[1]}"

    result_status = "screened" if top else "no_eligible_candidates"
    response_payload = {
        **ml_output,
        "status": result_status,
        "methodology": (
            f"Patent A0-A3 decision evaluation ({readiness.pathway} pathway, ERP v{erp.version}) using "
            f"{ml_output['model_info'].get('ml_model_used')}, agronomic hard tolerance checks, "
            f"ExtraTreesRegressor within-crop productivity priors, and contextual R(a,c) estimates."
        ),
        "inputs": {
            "state_name": state_clean,
            "district_name": district_clean,
            "budget": budget,
            "area_acres": area_acres,
            "farmer_request": {"state_name": state_clean, "district_name": district_clean, "budget": budget, "area_acres": area_acres},
            "season_source": season_source,
            "field_id": field_id,
            "plot_soil_used": farmer_soil.get("status") == "available",
        },
        "feasibility": budget_feasibility,
        "patent_framework": base_patent_meta,
        "recommendations": top,
        "top_crops": top,
    }

    if db is not None and owner:
        stored_batch = {
            "decision_batch_id": decision_batch_id,
            "state_name": state_clean,
            "district_name": district_clean,
            "season": chosen_season,
            "budget": budget,
            "area_acres": area_acres,
            "field_id": field_id,
            "erp_version": erp.version,
            "advisory_pathway": readiness.pathway,
            "recommended_crops": [r["crop_id"] for r in top],
            "crop_decisions": decision_records_by_crop,
            "recorded_evidence_cost": float(trace.total_cost),
            "recorded_offer_costs": offer_costs,
            "audit_context": audit_context,
        }
        _persist_batch(db, owner, decision_batch_id, stored_batch, req_key=decision_key)

    return response_payload


def record_cultivation_link(
    db: sqlite3.Connection,
    *,
    owner: str,
    cultivation_id: str,
    decision_batch_id: str | None,
    actual_planted_crop: str,
    area_acres: float | None = None,
    planted_on: str | None = None,
) -> dict:
    """Persist planting execution link distinguishing recommended vs actual selected crop (Phase 4)."""
    crop_key = norm_key(actual_planted_crop)
    dec_meta = None
    recommended_top = None
    recommended_rank = None
    if decision_batch_id:
        row = db.execute(
            "SELECT payload_json FROM crop_selection_events WHERE owner_id = ? AND kind = 'decision_batch' AND id = ?",
            (owner, decision_batch_id),
        ).fetchone()
        if row is not None:
            batch = json.loads(row["payload_json"])
            recs = batch.get("recommended_crops", [])
            recommended_top = recs[0] if recs else None
            if crop_key in recs:
                recommended_rank = recs.index(crop_key) + 1
            dec_meta = (batch.get("crop_decisions") or {}).get(crop_key)

    execution_id = f"crop-exec-{cultivation_id}"
    payload = {
        "execution_id": execution_id,
        "cultivation_id": cultivation_id,
        "decision_batch_id": decision_batch_id,
        "recommended_top_crop": recommended_top,
        "actual_planted_crop": crop_key,
        "matched_recommendation": crop_key == recommended_top if recommended_top else False,
        "in_top_k": recommended_rank is not None,
        "recommended_rank": recommended_rank,
        "area_acres": area_acres,
        "planted_on": planted_on,
        "decision": dec_meta,
    }
    db.execute(
        """INSERT OR IGNORE INTO crop_selection_events (owner_id, kind, id, payload_json)
           VALUES (?, 'cultivation_link', ?, ?)""",
        (owner, cultivation_id, json.dumps(payload, sort_keys=True)),
    )
    return payload


def _compute_crop_harvest_index(
    crop_id: str,
    area_acres: float,
    actual_production: float,
    production_unit: str,
    expected_norm_version: str | None = None,
) -> tuple[float | None, str, bool]:
    """Convert verified farmer harvest volume/weight into compatible [0, 100] within-crop productivity index.

    Enforces persisted training normalization artifact (ddof=1, std_fallback=0.5, z_clip=[-4,4], slope=12.5),
    DES crop unit compatibility (nuts vs bales vs tonnes/quintals/kg), and normalization version matching.
    Note: actual_production == 0.0 is valid (crop failure/zero yield); negative/non-finite or mismatched units are rejected.
    """
    art = load_outcome_normalization_artifact()
    active_norm_version = str(art.get("normalization_version", CROP_NORM_VERSION))
    if expected_norm_version and expected_norm_version != active_norm_version:
        return None, f"incompatible_normalization_version:{expected_norm_version}!={active_norm_version}", False

    unit_norm = (production_unit or "").strip().lower()
    area_ha = float(area_acres) * ACRES_TO_HECTARES
    if area_ha <= 0 or actual_production < 0 or not (math.isfinite(area_ha) and math.isfinite(actual_production)):
        return None, "invalid_area_or_production", False

    crop_meta = (art.get("crops") or {}).get(crop_id)
    if not crop_meta:
        return None, "missing_crop_baseline_distribution", False
    if not crop_meta.get("comparable_for_harvest_feedback", False):
        return None, "non_comparable_zero_des_median_crop", False

    accepted_units = set(crop_meta.get("accepted_farmer_units") or [])
    if unit_norm not in accepted_units:
        return None, f"unverified_or_incompatible_unit:{production_unit}_expected_{crop_meta.get('des_unit_category')}", False

    if unit_norm in {"tonnes", "tonne", "mt", "t"}:
        prod_des_units = float(actual_production)
    elif unit_norm in {"quintals", "quintal", "qtl"}:
        prod_des_units = float(actual_production) * 0.1
    elif unit_norm in {"kg", "kilograms", "kilogram"}:
        prod_des_units = float(actual_production) * 0.001
    elif unit_norm in {"nuts", "bales"}:
        prod_des_units = float(actual_production)
    else:
        return None, f"unverified_or_incompatible_unit:{production_unit}", False

    ratio = prod_des_units / area_ha
    log_r = math.log1p(max(0.0, ratio))
    mu = float(crop_meta["mean_log"])
    sd = float(crop_meta["std_log"]) or float(art.get("std_fallback", 0.5))
    z = (log_r - mu) / sd
    return rel_yield_z_to_index(z), f"comparable:{active_norm_version}:{crop_meta.get('des_unit_category')}", True


def record_harvest_outcome(
    db: sqlite3.Connection,
    *,
    owner: str,
    key: str,
    cultivation_id: str,
    actual_planted_crop: str,
    harvested_area_acres: float,
    actual_production: float,
    production_unit: str,
    harvest_date: str,
    execution_confirmed: bool = True,
    outcome_measure_quality: float = 0.90,
    notes: str = "",
) -> dict:
    """Record harvest execution-outcome -> A4 ACER -> Branch 1 R_W(a,c) + Branch 2 A5 CNDA + A6 a6_promote."""
    crop_key = norm_key(actual_planted_crop)
    digest = hashlib.sha256(json.dumps({
        "cultivation_id": cultivation_id, "crop": crop_key,
        "area": harvested_area_acres, "prod": actual_production,
        "unit": production_unit, "date": harvest_date, "confirmed": execution_confirmed,
    }, sort_keys=True).encode()).hexdigest()

    prev_req = db.execute(
        "SELECT payload_json FROM crop_selection_events WHERE owner_id = ? AND kind = 'req_harvest' AND id = ?",
        (owner, key),
    ).fetchone()
    if prev_req is not None:
        saved = json.loads(prev_req["payload_json"])
        if saved["digest"] != digest:
            raise ValueError("idempotency_key_conflict_on_harvest")
        return saved["result"]

    link_row = db.execute(
        "SELECT payload_json FROM crop_selection_events WHERE owner_id = ? AND kind = 'cultivation_link' AND id = ?",
        (owner, cultivation_id),
    ).fetchone()
    link = json.loads(link_row["payload_json"]) if link_row is not None else {
        "execution_id": f"crop-exec-{cultivation_id}",
        "cultivation_id": cultivation_id,
        "decision_batch_id": None,
        "recommended_top_crop": None,
        "actual_planted_crop": crop_key,
        "decision": None,
    }

    dec = link.get("decision")
    execution_id = link["execution_id"]
    prior_revs = [
        json.loads(r["payload_json"])
        for r in db.execute(
            "SELECT payload_json FROM crop_selection_events WHERE owner_id = ? AND kind = 'harvest_outcome' ORDER BY seq ASC",
            (owner,),
        ).fetchall()
    ]
    existing_revs = [r for r in prior_revs if r.get("execution_id") == execution_id]
    revision = len(existing_revs) + 1

    y_idx, comp_reason, unit_comparable = _compute_crop_harvest_index(
        crop_key,
        harvested_area_acres,
        actual_production,
        production_unit,
        expected_norm_version=(dec.get("normalization_version") if dec else None),
    )
    matched_decision = (
        dec is not None
        and crop_key == str(link.get("actual_planted_crop", crop_key)).lower()
        and (link.get("recommended_top_crop") in (None, crop_key) or link.get("in_top_k", False))
    )

    profile = build_crop_selection_profile(crop_key)
    erp, prof_history = _get_or_init_crop_erp(db, owner, profile)
    next_seq = int(db.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM crop_selection_events").fetchone()[0])

    # Determine A4 eligibility strictly per patent
    action_matches = dec is not None and (dec["partition"][2] == crop_key)
    eligible = bool(
        execution_confirmed
        and unit_comparable
        and y_idx is not None
        and action_matches
        and outcome_measure_quality > 0
        and matched_decision
    )
    expected_live = float(dec["expected_live"]) if (dec and dec.get("expected_live") is not None) else None
    expected_ref = float(dec["expected_ref"]) if (dec and dec.get("expected_ref") is not None) else None
    dev_live = (y_idx - expected_live) if (eligible and expected_live is not None) else None
    dev_ref = (y_idx - expected_ref) if (eligible and expected_ref is not None) else None

    if not execution_confirmed:
        eligibility_reason = "execution_not_confirmed"
    elif not unit_comparable or y_idx is None:
        eligibility_reason = comp_reason
    elif dec is None or not action_matches or not matched_decision:
        eligibility_reason = "no_matched_decision_attribution"
    else:
        eligibility_reason = "eligible"

    harvest_record = {
        "execution_id": execution_id,
        "cultivation_id": cultivation_id,
        "revision": revision,
        "actual_planted_crop": crop_key,
        "harvested_area_acres": float(harvested_area_acres),
        "actual_production": float(actual_production),
        "production_unit": production_unit,
        "harvest_date": harvest_date,
        "execution_confirmed": bool(execution_confirmed),
        "normalized_rel_productivity_idx": y_idx,
        "metric_unit": CROP_OUTCOME_METRIC,
        "normalization_version": CROP_NORM_VERSION,
        "comparability_reason": comp_reason,
        "quality": float(outcome_measure_quality),
        "notes": notes.strip(),
    }
    db.execute(
        "INSERT INTO crop_selection_events (owner_id, kind, id, payload_json) VALUES (?, 'harvest_outcome', ?, ?)",
        (owner, f"{execution_id}:h:r{revision}", json.dumps(harvest_record, sort_keys=True)),
    )

    acer_id = f"{execution_id}:r{revision}"
    learning: dict[str, object] = {
        "saved_acer": True,
        "relationship_updated": eligible,
        "eligibility_reason": eligibility_reason,
        "erp_updated": False,
        "erp_version": erp.version,
    }

    if dec is not None:
        full_ctx = {k: v for k, v in dec["context"]}
        full_ctx.update(dec.get("audit_context") or {})
        owner_tag = hashlib.sha256(str(owner).encode()).hexdigest()[:8]
        acer_payload = {
            "acer_id": acer_id,
            "decision_id": dec["decision_id"],
            "execution_id": execution_id,
            "cultivation_id": cultivation_id,
            "revision": revision,
            "crop_id": crop_key,
            "group_id": f"{dec['group']}:{cultivation_id[:6]}",
            "erp_version": int(dec.get("erp_version", 1)),
            "normalization_version": CROP_NORM_VERSION,
            "context": sorted(full_ctx.items()),
            "y": y_idx,
            "expected_live": expected_live,
            "expected_ref": expected_ref,
            "deviation_live": dev_live,
            "deviation_ref": dev_ref,
            "eligible": eligible,
            "reference_eligible": bool(eligible and dev_ref is not None),
            "reason": eligibility_reason,
            "quality": float(outcome_measure_quality),
        }
        db.execute(
            "INSERT INTO crop_selection_events (owner_id, kind, id, payload_json) VALUES (?, 'acer_record', ?, ?)",
            (owner, acer_id, json.dumps(acer_payload, sort_keys=True)),
        )

        # Branch 2 (ERP Adaptation via A5 Reference CNDA + Disjoint A6 Promotion) — independent of Branch 1
        if eligible and dev_ref is not None:
            all_cases = _load_crop_cases(db, owner, profile)
            pt = (CROP_PROFILE_ID, "india", crop_key, "cultivate_crop", 1, CROP_OUTCOME_METRIC)
            anchor = next((c for c in all_cases if c.episode == execution_id and c.revision == revision), None)
            if anchor is not None:
                prop_key = f"crop:v{erp.version}"
                prop_row = db.execute(
                    "SELECT payload_json FROM crop_selection_events WHERE owner_id = ? AND kind = 'priority_proposal' AND id = ?",
                    (owner, prop_key),
                ).fetchone()
                min_groups = int(profile["cnda"]["min_groups"])
                if prop_row is None:
                    results, receiver, donor, _ = engine.a5_screen_all(anchor, all_cases, erp, profile)
                    if receiver and donor and results[receiver].supported:
                        assoc = results[receiver]
                        disc_groups = frozenset(assoc.groups)
                        disc_cases = [
                            c for c in engine.visible_cases(all_cases, anchor.seq - 1)
                            if c.partition == pt and c.group in disc_groups and c.episode != anchor.episode
                        ]
                        if disc_cases and len(disc_groups) >= min_groups:
                            prop_payload = {
                                "parent_version": erp.version,
                                "anchor_seq": anchor.seq,
                                "anchor_group": anchor.group,
                                "crop_id": crop_key,
                                "receiver": receiver,
                                "donor": donor,
                                "discovery_starts": min(c.seq for c in disc_cases),
                                "discovery_ends": max(c.seq for c in disc_cases),
                                "discovery_groups": sorted(disc_groups),
                                "association": {
                                    "rho": assoc.rho, "groups": sorted(assoc.groups),
                                    "coverage": assoc.coverage, "supported": assoc.supported,
                                },
                            }
                            db.execute(
                                "INSERT OR IGNORE INTO crop_selection_events (owner_id, kind, id, payload_json) VALUES (?, 'priority_proposal', ?, ?)",
                                (owner, prop_key, json.dumps(prop_payload, sort_keys=True)),
                            )
                            learning["cnda_status"] = "screened_pending_confirmation"
                            learning["candidate_attribute"] = receiver
                else:
                    prop = json.loads(prop_row["payload_json"])
                    receiver, donor = prop["receiver"], prop["donor"]
                    candidate = engine.a6_transfer(erp, receiver, donor, profile)
                    disc_groups = frozenset(prop.get("discovery_groups", ()))
                    post_cases = sorted(
                        (
                            c for c in all_cases
                            if c.seq > int(prop["anchor_seq"]) and c.eligible and c.partition == pt
                            and c.group != prop["anchor_group"] and c.group not in disc_groups
                        ),
                        key=lambda c: c.seq,
                    )
                    conf_groups: list[str] = []
                    for c in post_cases:
                        if c.group not in conf_groups:
                            conf_groups.append(c.group)
                        if len(conf_groups) >= min_groups:
                            break
                    conf_set = frozenset(conf_groups)
                    conf_cases = [c for c in post_cases if c.group in conf_set] if len(conf_groups) >= min_groups else []
                    conf_ends = max((c.seq for c in conf_cases), default=-1)
                    prom_groups = list(dict.fromkeys(
                        c.group for c in post_cases if c.seq > conf_ends and c.group not in conf_set
                    ))
                    prom_set = frozenset(prom_groups)
                    prom_cases = [c for c in post_cases if c.seq > conf_ends and c.group in prom_set] if len(prom_set) >= min_groups else []

                    if len(conf_set) >= min_groups and len(prom_set) >= min_groups and conf_cases and prom_cases:
                        discovery = engine.Block(int(prop["discovery_starts"]), int(prop["discovery_ends"]), disc_groups)
                        confirmation = engine.Block(min(c.seq for c in conf_cases), conf_ends, conf_set)
                        promotion_blk = engine.Block(min(c.seq for c in prom_cases), max(c.seq for c in prom_cases), prom_set)

                        # Exact owner-scoped execution -> cultivation_link -> decision_batch_id -> crop_decision lineage (zero cross-decision or hardcoded 0.03 fallback)
                        owner_links = {
                            json.loads(r["payload_json"]).get("execution_id"): json.loads(r["payload_json"])
                            for r in db.execute(
                                "SELECT payload_json FROM crop_selection_events WHERE owner_id = ? AND kind = 'cultivation_link'",
                                (owner,),
                            ).fetchall()
                        }
                        owner_links[execution_id] = link
                        owner_batches = {
                            r["id"]: json.loads(r["payload_json"])
                            for r in db.execute(
                                "SELECT id, payload_json FROM crop_selection_events WHERE owner_id = ? AND kind = 'decision_batch'",
                                (owner,),
                            ).fetchall()
                        }

                        def _resolve_episode_decision(case_ep: str, ep_crop: str) -> tuple[dict | None, dict | None]:
                            lk = owner_links.get(case_ep)
                            if not lk:
                                return None, None
                            batch_id = lk.get("decision_batch_id")
                            batch_obj = owner_batches.get(batch_id) if batch_id else None
                            if batch_obj:
                                c_dec = (batch_obj.get("crop_decisions") or {}).get(ep_crop)
                                if c_dec and (not batch_id or str(c_dec.get("decision_id", "")).startswith(f"{batch_id}:")):
                                    return c_dec, batch_obj
                            emb = lk.get("decision")
                            if emb and batch_id and str(emb.get("decision_id", "")).startswith(f"{batch_id}:"):
                                return emb, batch_obj
                            return None, batch_obj

                        def _crop_ev_cost(case_ep: str, ep_crop: str, target_erp: engine.ERP) -> tuple[float | None, str]:
                            ep_dec, _ = _resolve_episode_decision(case_ep, ep_crop)
                            if not ep_dec:
                                return None, "missing_evidence_cost_lineage"
                            recorded_oc = ep_dec.get("recorded_offer_costs")
                            configured_oc = ep_dec.get("configured_offer_costs")
                            if not isinstance(recorded_oc, dict) and not isinstance(configured_oc, dict):
                                return None, "missing_evidence_cost_lineage"
                            total = 0.0
                            used_configured = False
                            for attr in target_erp.included:
                                if isinstance(recorded_oc, dict) and attr in recorded_oc and recorded_oc[attr] is not None:
                                    total += float(recorded_oc[attr])
                                elif isinstance(configured_oc, dict) and attr in configured_oc and configured_oc[attr] is not None:
                                    total += float(configured_oc[attr])
                                    used_configured = True
                                else:
                                    return None, f"unavailable_offer_cost:{attr}"
                            return total, ("configured_offer_estimate" if used_configured else "measured_acquisition_cost")

                        conf_vals: dict[str, list[float]] = {g: [] for g in conf_set}
                        cost_lineage_error: str | None = None
                        for c_case in conf_cases:
                            hist_c = tuple(h for h in all_cases if h.seq < c_case.seq)
                            pr = engine.a3_prior(hist_c, c_case.seq - 1, pt, profile) or 50.0
                            pe = engine.a3_estimate(c_case.context, hist_c, c_case.seq - 1, pt, dict(erp.weights), pr, profile)
                            ce = engine.a3_estimate(c_case.context, hist_c, c_case.seq - 1, pt, dict(candidate.weights), pr, profile)
                            if pe.mean is not None and ce.mean is not None:
                                p_cost, p_cost_src = _crop_ev_cost(c_case.episode, crop_key, erp)
                                c_cost, c_cost_src = _crop_ev_cost(c_case.episode, crop_key, candidate)
                                if p_cost is None or c_cost is None:
                                    cost_lineage_error = p_cost_src if p_cost is None else c_cost_src
                                    break
                                conf_vals[c_case.group].append(engine.information_gain(c_case.y, pe.mean, ce.mean, p_cost, c_cost, profile))
                        confirmation_gain = {g: sum(v) / len(v) for g, v in conf_vals.items() if v}

                        util_vals: dict[str, list[float]] = {g: [] for g in prom_set}
                        out_vals: dict[str, list[float]] = {g: [] for g in prom_set}
                        cov_d, cost_d, floss_d = [], [], []
                        violations_count = 0
                        counterfactual_error: str | None = None
                        if cost_lineage_error is None:
                            for p_case in prom_cases:
                                ep_dec, ep_batch = _resolve_episode_decision(p_case.episode, crop_key)
                                p_cost, p_cost_src = _crop_ev_cost(p_case.episode, crop_key, erp)
                                c_cost, c_cost_src = _crop_ev_cost(p_case.episode, crop_key, candidate)
                                if p_cost is None or c_cost is None or ep_dec is None:
                                    cost_lineage_error = p_cost_src if p_cost is None else (c_cost_src if c_cost is None else "missing_evidence_cost_lineage")
                                    break
                                hist_p = tuple(h for h in all_cases if h.seq < p_case.seq)
                                pr = engine.a3_prior(hist_p, p_case.seq - 1, pt, profile) or 50.0
                                pe = engine.a3_estimate(p_case.context, hist_p, p_case.seq - 1, pt, dict(erp.weights), pr, profile)
                                ce = engine.a3_estimate(p_case.context, hist_p, p_case.seq - 1, pt, dict(candidate.weights), pr, profile)

                                # Explicit hard-constraint violation check (no literal 0 placeholder)
                                if not ep_dec.get("mandatory_readiness_ok", False) or ep_dec.get("hard_constraint_violation", False):
                                    violations_count += 1
                                for core_k, core_rule in profile["core"].items():
                                    core_val = dict(p_case.context).get(core_k)
                                    if core_val is None or float(core_val) < float(core_rule["min_score"]):
                                        violations_count += 1

                                # Paired counterfactual guard: verify whether candidate ERP would have recommended a DIFFERENT unexecuted crop
                                p_cand_crop = crop_key
                                c_cand_crop = crop_key
                                if ep_batch and len(ep_batch.get("crop_decisions") or {}) > 1 and pe.mean is not None and ce.mean is not None:
                                    # Score sibling candidates recorded in same batch to verify policy action invariance
                                    best_p = (-1e9, crop_key)
                                    best_c = (-1e9, crop_key)
                                    for sib_cid, sib_dec in (ep_batch.get("crop_decisions") or {}).items():
                                        sib_pt = tuple(sib_dec.get("partition") or pt)
                                        sib_ctx = tuple((k, v) for k, v in (sib_dec.get("context") or p_case.context))
                                        sib_pr = float(sib_dec.get("expected_live", 50.0))
                                        sib_act = {"id": "cultivate_crop", "version": 1, "risk": float(sib_dec.get("action_risk", 0.08)), "action_cost": float(sib_dec.get("action_cost", 0.0))}
                                        s_pe = engine.a3_estimate(sib_ctx, hist_p, p_case.seq - 1, sib_pt, dict(erp.weights), sib_pr, profile)
                                        s_ce = engine.a3_estimate(sib_ctx, hist_p, p_case.seq - 1, sib_pt, dict(candidate.weights), sib_pr, profile)
                                        tp = engine.a3_candidate_score(sib_act, s_pe, profile)
                                        tc = engine.a3_candidate_score(sib_act, s_ce, profile)
                                        if tp is not None and tp["score"] > best_p[0]:
                                            best_p = (tp["score"], sib_cid)
                                        if tc is not None and tc["score"] > best_c[0]:
                                            best_c = (tc["score"], sib_cid)
                                    p_cand_crop, c_cand_crop = best_p[1], best_c[1]

                                if c_cand_crop != crop_key:
                                    cf_map = ep_dec.get("counterfactual_y_by_crop") or {}
                                    if c_cand_crop in cf_map:
                                        y_cand_obs = float(cf_map[c_cand_crop])
                                        y_parent_obs = float(p_case.y)
                                    else:
                                        counterfactual_error = "paired_counterfactual_unavailable"
                                        break
                                else:
                                    y_cand_obs = float(p_case.y)
                                    y_parent_obs = float(p_case.y)

                                a_cost = float(ep_dec.get("action_cost", 0.0))
                                a_risk = float(ep_dec.get("action_risk", 0.08))
                                p_util = engine.policy_utility(y_parent_obs, a_cost, p_cost, a_risk, profile)
                                c_util = engine.policy_utility(y_cand_obs, a_cost, c_cost, a_risk, profile)
                                util_vals[p_case.group].append(c_util - p_util)
                                out_vals[p_case.group].append((y_cand_obs - y_parent_obs) / 100.0)
                                cov_d.append(float(int(ce.mean is not None) - int(pe.mean is not None)))
                                cost_d.append(c_cost - p_cost)
                                if pe.mean is not None and ce.mean is not None:
                                    floss_d.append((abs(p_case.y - float(ce.mean)) - abs(p_case.y - float(pe.mean))) / 100.0)

                        utility_gain = {g: sum(v) / len(v) for g, v in util_vals.items() if v}
                        outcome_gain = {g: sum(v) / len(v) for g, v in out_vals.items() if v}
                        if cost_lineage_error is not None:
                            learning["promotion_status"] = cost_lineage_error
                        elif counterfactual_error is not None:
                            learning["promotion_status"] = counterfactual_error
                        elif set(confirmation_gain) == conf_set and set(utility_gain) == prom_set and set(outcome_gain) == prom_set and floss_d:
                            assoc_d = prop["association"]
                            assoc_obj = engine.Association(
                                rho=assoc_d["rho"], groups=tuple(assoc_d["groups"]),
                                coverage=assoc_d["coverage"], supported=bool(assoc_d["supported"]),
                            )
                            proposed, prom_status = engine.a6_promote(
                                erp, erp.version, receiver, donor, candidate, assoc_obj,
                                discovery, confirmation, promotion_blk,
                                confirmation_gain, utility_gain, outcome_gain, violations_count, profile,
                                coverage_delta=sum(cov_d) / len(cov_d),
                                cost_delta=sum(cost_d) / len(cost_d),
                                forecast_loss_delta=sum(floss_d) / len(floss_d),
                            )
                            learning["promotion_status"] = prom_status
                            learning["promotion_violations"] = violations_count
                            if prom_status == "promoted_offline" and proposed != erp:
                                next_info = _activate_crop_erp_version(
                                    db, owner, erp.version, proposed,
                                    f"Promoted {CROP_ATTRIBUTE_LABELS[receiver]} priority after disjoint harvest confirmation",
                                )
                                learning["erp_updated"] = True
                                learning["erp_version"] = next_info["version"]

    result = {
        "acer_id": acer_id,
        "execution_id": execution_id,
        "cultivation_id": cultivation_id,
        "revision": revision,
        "harvest": harvest_record,
        "learning": learning,
    }
    db.execute(
        "INSERT INTO crop_selection_events (owner_id, kind, id, payload_json) VALUES (?, 'req_harvest', ?, ?)",
        (owner, key, json.dumps({"digest": digest, "result": result}, sort_keys=True)),
    )
    return result


def get_crop_patent_status(db: sqlite3.Connection, owner: str) -> dict:
    """Return active crop_selection ERP version history, recent decision batches, and harvest ACER counts."""
    profile = build_crop_selection_profile("multi")
    erp, history = _get_or_init_crop_erp(db, owner, profile)
    acers = [
        json.loads(r["payload_json"])
        for r in db.execute(
            "SELECT payload_json FROM crop_selection_events WHERE owner_id = ? AND kind = 'acer_record' ORDER BY seq DESC LIMIT 20",
            (owner,),
        ).fetchall()
    ]
    return {
        "erp_version": erp.version,
        "weights": dict(erp.weights),
        "included_attributes": sorted(erp.included),
        "history": history,
        "recent_acers": acers,
    }


def restore_crop_erp_version(db: sqlite3.Connection, owner: str, target_version: int, reason: str = "Restored by farmer") -> dict:
    """Monotonic rollback to an earlier validated crop_selection ERP snapshot via patent_v3.a6_rollback_erp."""
    profile = build_crop_selection_profile("multi")
    erp, history = _get_or_init_crop_erp(db, owner, profile)
    target = next((h for h in history if h["version"] == target_version), None)
    if target is None or target["version"] >= erp.version:
        raise ValueError("invalid_rollback_target_version")
    target_erp = engine.ERP(
        target["version"],
        tuple((k, float(v)) for k, v in target["weights"]),
        frozenset(target["included"]),
        float(target["spent"]),
        int(target["promotions"]),
    )
    restored = engine.a6_rollback_erp(erp, target_erp, profile)
    return _activate_crop_erp_version(db, owner, erp.version, restored, f"Restored v{target_version}: {reason.strip()}")
