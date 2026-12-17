"""Final Hybrid ML + Agronomic + Historical + Climate/SHC Risk Crop Ranking Engine."""
from __future__ import annotations

from functools import lru_cache
import json
import os

import joblib
import numpy as np
import pandas as pd

from .climate_analysis import summarize_district_climate
from .confidence import assess_evidence_confidence
from .crop_suitability import evaluate_agronomic_suitability, seasonal_rain_bounds
from .data_loader import MODELS_DIR, load_crop_catalog, load_production_history
from .explainability import build_crop_explanation
from .historical_analysis import summarize_district_crop_history
from .model_training import COLDSTART_NUMERIC_FEATURES, FULL_NUMERIC_FEATURES, CATEGORICAL_FEATURES
from .preprocessing import india_season_for_date, norm_season, resolve_district_scope
from .shared_features import (
    build_raw_ml_range_fits,
    canonical_state_district,
    compute_duration_fit,
    compute_prevalence_maps,
)
from .soil_analysis import analyze_district_shc, analyze_farmer_soil_test


@lru_cache(maxsize=8)
def _state_and_national_prevalence(max_year_exclusive: int = 2016) -> tuple[dict[tuple[str, str, str], float], dict[tuple[str, str], float]]:
    """Precompute shared 10-year trailing deduplicated state-season and national-season prevalence."""
    hist = load_production_history()
    sub = hist[(hist["Crop_Year"] < max_year_exclusive) & hist["crop_id"].notna()].copy()
    if sub.empty:
        return {}, {}
    pairs = sub[["State_Name", "District_Name"]].drop_duplicates()
    cmap = {
        (r.State_Name, r.District_Name): canonical_state_district(r.State_Name, r.District_Name)[:2]
        for r in pairs.itertuples(index=False)
    }
    sub["canon_state"] = [cmap[(s, d)][0] for s, d in zip(sub["State_Name"], sub["District_Name"])]
    sub["canon_district"] = [cmap[(s, d)][1] for s, d in zip(sub["State_Name"], sub["District_Name"])]
    return compute_prevalence_maps(sub, max_year_exclusive=max_year_exclusive, lookback_years=10)


class HybridCropRecommender:
    """Thread-safe loaded hybrid recommender combining trained sklearn artifacts and agronomic rules."""

    def __init__(self) -> None:
        self.manifest = {}
        self.full_model = None
        self.cold_model = None
        self.prod_model = None
        manifest_path = MODELS_DIR / "model_manifest.json"
        if manifest_path.is_file():
            self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (MODELS_DIR / "suitability_full_model.joblib").is_file():
            self.full_model = joblib.load(MODELS_DIR / "suitability_full_model.joblib")
            if hasattr(self.full_model, "named_steps") and "clf" in self.full_model.named_steps:
                self.full_model.named_steps["clf"].n_jobs = 1
        if (MODELS_DIR / "suitability_coldstart_model.joblib").is_file():
            self.cold_model = joblib.load(MODELS_DIR / "suitability_coldstart_model.joblib")
            if hasattr(self.cold_model, "named_steps") and "clf" in self.cold_model.named_steps:
                self.cold_model.named_steps["clf"].n_jobs = 1
        if (MODELS_DIR / "productivity_model.joblib").is_file():
            self.prod_model = joblib.load(MODELS_DIR / "productivity_model.joblib")
            if hasattr(self.prod_model, "named_steps") and "reg" in self.prod_model.named_steps:
                self.prod_model.named_steps["reg"].n_jobs = 1

    def recommend(
        self,
        *,
        state_name: str,
        district_name: str,
        season: str | None = None,
        soil_ph: float | None = None,
        nitrogen: float | None = None,
        phosphorus: float | None = None,
        potassium: float | None = None,
        soil_source: str = "Farmer soil test",
        irrigation_method: str | None = None,
        water_availability: str | None = None,
        top_k: int = 5,
        as_of_year: int | None = None,
        history_override: dict | None = None,
        shc_override: dict | None = None,
        climate_override: dict | None = None,
        farmer_soil_override: dict | None = None,
        use_v2_models: bool = False,
    ) -> dict:
        state_clean = (state_name or "").strip()
        district_clean = (district_name or "").strip()
        if not state_clean or not district_clean:
            raise ValueError("Both state_name and district_name are required.")

        chosen_season = (season or "").strip() or india_season_for_date()
        s_key = norm_season(chosen_season)
        scope = resolve_district_scope(state_clean, district_clean)

        farmer_soil = (
            farmer_soil_override
            if farmer_soil_override is not None
            else analyze_farmer_soil_test(
                ph=soil_ph, nitrogen=nitrogen, phosphorus=phosphorus, potassium=potassium, source=soil_source,
            )
        )
        district_shc = (
            shc_override
            if shc_override is not None
            else analyze_district_shc(state_clean, district_clean, as_of_year=as_of_year)
        )
        climate = (
            climate_override
            if climate_override is not None
            else summarize_district_climate(state_clean, district_clean, season=chosen_season, max_year_exclusive=as_of_year)
        )
        hist_cutoff = as_of_year if as_of_year is not None else 2025
        history = (
            history_override
            if history_override is not None
            else summarize_district_crop_history(state_clean, district_clean, season=chosen_season, max_year_exclusive=hist_cutoff)
        )
        # If no records exist for requested season in an otherwise archived district, keep season strict (empty crops dict)
        # so Rabi does not pretend Kharif crops grow in winter without flagging.

        has_history = history.get("status") == "available" and len(history.get("crops", {})) > 0
        has_climate = climate.get("coverage_years", 0) > 0 and climate.get("seasonal_tmean_c") is not None

        if not has_history and not has_climate:
            return {
                "status": "insufficient_evidence",
                "methodology": "No district climate series or historical cultivation archive matched this location.",
                "location": {
                    "state": state_clean,
                    "district": district_clean,
                    "season": chosen_season,
                    **scope,
                },
                "soil_profile": {"farmer_soil": farmer_soil, "district_shc": district_shc},
                "climate_summary": climate,
                "model_info": {
                    "architecture": "Hybrid Agronomic + ML",
                    "ml_model_used": None,
                    "score_is_probability": False,
                },
                "recommendations": [],
            }

        catalog = load_crop_catalog()
        if history.get("status") == "withheld_by_erp_policy":
            state_prev, nat_prev = {}, {}
        else:
            prev_cutoff = int(as_of_year) if as_of_year is not None else 2016
            state_prev, nat_prev = _state_and_national_prevalence(prev_cutoff)
        canon_s, _, _ = canonical_state_district(state_clean, district_clean)

        # Prepare batch feature rows for ML scoring across all canonical crops
        ml_rows = []
        agro_results = {}
        hist_crops = history.get("crops", {})

        for c in catalog:
            r = c["ranges"]
            c_dict = {
                "crop_id": c["crop_id"],
                "crop_name": c["display_name"],
                "temp_min": float(r["temperature"]["min"]),
                "temp_max": float(r["temperature"]["max"]),
                "rain_min": float(r["rainfall"]["min"]),
                "rain_max": float(r["rainfall"]["max"]),
                "ph_min": float(r["soil_ph"]["min"]),
                "ph_max": float(r["soil_ph"]["max"]),
                "duration_min": float(r["duration"]["min"]),
                "duration_max": float(r["duration"]["max"]),
                "water_need_json": c["indicative_crop_water_need"],
            }
            agro = evaluate_agronomic_suitability(
                c_dict, climate, farmer_soil, district_shc,
                season=chosen_season,
                irrigation_method=irrigation_method,
                water_availability=water_availability,
            )
            agro_results[c["crop_id"]] = (c_dict, agro)

            hc = hist_crops.get(c["crop_id"], {})
            yrs = hc.get("years_grown", [])
            arch_latest = history.get("latest_year")
            ref_latest_yr = (as_of_year - 1) if as_of_year is not None else (int(arch_latest) if arch_latest is not None else 2015)
            recent_start = ref_latest_yr - 9
            recent_yrs = [y for y in yrs if recent_start <= y <= ref_latest_yr]
            recency_sum = sum(1.0 / (1.0 + max(0, ref_latest_yr - y) / 10.0) for y in recent_yrs)
            survey_tot = max(len([y for y in history.get("years_covered", []) if recent_start <= y <= ref_latest_yr]), 1)
            med_rel_z = float(hc["med_rel_yield_z"]) if hc.get("med_rel_yield_z") is not None else np.nan
            tmean = climate.get("seasonal_tmean_c")
            rain_mm = climate.get("seasonal_rainfall_mm")
            raw_t_fit, raw_r_fit = build_raw_ml_range_fits(tmean, rain_mm, c_dict, chosen_season)
            r_lo_s, r_hi_s = seasonal_rain_bounds(
                c_dict["rain_min"], c_dict["rain_max"], chosen_season, c_dict["duration_min"], c_dict["duration_max"]
            )

            ml_rows.append({
                "hist_years_count": float(len(recent_yrs)),
                "hist_years_since_last": float((ref_latest_yr + 1) - max(yrs)) if yrs else 25.0,
                "hist_recency_sum": float(recency_sum),
                "hist_freq_ratio": float(len(recent_yrs) / survey_tot) if has_history else 0.0,
                "hist_med_rel_yield": med_rel_z,
                "hist_mean_area_log": float(np.log1p(hc["median_area_ha"])) if hc.get("median_area_ha") is not None else np.nan,
                "state_season_prevalence": float(state_prev.get((canon_s, s_key, c["crop_id"]), 0.0)),
                "national_season_prevalence": float(nat_prev.get((s_key, c["crop_id"]), 0.0)),
                "seas_tmean_prior": float(tmean) if tmean is not None else np.nan,
                "seas_rain_prior": float(rain_mm) if rain_mm is not None else np.nan,
                "rain_cv_10yr": float(climate["rainfall_cv"]) if climate.get("rainfall_cv") is not None else np.nan,
                "hot_days_10yr": float(climate["hot_days_ge_35c"]) if climate.get("hot_days_ge_35c") is not None else np.nan,
                "cold_nights_10yr": float(climate["cold_nights_lt_10c"]) if climate.get("cold_nights_lt_10c") is not None else np.nan,
                "dry_days_10yr": float(climate["dry_days"]) if climate.get("dry_days") is not None else np.nan,
                "heavy_rain_days_10yr": float(climate["heavy_rain_days"]) if climate.get("heavy_rain_days") is not None else np.nan,
                "temp_suitability_fit": float(raw_t_fit) if raw_t_fit is not None else np.nan,
                "rain_suitability_fit": float(raw_r_fit) if raw_r_fit is not None else np.nan,
                "temp_center_dev_c": (float(tmean) - (c_dict["temp_min"] + c_dict["temp_max"]) / 2.0) if tmean is not None else np.nan,
                "rain_center_dev_mm": (float(rain_mm) - (r_lo_s + r_hi_s) / 2.0) if rain_mm is not None else np.nan,
                "duration_suitability_fit": compute_duration_fit(chosen_season, c_dict["duration_min"], c_dict["duration_max"]),
                "crop_ph_mid": (c_dict["ph_min"] + c_dict["ph_max"]) / 2.0,
                "crop_duration_mid": (c_dict["duration_min"] + c_dict["duration_max"]) / 2.0,
                "is_kharif": 1 if s_key == "kharif" else 0,
                "is_rabi": 1 if s_key == "rabi" else 0,
                "is_summer": 1 if s_key == "summer" else 0,
                "season_key": s_key if s_key in {"kharif", "rabi", "summer"} else "kharif",
                "crop_id": c["crop_id"],
            })

        feat_df = pd.DataFrame(ml_rows)
        alpha = float(self.manifest.get("hybrid_alpha", 0.65))
        ml_artifact_used = None
        if use_v2_models:
            from .v2_runtime_models import enrich_v2_feature_frame, load_v2_models
            v2m = load_v2_models()
            v2_df = enrich_v2_feature_frame(feat_df, state_clean, district_clean, climate, history)
            if has_history and v2m.get("suit_full") is not None:
                sf = v2m["suit_full"]
                ml_probs = sf.predict_proba(v2_df[list(sf.feature_names_in_)])[:, 1]
                ml_mode = "V2_ExtraTreesClassifier_Full"
                ml_artifact_used = v2m["paths"]["suit_full"]
            elif v2m.get("suit_cold") is not None:
                sc = v2m["suit_cold"]
                ml_probs = sc.predict_proba(v2_df[list(sc.feature_names_in_)])[:, 1]
                ml_mode = "V2_ExtraTreesClassifier_ColdStart"
                ml_artifact_used = v2m["paths"]["suit_cold"]
                alpha = 0.55
            else:
                ml_probs = np.full(len(feat_df), np.nan)
                ml_mode = "AgronomicRuleFallback"
        elif has_history and self.full_model is not None:
            ml_probs = self.full_model.predict_proba(feat_df[FULL_NUMERIC_FEATURES + CATEGORICAL_FEATURES])[:, 1]
            ml_mode = self.manifest.get("suitability_best_ml", "HistGradientBoostingClassifier")
            ml_artifact_used = str(MODELS_DIR / "suitability_full_model.joblib")
        elif self.cold_model is not None:
            ml_probs = self.cold_model.predict_proba(feat_df[COLDSTART_NUMERIC_FEATURES + CATEGORICAL_FEATURES])[:, 1]
            ml_mode = self.manifest.get("coldstart_ml", "HistGradientBoostingClassifier(NoLag)")
            ml_artifact_used = str(MODELS_DIR / "suitability_coldstart_model.joblib")
            alpha = 0.55
        else:
            ml_probs = np.full(len(feat_df), np.nan)
            ml_mode = "AgronomicRuleFallback"

        scored = []
        for idx, c in enumerate(catalog):
            cid = c["crop_id"]
            c_dict, agro = agro_results[cid]
            hc = hist_crops.get(cid)
            agro_score = float(agro["agronomic_score"] or 50.0)
            ml_p = float(ml_probs[idx]) if np.isfinite(ml_probs[idx]) else None

            if ml_p is not None:
                # Calibrated blend: balance seasonal ML pattern (scaled cleanly to 0-100) with agronomic rules
                ml_scaled = 100.0 * (ml_p ** 0.55)
                base_score = alpha * ml_scaled + (1.0 - alpha) * agro_score
            else:
                base_score = agro_score

            # Incorporate farmer plot soil & irrigation fidelity (not in historical 2007-2015 ML matrix)
            soil_adj = 0.0
            if farmer_soil.get("status") == "available" and agro.get("soil_score") is not None:
                soil_adj = (float(agro["soil_score"]) - 70.0) * 0.22
            water_adj = 0.0
            if irrigation_method or water_availability:
                w_sc = agro.get("water_score")
                r_sc = agro.get("rainfall_score")
                if w_sc is not None and r_sc is not None:
                    water_adj = (w_sc - r_sc) * 0.20

            # Within-crop historical productivity & trend adjustment (unitless percentile)
            prod_adj = 0.0
            if hc:
                if hc.get("within_crop_percentile") is not None:
                    prod_adj += (float(hc["within_crop_percentile"]) - 50.0) * 0.08
                if hc.get("yield_trend_pct_per_yr") is not None:
                    prod_adj += float(np.clip(hc["yield_trend_pct_per_yr"], -5.0, 5.0)) * 0.6

            # Climate & SHC risk penalty
            risk_pen = 0.0
            if (climate.get("rainfall_cv") or 0.0) >= 0.35:
                risk_pen += 2.5
            if agro.get("shc_notes"):
                risk_pen += 1.5

            final_score = base_score + soil_adj + water_adj + prod_adj - risk_pen
            if not agro["eligible"]:
                final_score *= 0.35
            final_score = round(float(np.clip(final_score, 0.0, 99.9)), 2)

            conf = assess_evidence_confidence(
                scope=scope,
                climate=climate,
                history_crop=hc,
                farmer_soil=farmer_soil,
                district_shc=district_shc,
                irrigation_supplied=bool(irrigation_method),
                water_supplied=bool(water_availability),
            )
            ml_details = {
                "suitability_prob": ml_p,
                "rel_yield_pct": hc.get("within_crop_percentile") if hc else None,
            }
            explanation = build_crop_explanation(
                crop=c_dict,
                rank=None,
                final_score=final_score,
                agronomic=agro,
                confidence=conf,
                climate=climate,
                history_crop=hc,
                farmer_soil=farmer_soil,
                district_shc=district_shc,
                season=chosen_season,
                irrigation_method=irrigation_method,
                water_availability=water_availability,
                ml_details=ml_details,
            )

            scored.append({
                "crop_id": cid,
                "crop": c_dict["crop_name"],
                "final_score": final_score,
                "eligible": agro["eligible"],
                "agronomic_score": agro["agronomic_score"],
                "climate_score": agro["climate_score"],
                "soil_score": agro["soil_score"],
                "soil_provenance": agro["soil_provenance"],
                "water_score": agro["water_score"],
                "duration_score": agro["duration_score"],
                "ml_suitability_prob": round(ml_p, 6) if ml_p is not None else None,
                "ml_suitability_score": round(ml_p * 100.0, 2) if ml_p is not None else None,
                "raw_temperature_score": agro.get("raw_temperature_score"),
                "raw_rainfall_score": agro.get("raw_rainfall_score"),
                "historical_frequency_score": hc["frequency_score"] if hc else None,
                "historical_years": hc["years_grown"] if hc else [],
                "historical_median_yield_ratio": hc["median_yield_ratio"] if hc else None,
                "historical_yield_unit_note": "provisional production-units per area-unit (crop-specific units unverified)" if hc and hc.get("median_yield_ratio") is not None else None,
                "within_crop_percentile": hc["within_crop_percentile"] if hc else None,
                "yield_trend_pct_per_yr": hc["yield_trend_pct_per_yr"] if hc else None,
                "growth_duration_days": [int(c_dict["duration_min"]), int(c_dict["duration_max"])],
                "confidence": conf["level"],
                "confidence_score": conf["confidence_score"],
                "confidence_factors": conf["factors"],
                "missing_indicators": conf["missing_indicators"],
                "explanation": explanation,
            })

        scored.sort(key=lambda r: (-int(r["eligible"]), -r["final_score"], -r["confidence_score"], r["crop"]))
        top = scored[:top_k]
        for idx, item in enumerate(top, 1):
            item["rank"] = idx
            item["explanation"]["summary"] = item["explanation"]["summary"].replace("Rank -", f"Rank {idx}", 1)

        return {
            "status": "screened",
            "methodology": (
                f"Hybrid recommendation combining {ml_mode} with agronomic climate/soil/water/duration suitability, "
                "within-crop historical performance, 12-nutrient SHC district context, and separate evidence confidence."
            ),
            "location": {
                "state": state_clean,
                "district": district_clean,
                "season": chosen_season,
                **scope,
            },
            "soil_profile": {"farmer_soil": farmer_soil, "district_shc": district_shc},
            "climate_summary": climate,
            "model_info": {
                "architecture": "Hybrid Agronomic + ML",
                "ml_model_used": ml_mode,
                "suitability_artifact": ml_artifact_used,
                "hybrid_alpha": alpha,
                "productivity_model": self.manifest.get("productivity_model"),
                "score_is_probability": False,
                "score_label": "Hybrid Suitability Score (0-100, heuristic/ranking index, not harvest probability)",
            },
            "recommendations": top,
            "all_screened_count": len(scored),
        }


@lru_cache(maxsize=1)
def get_recommender() -> HybridCropRecommender:
    return HybridCropRecommender()
