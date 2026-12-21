"""Research-Only V3 ML Inference & Financial Compatibility Interface (Isolated from Production)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd

from src.data_v3.risk_intelligence import assess_agricultural_risk
from src.data_v3.unified_repository import UnifiedV3EvidenceRepository, _norm_key

V3_MODEL_ROOT = Path("models/crop_recommender_v3")


@lru_cache(maxsize=8)
def _load_joblib(path_str: str) -> Any:
    return joblib.load(path_str)


@lru_cache(maxsize=4)
def _load_json(path_str: str) -> dict[str, Any]:
    with open(path_str, "r", encoding="utf-8") as f:
        return json.load(f)


class ResearchV3InferenceEngine:
    """Isolated V3 research inference routing annual/seasonal/state yield, suitability, risk & financial checks."""

    def __init__(
        self,
        model_root: str | Path = V3_MODEL_ROOT,
        repo: Optional[UnifiedV3EvidenceRepository] = None,
    ) -> None:
        self.model_root = Path(model_root)
        self.repo = repo or UnifiedV3EvidenceRepository()

    def predict_crop_research_profile(
        self,
        state: str,
        district: Optional[str],
        crop_id: str,
        budget_inr: float,
        land_area_acres: float,
        decision_date: str = "2025-01-01",
        season: str = "Kharif",
    ) -> dict[str, Any]:
        """Run isolated V3 research inference for a (State, District, Budget, Land Area, Crop) query."""
        crop_k = str(crop_id).strip().lower()
        ev = self.repo.get_crop_evidence(
            state=state, district=district, crop_id=crop_k,
            decision_date=decision_date, season=season, land_area_acres=land_area_acres,
        )
        risk = assess_agricultural_risk(ev)

        # Build single-row feature frame matching V3 training schema
        agro = ev["agronomy"]["value"] or {}
        cwr = (ev["water_and_irrigation"]["value"] or {}).get("crop_water_params") or {}
        gw = (ev["water_and_irrigation"]["value"] or {}).get("groundwater_2025") or {}
        soil = ev["soil"]["value"] or {}
        lc = ev["lifecycle"]["value"] or {}
        prod_v = ev["production"].get("value") or {}
        is_per = 1 if lc.get("classification") != "annual_or_biennial" else 0

        feat = {
            "state_key": _norm_key(state),
            "season_key": str(season).strip().lower(),
            "crop_id": crop_k,
            "annual_rainfall_mm": np.nan, "kharif_rainfall_mm": np.nan, "rabi_rainfall_mm": np.nan, "summer_rainfall_mm": np.nan,
            "annual_tmin_c": np.nan, "annual_tmax_c": np.nan, "annual_tmean_c": np.nan,
            "hot_days_tmax_ge_35c": np.nan, "cold_nights_tmin_lt_10c": np.nan,
            "nitrogen_high_prop": soil.get("nitrogen_high_prop", np.nan),
            "phosphorus_high_prop": soil.get("phosphorus_high_prop", np.nan),
            "potassium_high_prop": soil.get("potassium_high_prop", np.nan),
            "soilph_neutral_prop": soil.get("soilph_neutral_prop", np.nan),
            "gw_extraction_stage_pct": gw.get("stage_of_extraction_pct", np.nan),
            "temp_min_c": agro.get("temp_min_c", np.nan),
            "temp_max_c": agro.get("temp_max_c", np.nan),
            "rainfall_min_mm": agro.get("rainfall_min_mm", np.nan),
            "rainfall_max_mm": agro.get("rainfall_max_mm", np.nan),
            "soil_ph_min": agro.get("soil_ph_min", np.nan),
            "soil_ph_max": agro.get("soil_ph_max", np.nan),
            "growth_cycle_min_days": agro.get("growth_cycle_min_days", np.nan),
            "kc_mid": cwr.get("kc_mid", np.nan),
            "depletion_fraction_p": cwr.get("depletion_fraction_p", np.nan),
            "is_perennial": is_per,
            "clim_temp_in_crop_range": np.nan,
            "clim_rain_ratio_to_min": np.nan,
            "hist_obs_count_lag1": prod_v.get("observation_count", 0),
            "hist_yield_mean_lag1": prod_v.get("mean_yield_per_ha", np.nan),
            "hist_area_mean_lag1": prod_v.get("latest_area_ha", np.nan),
            "has_hist_adoption": 1 if prod_v.get("observation_count", 0) > 0 else 0,
        }
        X_df = pd.DataFrame([feat])

        # Suitability inference
        has_hist = feat["has_hist_adoption"] == 1 and ev["production"]["geographic_granularity"] == "district"
        suit_path = self.model_root / f"suitability/suitability_{'full_history' if has_hist else 'cold_start'}_v3.joblib"
        suit_pipe = _load_joblib(str(suit_path))
        suit_prob = float(suit_pipe.predict_proba(X_df[suit_pipe.feature_names_in_])[:, 1][0])

        # Physical yield routing: Seasonal -> Annual District -> State Research -> Historical Reference
        seas_art = _load_joblib(str(self.model_root / f"physical_yield/seasonal_yield_{'full_history' if has_hist else 'cold_start'}_v3.joblib"))
        ann_art = _load_joblib(str(self.model_root / "physical_yield/annual_district_yield_v3.joblib"))
        st_art = _load_joblib(str(self.model_root / "physical_yield/state_research_yield_v3.joblib"))
        ref_stats = _load_json(str(self.model_root / "physical_yield/historical_reference_stats_v3.json"))

        prod_unit_raw = str((ev.get("crop_identity") or {}).get("production_unit") or "Tonnes").strip()
        unit_low = prod_unit_raw.lower()
        if "nut" in unit_low:
            yld_unit = "nuts/ha"
            exp_unit = "nuts"
        elif "170" in unit_low and "bale" in unit_low:
            yld_unit = "bales/ha (170 kg)"
            exp_unit = "bales (170 kg)"
        elif "180" in unit_low and "bale" in unit_low:
            yld_unit = "bales/ha (180 kg)"
            exp_unit = "bales (180 kg)"
        elif "bale" in unit_low:
            yld_unit = "bales/ha"
            exp_unit = "bales"
        else:
            yld_unit = "tonnes/ha"
            exp_unit = "tonnes"

        if crop_k in seas_art["supported_crops"]:
            y_log = float(seas_art["pipeline"].predict(X_df[seas_art["features"]])[0])
            q90 = float(seas_art["conformal_q90"])
            yield_out = {
                "pathway": "seasonal_district_ml", "unit": yld_unit, "expected_production_unit": exp_unit,
                "point_estimate": round(float(np.expm1(y_log)), 3),
                "interval_90": [round(float(np.expm1(max(0.0, y_log - q90))), 3), round(float(np.expm1(y_log + q90)), 3)],
            }
        elif crop_k in ann_art["supported_crops"]:
            y_log = float(ann_art["pipeline"].predict(X_df[ann_art["features"]])[0])
            yield_out = {
                "pathway": "annual_district_ml", "unit": yld_unit, "expected_production_unit": exp_unit,
                "point_estimate": round(float(np.expm1(y_log)), 3), "interval_90": None,
            }
        elif crop_k in st_art["supported_crops"]:
            y_log = float(st_art["pipeline"].predict(X_df[st_art["features"]])[0])
            yield_out = {
                "pathway": "state_research_ml_only", "unit": yld_unit, "expected_production_unit": exp_unit,
                "point_estimate": round(float(np.expm1(y_log)), 3), "interval_90": None,
            }
        else:
            yield_out = {"pathway": "historical_statistical_reference_only", "unit": yld_unit, "expected_production_unit": exp_unit, "reference": ref_stats.get(crop_k), "point_estimate": None}

        # Financial Research Compatibility (strictly non-operational when 2026 costs are unverified)
        cost_ev = ev["economics_cost"]
        hist_cost = cost_ev.get("historical_observed_expenditure")
        est_cost_total = hist_cost.get("estimated_total_inr_for_land_area") if hist_cost else None
        budget_util = round(est_cost_total / budget_inr, 3) if (est_cost_total and budget_inr > 0) else None

        return {
            "query": ev["query"],
            "suitability_v3_prob": round(suit_prob, 4),
            "suitability_mode": "full_history" if has_hist else "cold_start",
            "physical_yield_v3": yield_out,
            "agricultural_risk": risk,
            "financial_research_compatibility": {
                "operational_financial_ready": False,
                "historical_observed_cost_inr_total": est_cost_total,
                "budget_utilization_ratio_historical": budget_util,
                "lifecycle_separation_required": bool(is_per),
                "restriction": "Historical cost only; not validated 2026 operational expenditure",
            },
        }
