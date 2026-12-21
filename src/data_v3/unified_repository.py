"""Unified V3 Agricultural Evidence Repository (Research-Only, Point-in-Time Safe)."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.data_v3.economics.cost_repository import get_crop_cost_evidence
from src.data_v3.economics.market_repository import get_crop_market_evidence

V2_ROOT = Path("data/processed_v2")
V3_ROOT = Path("data/processed_v3")


def _norm_key(val: Optional[str]) -> Optional[str]:
    if val is None:
        return None
    s = re.sub(r"[^a-z0-9]+", "_", str(val).strip().lower()).strip("_")
    return s or None


@lru_cache(maxsize=24)
def _load_parquet(path_str: str) -> pd.DataFrame:
    return pd.read_parquet(path_str)


def _filter_as_of_date(df: pd.DataFrame, decision_date: Optional[str], col: str = "availability_date") -> pd.DataFrame:
    if not decision_date or df.empty or col not in df.columns:
        return df
    avail = df[col].astype(str).str[:10]
    mask = df[col].isna() | (avail == "None") | (avail == "nan") | (avail <= str(decision_date)[:10])
    return df[mask]


def _filter_year_as_of(df: pd.DataFrame, decision_date: Optional[str], year_col: str) -> pd.DataFrame:
    if not decision_date or df.empty or year_col not in df.columns:
        return df
    cutoff_year = int(str(decision_date)[:4])
    yrs = pd.to_numeric(df[year_col], errors="coerce")
    return df[yrs.isna() | (yrs <= cutoff_year)]


def _compute_freshness(avail_date: Optional[str], decision_date: Optional[str]) -> str:
    if not avail_date or str(avail_date) in ("None", "nan", ""):
        return "unknown_date"
    if not decision_date:
        return "reference_latest"
    try:
        d_yr = int(str(decision_date)[:4])
        a_yr = int(str(avail_date)[:4])
        gap = d_yr - a_yr
        if gap <= 1:
            return "fresh_within_1y"
        if gap <= 3:
            return "aging_2_to_3y"
        return "historical_gt_3y"
    except ValueError:
        return "unknown_date"


class UnifiedV3EvidenceRepository:
    """Coherent point-in-time retrieval interface across all V3 & preserved V2 domains."""

    def __init__(self, v2_root: str | Path = V2_ROOT, v3_root: str | Path = V3_ROOT) -> None:
        self.v2_root = Path(v2_root)
        self.v3_root = Path(v3_root)

    def get_crop_evidence(
        self,
        state: str,
        district: Optional[str],
        crop_id: str,
        decision_date: Optional[str] = None,
        season: Optional[str] = None,
        lifecycle_stage: Optional[str] = None,
        land_area_acres: float = 1.0,
    ) -> dict[str, Any]:
        """Retrieve point-in-time, provenance-tagged agricultural evidence for a (State, District, Crop)."""
        crop_k = str(crop_id).strip().lower()
        state_k = _norm_key(state)
        district_k = _norm_key(district)

        # 1. Crop Dimension & Agronomy & Lifecycle
        dim_crops = _load_parquet(str(self.v2_root / "dimensions/dim_crops.parquet"))
        c_row = dim_crops[dim_crops["crop_id"] == crop_k]
        if c_row.empty:
            raise ValueError(f"Unknown canonical crop_id: {crop_id}")
        c_info = c_row.iloc[0].to_dict()

        agro_df = _load_parquet(str(self.v3_root / "agronomy/crop_agronomic_profiles_v3.parquet"))
        agro_row = agro_df[agro_df["canonical_crop_id"] == crop_k]
        agro_dict = agro_row.iloc[0].to_dict() if not agro_row.empty else {}

        lc_df = _load_parquet(str(self.v3_root / "production/perennial_lifecycle_profiles_v3.parquet"))
        lc_row = lc_df[lc_df["canonical_crop_id"] == crop_k]
        lc_dict = lc_row.iloc[0].to_dict() if not lc_row.empty else {}

        # 2. Production Evidence (District -> State -> National strictly separated)
        prod_block = self._get_production_block(crop_k, state_k, district_k, decision_date, season)

        # 3. Climate Evidence (V2 unified 2000-2025)
        climate_block = self._get_climate_block(state_k, district_k, decision_date)

        # 4. Soil Evidence (V3 SHC district category shares)
        soil_block = self._get_soil_block(state_k, district_k, decision_date)

        # 5. Water, Crop Water & Irrigation Evidence
        water_block = self._get_water_block(crop_k, state_k, district_k, decision_date)

        # 6. Economics (Reuse validated V3 Cost & Market repositories)
        cost_block = get_crop_cost_evidence(
            crop_id=crop_k,
            state=state,
            district=district,
            decision_date=decision_date,
            season=season,
            land_area_acres=land_area_acres,
            production_lifecycle=lifecycle_stage,
            data_path=self.v3_root / "economics/CULTIVATION_COST_EXPANDED_V3.parquet",
        )
        market_block = get_crop_market_evidence(
            crop_id=crop_k,
            state=state,
            district=district,
            decision_date=decision_date,
            season=season,
            market_dir=self.v3_root / "economics/market",
        )

        return {
            "query": {
                "state": state,
                "district": district,
                "canonical_crop_id": crop_k,
                "decision_date": decision_date,
                "season": season,
                "lifecycle_stage": lifecycle_stage,
                "land_area_acres": land_area_acres,
            },
            "crop_identity": {
                "canonical_crop_id": crop_k,
                "canonical_crop_name": c_info.get("canonical_crop_name"),
                "scientific_name": c_info.get("scientific_name"),
                "crop_category": c_info.get("crop_category"),
                "production_unit": c_info.get("production_unit"),
            },
            "agronomy": {
                "value": agro_dict,
                "evidence_type": "crop_biophysical_parameters",
                "source_provenance": agro_dict.get("agronomy_source"),
                "geographic_granularity": "crop_catalog",
                "missingness_status": "available" if agro_dict else "missing",
                "compatibility_status": "compatible",
                "restrictions": ["Legacy NPK means are NOT soil nutrient thresholds"],
            },
            "lifecycle": {
                "value": lc_dict,
                "evidence_type": "plantation_lifecycle_profile",
                "source_provenance": lc_dict.get("source_reference"),
                "geographic_granularity": "crop_catalog",
                "missingness_status": "available" if lc_dict else "missing",
                "compatibility_status": "lifecycle_aware_required" if lc_dict.get("classification") != "annual_or_biennial" else "annual",
                "restrictions": ["Distinguish establishment gestation from mature bearing maintenance"],
            },
            "production": prod_block,
            "climate": climate_block,
            "soil": soil_block,
            "water_and_irrigation": water_block,
            "economics_cost": cost_block,
            "economics_market": market_block,
        }

    def _get_production_block(
        self, crop_k: str, state_k: Optional[str], district_k: Optional[str], decision_date: Optional[str], season: Optional[str]
    ) -> dict[str, Any]:
        p_dist = _filter_as_of_date(_load_parquet(str(self.v3_root / "production/district_production_unified_v3.parquet")), decision_date)
        sub_d = p_dist[p_dist["canonical_crop_id"] == crop_k]
        if state_k:
            sub_d = sub_d[sub_d["state"].apply(_norm_key) == state_k]
        if district_k:
            d_match = sub_d[sub_d["district"].apply(_norm_key) == district_k]
            if not d_match.empty:
                sub_d = d_match
        if season and not sub_d.empty:
            s_m = sub_d[sub_d["season"].astype(str).str.lower().str.contains(season.lower(), regex=False)]
            if not s_m.empty:
                sub_d = s_m

        if not sub_d.empty and district_k:
            latest = sub_d.sort_values("agricultural_year_start").iloc[-1]
            return {
                "value": {
                    "observation_count": int(len(sub_d)),
                    "latest_year": latest["agricultural_year"],
                    "latest_area_ha": float(latest["area_hectares"]) if pd.notna(latest["area_hectares"]) else None,
                    "latest_production": float(latest["production_original"]) if pd.notna(latest["production_original"]) else None,
                    "latest_yield_per_ha": float(latest["yield_per_ha"]) if pd.notna(latest["yield_per_ha"]) else None,
                    "mean_yield_per_ha": float(sub_d["yield_per_ha"].mean()) if sub_d["yield_per_ha"].notna().any() else None,
                },
                "unit": latest.get("yield_unit"),
                "evidence_type": "historical_district_production",
                "source_provenance": latest.get("source_dataset"),
                "geographic_granularity": "district",
                "observation_period": f"{int(sub_d['agricultural_year_start'].min())}-{int(sub_d['agricultural_year_start'].max())}",
                "availability_date": str(latest.get("availability_date")),
                "freshness_status": _compute_freshness(latest.get("availability_date"), decision_date),
                "missingness_status": "available",
                "compatibility_status": f"form:{latest.get('product_form')}",
                "restrictions": [f"estimate_status={latest.get('estimate_status')}"],
            }

        # State fallback (never labeled as district)
        p_state = _filter_as_of_date(_load_parquet(str(self.v3_root / "production/state_production_unified_v3.parquet")), decision_date)
        sub_s = p_state[p_state["canonical_crop_id"] == crop_k]
        if state_k:
            sub_s = sub_s[sub_s["state"].apply(_norm_key) == state_k]
        if not sub_s.empty:
            latest = sub_s.sort_values("agricultural_year_start").iloc[-1]
            return {
                "value": {
                    "observation_count": int(len(sub_s)),
                    "latest_year": latest["agricultural_year"],
                    "latest_area_ha": float(latest["area_hectares"]) if pd.notna(latest["area_hectares"]) else None,
                    "latest_production": float(latest["production_original"]) if pd.notna(latest["production_original"]) else None,
                    "latest_yield_per_ha": float(latest["yield_per_ha"]) if pd.notna(latest["yield_per_ha"]) else None,
                },
                "unit": latest.get("yield_unit"),
                "evidence_type": "historical_state_production",
                "source_provenance": latest.get("source_dataset"),
                "geographic_granularity": "state",
                "observation_period": f"{int(sub_s['agricultural_year_start'].min())}-{int(sub_s['agricultural_year_start'].max())}",
                "availability_date": str(latest.get("availability_date")),
                "freshness_status": _compute_freshness(latest.get("availability_date"), decision_date),
                "missingness_status": "state_fallback_district_missing",
                "compatibility_status": f"form:{latest.get('product_form')}",
                "restrictions": ["State-level aggregate only; do not treat as district-level yield"],
            }

        return {
            "value": None, "unit": None, "evidence_type": "production", "source_provenance": None,
            "geographic_granularity": None, "observation_period": None, "availability_date": None,
            "freshness_status": "missing", "missingness_status": "missing",
            "compatibility_status": "unavailable", "restrictions": ["No matching district or state production"],
        }

    def _get_climate_block(self, state_k: Optional[str], district_k: Optional[str], decision_date: Optional[str]) -> dict[str, Any]:
        cl = _load_parquet(str(self.v2_root / "climate/district_climate_unified_2000_2025.parquet"))
        yr_col = "year" if "year" in cl.columns else ("agricultural_year" if "agricultural_year" in cl.columns else None)
        if yr_col:
            cl = _filter_year_as_of(cl, decision_date, yr_col)
        sub = cl
        if state_k and "state_key" in cl.columns:
            sub = sub[sub["state_key"] == state_k]
        if district_k and "district_key" in sub.columns:
            dm = sub[sub["district_key"] == district_k]
            if not dm.empty:
                sub = dm
        if sub.empty:
            return {"value": None, "evidence_type": "district_climate", "missingness_status": "missing", "restrictions": ["No climate match"]}
        return {
            "value": {"observation_count": int(len(sub)), "latest_year": int(sub[yr_col].max()) if yr_col else None},
            "unit": "mm / degC",
            "evidence_type": "imd_district_climate",
            "source_provenance": "IMD Gridded Archive (2000-2025)",
            "geographic_granularity": "district" if district_k else "state",
            "observation_period": f"{int(sub[yr_col].min())}-{int(sub[yr_col].max())}" if yr_col else "2000-2025",
            "availability_date": f"{int(sub[yr_col].max())}-12-31" if yr_col else "2025-12-31",
            "freshness_status": _compute_freshness(f"{int(sub[yr_col].max())}-12-31" if yr_col else "2025-12-31", decision_date),
            "missingness_status": "available",
            "compatibility_status": "compatible",
            "restrictions": ["District-level historical climate summary"],
        }

    def _get_soil_block(self, state_k: Optional[str], district_k: Optional[str], decision_date: Optional[str]) -> dict[str, Any]:
        sf = _filter_as_of_date(_load_parquet(str(self.v3_root / "soil/district_soil_v3.parquet")), decision_date)
        sub = sf
        if state_k:
            sub = sub[sub["state_key"] == state_k]
        if district_k:
            dm = sub[sub["district_key"] == district_k]
            if not dm.empty:
                sub = dm
        if sub.empty:
            return {"value": None, "evidence_type": "district_shc_soil", "missingness_status": "missing", "restrictions": ["No SHC district match"]}
        latest = sub.sort_values("year").iloc[-1]
        return {
            "value": {
                "year": str(latest["year"]),
                "nitrogen_high_prop": float(latest["nitrogen_high_prop"]) if pd.notna(latest["nitrogen_high_prop"]) else None,
                "phosphorus_high_prop": float(latest["phosphorus_high_prop"]) if pd.notna(latest["phosphorus_high_prop"]) else None,
                "potassium_high_prop": float(latest["potassium_high_prop"]) if pd.notna(latest["potassium_high_prop"]) else None,
                "soilph_neutral_prop": float(latest["soilph_neutral_prop"]) if pd.notna(latest["soilph_neutral_prop"]) else None,
                "awc_mm_per_m": None,
            },
            "unit": "category_proportion (0-1)",
            "evidence_type": "district_shc_category_proportions",
            "source_provenance": str(latest.get("source")),
            "geographic_granularity": "district",
            "observation_period": str(latest["year"]),
            "availability_date": str(latest.get("availability_date")),
            "freshness_status": _compute_freshness(latest.get("availability_date"), decision_date),
            "missingness_status": "shc_available_physical_awc_unknown",
            "compatibility_status": "compatible_district_prior",
            "restrictions": ["District SHC category proportions only; never treat as plot-level lab NPK"],
        }

    def _get_water_block(self, crop_k: str, state_k: Optional[str], district_k: Optional[str], decision_date: Optional[str]) -> dict[str, Any]:
        cwr = _load_parquet(str(self.v3_root / "water/crop_water_requirements_v3.parquet"))
        cwr_row = cwr[cwr["crop_id"] == crop_k]
        cwr_dict = cwr_row.iloc[0].to_dict() if not cwr_row.empty else {}

        gw_d = _load_parquet(str(self.v2_root / "water/groundwater_district_2025.parquet"))
        gw_match = gw_d
        gw_note = None
        if district_k and "district_key" in gw_d.columns:
            by_state_dist = gw_d[(gw_d["state_key"] == state_k) & (gw_d["district_key"] == district_k)] if state_k else gw_d.iloc[0:0]
            if not by_state_dist.empty:
                gw_match = by_state_dist
            else:
                # Fallback to unique district_key match when CGWB PDF extraction had empty/misaligned state_key
                by_dist = gw_d[gw_d["district_key"] == district_k]
                if len(by_dist) == 1:
                    gw_match = by_dist
                    gw_note = f"Matched CGWB 2025 by unique district_key ({district_k}); source state_key='{by_dist.iloc[0].get('state_key')}'"
                else:
                    gw_match = gw_d.iloc[0:0]
        else:
            gw_match = gw_d.iloc[0:0]
        gw_info = gw_match.iloc[0].to_dict() if not gw_match.empty else None
        if gw_info is not None and gw_note:
            gw_info["_geo_match_note"] = gw_note

        return {
            "value": {"crop_water_params": cwr_dict, "groundwater_2025": gw_info},
            "unit": "Kc (dimensionless), root_depth (m), GW (ham / stage)",
            "evidence_type": "fao56_crop_water_and_cgwb_groundwater",
            "source_provenance": f"{cwr_dict.get('source_name')} | CGWB 2025",
            "geographic_granularity": "district_and_crop_catalog" if gw_info else "crop_catalog",
            "observation_period": "2025",
            "availability_date": "2025-12-01",
            "freshness_status": _compute_freshness("2025-12-01", decision_date),
            "missingness_status": "available" if cwr_dict.get("kc_mid") is not None else "kc_unknown",
            "compatibility_status": "compatible",
            "restrictions": ["District groundwater & irrigation stats are not confirmed plot-level irrigation access"],
        }
