"""Research-only V3 Cultivation Cost Evidence Repository & Selection Interface."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import pandas as pd

DEFAULT_V3_COST_PATH = Path("data/processed_v3/economics/CULTIVATION_COST_EXPANDED_V3.parquet")


def _norm_key(val: Optional[str]) -> Optional[str]:
    if val is None:
        return None
    s = re.sub(r"[^a-z0-9]+", "_", str(val).strip().lower()).strip("_")
    return s or None


def _year_sort_key(yr: Any) -> int:
    if yr is None or (isinstance(yr, float) and pd.isna(yr)):
        return 0
    nums = re.findall(r"\d{4}", str(yr))
    return max((int(n) for n in nums), default=0)


@lru_cache(maxsize=4)
def load_v3_cost_repository(path: str | Path = DEFAULT_V3_COST_PATH) -> pd.DataFrame:
    """Load the unified V3 cultivation cost parquet repository."""
    return pd.read_parquet(path)


def _filter_as_of(df: pd.DataFrame, decision_date: Optional[str]) -> pd.DataFrame:
    if not decision_date:
        return df
    avail = df["availability_date"].astype(str).str[:10]
    mask = df["availability_date"].isna() | (avail <= str(decision_date)[:10])
    return df[mask]


def _pick_best_geo(
    df: pd.DataFrame,
    state_k: Optional[str],
    district_k: Optional[str],
    allow_national: bool = False,
) -> tuple[pd.DataFrame, Optional[str]]:
    if df.empty:
        return df, None
    if district_k and state_k:
        d_match = df[(df["state_key"] == state_k) & (df["district_key"] == district_k)]
        if not d_match.empty:
            return d_match, "district"
    if state_k:
        s_match = df[df["state_key"] == state_k]
        if not s_match.empty:
            # Prefer state-level summary over another district in the same state if available
            s_only = s_match[s_match["geographic_resolution"] == "state"]
            if not s_only.empty:
                return s_only, "state"
            return s_match, "state_subregion"
    if allow_national:
        n_match = df[df["geographic_resolution"] == "national"]
        if not n_match.empty:
            return n_match, "national"
    return df.iloc[0:0], None


def _pick_latest_summary(df: pd.DataFrame, required_concept: Optional[str] = None) -> Optional[dict[str, Any]]:
    if df.empty:
        return None
    sub = df[~df["standardized_cost_concept"].isin(["des_itemized_component", "kerala_itemized_component"])].copy()
    if sub.empty:
        sub = df.copy()
    if required_concept:
        rc_norm = _norm_key(required_concept)
        c_match = sub[
            (sub["standardized_cost_concept"] == rc_norm)
            | (sub["original_cost_concept"].str.lower() == required_concept.lower())
        ]
        if not c_match.empty:
            sub = c_match
    # Prefer All Sizes / Sample Mean over subgroup sizes
    all_sz = sub[sub["holding_size_class"].isin(["All Sizes", "Sample Mean"]) | sub["holding_size_class"].isna()]
    if not all_sz.empty:
        sub = all_sz
    sub["_yr_key"] = sub["agricultural_year"].apply(_year_sort_key)
    sub = sub.sort_values(by=["_yr_key", "evidence_id"], ascending=[False, True])
    row = sub.iloc[0]
    return {
        "evidence_id": row["evidence_id"],
        "original_cost_concept": row["original_cost_concept"],
        "standardized_cost_concept": row["standardized_cost_concept"],
        "agricultural_year": row["agricultural_year"],
        "crop_season": row["crop_season"],
        "original_value": float(row["original_value"]) if pd.notna(row["original_value"]) else None,
        "original_unit": row["original_unit"],
        "cost_inr_per_hectare": float(row["cost_inr_per_hectare"]) if pd.notna(row["cost_inr_per_hectare"]) else None,
        "cost_inr_per_acre": float(row["cost_inr_per_acre"]) if pd.notna(row["cost_inr_per_acre"]) else None,
        "cost_inr_per_output_unit": float(row["cost_inr_per_output_unit"]) if pd.notna(row["cost_inr_per_output_unit"]) else None,
        "production_purpose": row["production_purpose"],
        "lifecycle_stage": row["lifecycle_stage"],
        "geographic_resolution": row["geographic_resolution"],
        "state_key": row["state_key"],
        "district_key": row["district_key"],
        "source_document": row["source_document"],
        "availability_date": row["availability_date"],
        "limitations": row["limitations"],
    }


def get_crop_cost_evidence(
    crop_id: str,
    state: str,
    district: Optional[str] = None,
    decision_date: Optional[str] = None,
    season: Optional[str] = None,
    land_area_acres: float = 1.0,
    required_cost_concept: Optional[str] = None,
    production_lifecycle: Optional[str] = None,
    production_purpose: Optional[str] = None,
    data_path: str | Path = DEFAULT_V3_COST_PATH,
) -> dict[str, Any]:
    """Select the strongest evidence-gated cultivation cost profile without cross-state transfer."""
    df = load_v3_cost_repository(data_path)
    crop_k = str(crop_id).strip().lower()
    state_k = _norm_key(state)
    district_k = _norm_key(district)

    c_df = df[df["canonical_crop_id"] == crop_k]
    c_df = _filter_as_of(c_df, decision_date)

    if season:
        s_mask = c_df["crop_season"].isna() | (c_df["crop_season"].astype(str).str.lower().str.contains(season.strip().lower(), regex=False))
        c_df_season = c_df[s_mask]
        if not c_df_season.empty:
            c_df = c_df_season

    if production_purpose:
        p_df = c_df[c_df["production_purpose"].astype(str).str.lower() == production_purpose.strip().lower()]
        if not p_df.empty:
            c_df = p_df

    if production_lifecycle:
        l_df = c_df[c_df["lifecycle_stage"].astype(str).str.lower() == production_lifecycle.strip().lower()]
        if not l_df.empty:
            c_df = l_df

    exact_df = c_df[c_df["mapping_status"] == "exact"]
    cond_df = c_df[c_df["mapping_status"] != "exact"]

    # 1. Validated operational expenditure (strictly gated on operational_eligibility == True)
    op_df = exact_df[exact_df["operational_eligibility"] == True]  # noqa: E712
    op_geo, _ = _pick_best_geo(op_df, state_k, district_k, allow_national=False)
    validated_operational = _pick_latest_summary(op_geo, required_cost_concept)

    # 2. Historical observed expenditure (Govt first, then Academic; compatible INR/ha only)
    gov_obs = exact_df[
        (exact_df["evidence_type"] == "government_observed_cultivation_expenditure")
        & (exact_df["cost_inr_per_hectare"].notna())
    ]
    acad_obs = exact_df[
        (exact_df["evidence_type"] == "academic_observed_cultivation_expenditure")
        & (exact_df["cost_inr_per_hectare"].notna())
    ]
    obs_geo, obs_res = _pick_best_geo(gov_obs, state_k, district_k, allow_national=False)
    if obs_geo.empty:
        obs_geo, obs_res = _pick_best_geo(acad_obs, state_k, district_k, allow_national=False)
    historical_observed = _pick_latest_summary(obs_geo, required_cost_concept)
    if historical_observed and land_area_acres and historical_observed["cost_inr_per_acre"] is not None:
        historical_observed["estimated_total_inr_for_land_area"] = round(
            historical_observed["cost_inr_per_acre"] * float(land_area_acres), 2
        )

    # 3. Official projected expenditure (INR/ha)
    proj_df = exact_df[exact_df["evidence_type"] == "official_projected_cultivation_expenditure"]
    proj_geo, _ = _pick_best_geo(proj_df, state_k, district_k, allow_national=True)
    official_projected = _pick_latest_summary(proj_geo)

    # 4. Experimental reference estimate
    exp_df = exact_df[exact_df["evidence_type"] == "experimental_cultivation_cost"]
    exp_geo, _ = _pick_best_geo(exp_df, state_k, district_k, allow_national=False)
    experimental_ref = _pick_latest_summary(exp_geo)

    # 5. Extension planning budget
    ext_df = exact_df[exact_df["evidence_type"] == "agricultural_extension_budget"]
    ext_geo, _ = _pick_best_geo(ext_df, state_k, district_k, allow_national=False)
    extension_budget = _pick_latest_summary(ext_geo)

    # 6. Project establishment & annual maintenance budgets
    proj_inv = exact_df[exact_df["evidence_type"] == "project_investment_and_establishment_cost"]
    est_geo, _ = _pick_best_geo(proj_inv[proj_inv["lifecycle_stage"].astype(str).str.contains("estab", case=False, na=False)], state_k, district_k)
    if est_geo.empty:
        est_geo, _ = _pick_best_geo(proj_inv, state_k, district_k)
    project_establishment = _pick_latest_summary(est_geo)

    maint_df = exact_df[exact_df["lifecycle_stage"].astype(str).str.contains("bearing|maint", case=False, na=False)]
    maint_geo, _ = _pick_best_geo(maint_df, state_k, district_k)
    annual_maintenance = _pick_latest_summary(maint_geo)

    # 7. Agricultural financing norm (strictly isolated from operational expenditure)
    sof_df = exact_df[exact_df["evidence_type"] == "agricultural_financing_norm"]
    sof_geo, _ = _pick_best_geo(sof_df, state_k, district_k, allow_national=False)
    financing_norm = _pick_latest_summary(sof_geo)
    if financing_norm and land_area_acres and financing_norm["cost_inr_per_acre"] is not None:
        financing_norm["estimated_credit_limit_inr_for_land_area"] = round(
            financing_norm["cost_inr_per_acre"] * float(land_area_acres), 2
        )

    # 8. Cost of production per output unit & MSP reference (allow national fallback for PIB)
    cop_df = exact_df[exact_df["evidence_type"] == "cost_of_production_per_output_unit"]
    cop_geo, _ = _pick_best_geo(cop_df, state_k, district_k, allow_national=True)
    cop_ref = _pick_latest_summary(cop_geo)

    msp_df = exact_df[exact_df["evidence_type"] == "msp_reference"]
    msp_geo, _ = _pick_best_geo(msp_df, state_k, district_k, allow_national=True)
    msp_ref = _pick_latest_summary(msp_geo)

    # 9. Conditional group references (never treated as crop-specific observed expenditure)
    cond_geo, _ = _pick_best_geo(cond_df, state_k, district_k, allow_national=False)
    cond_ref = _pick_latest_summary(cond_geo)

    limitations = []
    if validated_operational is None:
        limitations.append("no_validated_2026_operational_cultivation_expenditure")
    if historical_observed is None:
        limitations.append("no_state_compatible_historical_inr_per_hectare_observed_expenditure")
    if financing_norm is not None:
        limitations.append("scale_of_finance_is_kcc_credit_norm_not_observed_farm_expenditure")
    if cond_ref is not None and historical_observed is None and financing_norm is None:
        limitations.append("only_conditional_combined_group_reference_available")

    missing = []
    for k, v in [
        ("validated_operational_expenditure_estimate", validated_operational),
        ("historical_observed_expenditure", historical_observed),
        ("official_projected_expenditure", official_projected),
        ("agricultural_financing_norm", financing_norm),
        ("cost_of_production_reference", cop_ref),
    ]:
        if v is None:
            missing.append(k)

    primary = historical_observed or experimental_ref or extension_budget or project_establishment or financing_norm or cop_ref
    return {
        "canonical_crop_id": crop_k,
        "state_key": state_k,
        "district_key": district_k,
        "decision_date": decision_date,
        "land_area_acres": float(land_area_acres),
        "validated_operational_expenditure_estimate": validated_operational,
        "historical_observed_expenditure": historical_observed,
        "official_projected_expenditure": official_projected,
        "experimental_reference_estimate": experimental_ref,
        "extension_planning_budget": extension_budget,
        "project_establishment_budget": project_establishment,
        "annual_maintenance_budget": annual_maintenance,
        "agricultural_financing_norm": financing_norm,
        "cost_of_production_reference": cop_ref,
        "msp_reference": msp_ref,
        "conditional_group_references": cond_ref,
        "evidence_source_and_date": (
            {"source_document": primary["source_document"], "availability_date": primary["availability_date"]}
            if primary else None
        ),
        "geographic_resolution": obs_res or (primary["geographic_resolution"] if primary else None),
        "confidence_limitations": limitations,
        "missing_evidence": missing,
    }
