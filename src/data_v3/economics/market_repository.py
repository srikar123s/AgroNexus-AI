"""Research-only V3 Market Evidence Repository & Selection Interface."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import pandas as pd

DEFAULT_V3_MARKET_DIR = Path("data/processed_v3/economics/market")


def _norm_key(val: Optional[str]) -> Optional[str]:
    if val is None:
        return None
    s = re.sub(r"[^a-z0-9]+", "_", str(val).strip().lower()).strip("_")
    return s or None


@lru_cache(maxsize=16)
def _load_table(path_str: str) -> pd.DataFrame:
    return pd.read_parquet(path_str)


def _filter_as_of(df: pd.DataFrame, decision_date: Optional[str], date_col: str = "availability_date") -> pd.DataFrame:
    if not decision_date or df.empty or date_col not in df.columns:
        return df
    avail = df[date_col].astype(str).str[:10]
    return df[df[date_col].isna() | (avail <= str(decision_date)[:10])]


def _pick_geo(df: pd.DataFrame, state_k: Optional[str], district_k: Optional[str], allow_national: bool = False) -> tuple[pd.DataFrame, Optional[str]]:
    if df.empty:
        return df, None
    if district_k and state_k and "district_key" in df.columns:
        d = df[(df["state_key"] == state_k) & (df["district_key"] == district_k)]
        if not d.empty:
            return d, "district"
    if state_k and "state_key" in df.columns:
        s = df[df["state_key"] == state_k]
        if not s.empty:
            return s, "state"
    if allow_national and "state_key" in df.columns:
        n = df[df["state_key"] == "india"]
        if not n.empty:
            return n, "national"
    return df.iloc[0:0], None


def get_crop_market_evidence(
    crop_id: str,
    state: str,
    district: Optional[str] = None,
    decision_date: Optional[str] = None,
    season: Optional[str] = None,
    product_form: Optional[str] = None,
    market_dir: str | Path = DEFAULT_V3_MARKET_DIR,
) -> dict[str, Any]:
    """Select evidence-gated V3 market price, arrival, farm harvest, and MSP references."""
    mdir = Path(market_dir)
    crop_k = str(crop_id).strip().lower()
    state_k = _norm_key(state)
    district_k = _norm_key(district)

    # 1. Incremental daily wholesale prices (2026-04-22..2026-12-15)
    inc_df = _load_table(str(mdir / "daily_mandi_prices_incremental_2026.parquet"))
    inc_c = inc_df[(inc_df["canonical_crop_id"] == crop_k) & (inc_df["quality_status"] == "valid")]
    inc_c = _filter_as_of(inc_c, decision_date)
    if product_form:
        pf = inc_c[inc_c["product_form"] == product_form]
        if not pf.empty:
            inc_c = pf
    inc_geo, inc_level = _pick_geo(inc_c, state_k, district_k, allow_national=False)
    latest_wholesale = None
    if not inc_geo.empty:
        inc_geo = inc_geo.sort_values("observation_date", ascending=False)
        top_dt = inc_geo.iloc[0]["observation_date"]
        day_slice = inc_geo[inc_geo["observation_date"] == top_dt]
        latest_wholesale = {
            "observation_date": top_dt,
            "median_price_inr_per_quintal": float(day_slice["normalized_price"].median()),
            "observations_count": int(len(day_slice)),
            "geographic_resolution": inc_level,
            "source_document": str(day_slice.iloc[0]["source_document"]),
        }

    # 2. Historical monthly wholesale summary (V3)
    ms_df = _load_table(str(mdir / "monthly_median_mandi_prices_v3.parquet"))
    ms_c = ms_df[ms_df["crop_id"] == crop_k]
    if decision_date:
        dec_ym = int(str(decision_date)[:4]) * 100 + int(str(decision_date)[5:7])
        ms_c = ms_c[(ms_c["year"] * 100 + ms_c["month"]) <= dec_ym]
    ms_geo, ms_level = _pick_geo(ms_c, state_k, district_k, allow_national=False)
    hist_summary = None
    if not ms_geo.empty:
        # Exclude partial months from finalized summary unless only partial exists
        fin = ms_geo[ms_geo["is_partial_month"] == False]  # noqa: E712
        use_ms = fin if not fin.empty else ms_geo
        use_ms = use_ms.sort_values(["year", "month"], ascending=[False, False])
        r0 = use_ms.iloc[0]
        hist_summary = {
            "latest_year": int(r0["year"]),
            "latest_month": int(r0["month"]),
            "is_partial_month": bool(r0["is_partial_month"]),
            "median_price_inr_per_quintal": float(r0["median_price_inr_qtl"]),
            "total_monthly_records": int(len(use_ms)),
            "geographic_resolution": ms_level,
        }

    # 3. Specialized commodity prices (E4C)
    spec_df = _load_table(str(mdir / "specialized_commodity_prices_v3.parquet"))
    spec_c = _filter_as_of(spec_df[spec_df["canonical_crop_id"] == crop_k], decision_date)

    # 4. Farm harvest & farm-gate & declared producer prices (E4D)
    fhp_df = _load_table(str(mdir / "observed_farm_harvest_prices_v3.parquet"))
    fhp_c = _filter_as_of(fhp_df[fhp_df["canonical_crop_id"] == crop_k], decision_date)
    fhp_geo, _ = _pick_geo(fhp_c, state_k, district_k, allow_national=False)
    fhp_ref = None
    if not fhp_geo.empty:
        r0 = fhp_geo.sort_values("agricultural_year", ascending=False).iloc[0]
        fhp_ref = {
            "agricultural_year": r0["agricultural_year"],
            "harvest_season": r0["harvest_season"],
            "price": float(r0["original_price"]),
            "unit": r0["original_unit"],
            "source_document": r0["source_document"],
        }

    fgp_df = _load_table(str(mdir / "observed_farm_gate_prices_v3.parquet"))
    fgp_c = _filter_as_of(fgp_df[fgp_df["canonical_crop_id"] == crop_k], decision_date)
    fgp_geo, _ = _pick_geo(fgp_c, state_k, district_k, allow_national=False)
    fgp_ref = None
    if not fgp_geo.empty:
        r0 = fgp_geo.sort_values("observation_date", ascending=False).iloc[0] if "observation_date" in fgp_geo.columns else fgp_geo.iloc[-1]
        fgp_ref = {
            "product_form": r0["product_form"],
            "agricultural_year": r0["agricultural_year"],
            "harvest_season": r0["harvest_season"],
            "original_price": float(r0["original_price"]),
            "original_unit": r0["original_unit"],
            "normalized_price": float(r0["normalized_price"]),
            "normalized_unit": r0["normalized_unit"],
            "source_document": r0["source_document"],
        }

    dpr_df = _load_table(str(mdir / "declared_producer_price_references_v3.parquet"))
    dpr_c = _filter_as_of(dpr_df[dpr_df["canonical_crop_id"] == crop_k], decision_date)
    dpr_ref = None
    if not dpr_c.empty:
        r0 = dpr_c.sort_values("availability_date", ascending=False).iloc[0]
        dpr_ref = {
            "price_type": r0["price_type"],
            "district_key": r0["district_key"],
            "price": float(r0["original_price"]),
            "unit": r0["original_unit"],
            "availability_date": r0["availability_date"],
            "source_document": r0["source_document"],
        }

    # 5. MSP Reference
    msp_df = _load_table(str(mdir / "msp_references_v3.parquet"))
    msp_c = _filter_as_of(msp_df[msp_df["canonical_crop_id"] == crop_k], decision_date)
    msp_ref = None
    if not msp_c.empty:
        r0 = msp_c.iloc[-1]
        msp_ref = {
            "marketing_season": r0["agricultural_year"],
            "msp_inr_per_quintal": float(r0["original_price"]),
            "source_document": r0["source_document"],
        }

    # 6. Historical Market Arrivals (national tonnes)
    arr_df = _load_table(str(mdir / "market_arrival_quantities_v3.parquet"))
    arr_c = _filter_as_of(arr_df[(arr_df["canonical_crop_id"] == crop_k) & (arr_df["quality_status"] == "valid")], decision_date)
    arr_info = None
    if not arr_c.empty:
        arr_info = {
            "geographic_resolution": "national",
            "observations_count": int(len(arr_c)),
            "earliest_date": str(arr_c["observation_date"].min()),
            "latest_date": str(arr_c["observation_date"].max()),
            "unit": "tonnes",
        }

    missing = []
    if latest_wholesale is None: missing.append("latest_compatible_wholesale_price")
    if hist_summary is None: missing.append("historical_wholesale_price_summary")
    if fhp_ref is None: missing.append("farm_harvest_price_reference")
    if arr_info is None: missing.append("historical_market_arrivals")

    limitations = []
    if crop_k in ("coconut", "tea"):
        limitations.append("conditional_product_form_or_unit_compatibility")
    if latest_wholesale is None and hist_summary is not None:
        limitations.append("no_recent_2026_wholesale_observation_do_not_substitute_historical")

    return {
        "canonical_crop_id": crop_k,
        "state_key": state_k,
        "district_key": district_k,
        "decision_date": decision_date,
        "latest_compatible_wholesale_price": latest_wholesale,
        "historical_wholesale_price_summary": hist_summary,
        "historical_price_series_support": not ms_geo.empty or not spec_c.empty,
        "farm_harvest_price_reference": fhp_ref,
        "farm_gate_price_reference": fgp_ref,
        "declared_producer_price": dpr_ref,
        "msp_reference": msp_ref,
        "historical_market_arrivals": arr_info,
        "market_price_freshness": latest_wholesale["observation_date"] if latest_wholesale else (f"{hist_summary['latest_year']}-{hist_summary['latest_month']:02d}" if hist_summary else None),
        "arrival_freshness": arr_info["latest_date"] if arr_info else None,
        "geographic_fallback_level": inc_level or ms_level or ("national" if arr_info or msp_ref else None),
        "product_form_compatibility": "conditional" if crop_k in ("coconut", "tea") else "compatible_raw_or_primary",
        "financial_compatibility": "conditional_nut_unit_verified_in_kerala" if crop_k == "coconut" else ("declared_blf_reference_only" if crop_k == "tea" else "compatible_quintal"),
        "existing_model_forecast_availability": not ms_c.empty,
        "potential_retraining_eligibility": not ms_c.empty or not spec_c.empty,
        "source_provenance": latest_wholesale["source_document"] if latest_wholesale else (fhp_ref["source_document"] if fhp_ref else None),
        "missing_evidence": missing,
        "limitations": limitations,
    }
