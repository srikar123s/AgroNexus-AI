"""
Phase 2E Stage 8: Build Unified Crop, State-Crop, and District-Crop Coverage Matrices
and Future Model Feature Registry.

Outputs:
  - UNIFIED_CROP_EVIDENCE_COVERAGE_MATRIX.csv
  - STATE_CROP_EVIDENCE_COVERAGE.parquet
  - DISTRICT_CROP_EVIDENCE_COVERAGE.parquet
  - FUTURE_MODEL_FEATURE_REGISTRY.csv
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "data" / "processed_v2"


def main() -> None:
    crops = pd.read_parquet(V2 / "dimensions" / "dim_crops.parquet")
    prod = pd.read_parquet(V2 / "production" / "crop_production_unified.parquet", columns=["state_id", "district_id", "crop_id", "agricultural_year_start", "production_unit"])
    clim = pd.read_parquet(V2 / "climate" / "district_climate_unified_2000_2025.parquet", columns=["state_key", "district_key"]).drop_duplicates()
    soil = pd.read_parquet(V2 / "soil" / "district_soil_features.parquet", columns=["state_key", "district_key"]).drop_duplicates()
    cost = pd.read_parquet(V2 / "economics" / "cultivation_costs.parquet", columns=["state_key", "crop_id", "agricultural_year"]).dropna(subset=["crop_id"]).drop_duplicates()
    mkt_m = pd.read_parquet(V2 / "economics" / "market_prices_monthly_summary.parquet", columns=["state_key", "district_key", "crop_id", "year", "month"]).drop_duplicates()
    mkt_mat = pd.read_csv(ROOT / "MARKET_PRICE_COVERAGE_MATRIX.csv").set_index("Crop ID")
    irr_c = pd.read_parquet(V2 / "water" / "irrigation_crop_district.parquet", columns=["state_key", "district_key", "crop_id"]).drop_duplicates()
    irr_s = pd.read_parquet(V2 / "water" / "irrigation_source_district.parquet", columns=["state_key", "district_key"]).drop_duplicates()
    gw = pd.read_parquet(V2 / "water" / "groundwater_district_2025.parquet", columns=["state_key", "district_key"]).drop_duplicates()
    fao = pd.read_parquet(V2 / "water" / "crop_water_requirements.parquet").set_index("crop_id")

    # 1. 74-Crop Unified Coverage Matrix
    prod_g = prod.groupby("crop_id").agg(
        prod_rows=("agricultural_year_start", "size"),
        max_prod_yr=("agricultural_year_start", "max"),
        prod_units=("production_unit", lambda s: "; ".join(sorted(s.unique()))),
    )
    cost_g = cost.groupby("crop_id").agg(
        cost_states=("state_key", "nunique"),
        max_cost_yr=("agricultural_year", "max"),
    )
    irr_g = irr_c.groupby("crop_id")["district_key"].nunique()

    clim_pairs = set(zip(clim["state_key"], clim["district_key"]))
    soil_pairs = set(zip(soil["state_key"], soil["district_key"]))
    irr_s_pairs = set(zip(irr_s["state_key"], irr_s["district_key"]))
    gw_pairs = set(zip(gw["state_key"], gw["district_key"]))

    rows = []
    for _, cr in crops.iterrows():
        cid = cr["crop_id"]
        cname = cr["canonical_crop_name"]
        has_prod = cid in prod_g.index
        has_cost = cid in cost_g.index
        mr = mkt_mat.loc[cid] if cid in mkt_mat.index else None
        has_mkt = mr is not None and mr["Market Price Available"] == "Yes"
        has_fao = cid in fao.index
        has_kc = bool(has_fao and pd.notna(fao.loc[cid, "kc_mid"]))
        has_stage = bool(has_fao and pd.notna(fao.loc[cid, "l_ini_days"]))
        has_root = bool(has_fao and pd.notna(fao.loc[cid, "max_root_depth_m"]))
        has_irr_c = cid in irr_g.index

        fin_ready = str(mr["Financial Readiness"]) if mr is not None else "Unavailable"
        phys_ready = "Ready" if (has_prod and int(prod_g.loc[cid, "prod_rows"]) >= 100) else ("Limited" if has_prod else "Unavailable")
        water_ready = "Ready" if (has_kc and has_stage and has_root) else ("Partial (Kc only)" if has_kc else "Regional_Only")

        lims = []
        if not has_cost:
            lims.append("No DES cultivation cost")
        if not has_fao:
            lims.append("No FAO-56 water parameters")
        if cid in ("rice", "cottonlint", "jute", "coconut"):
            lims.append(f"Unit/form conversion required ({cr['production_unit']})")

        rows.append({
            "Crop ID": cid,
            "Crop Name": cname,
            "Production History Available": "Yes" if has_prod else "No",
            "Verified Physical Yield Units": prod_g.loc[cid, "prod_units"] if has_prod else "",
            "Latest Production Year": int(prod_g.loc[cid, "max_prod_yr"]) if has_prod else "",
            "Climate Coverage": f"{len(clim_pairs)} districts (2000-2025)",
            "Soil Evidence Coverage": f"{len(soil_pairs)} district entries (SHC)",
            "Cultivation Cost Available": "Yes" if has_cost else "No",
            "Cost Geographic Resolution": f"State ({int(cost_g.loc[cid, 'cost_states'])} states)" if has_cost else "None",
            "Latest Cost Year": cost_g.loc[cid, "max_cost_yr"] if has_cost else "",
            "Market Price Available": "Yes" if has_mkt else "No",
            "Verified Market Mapping": "Conditional/Ambiguous" if cid in ("rice", "cottonlint", "jute", "coconut", "ginger", "turmeric", "cashewnut", "coffee", "tea") else "Verified Direct",
            "Historical Market Coverage": f"{int(mr['Number of Observations']):,} obs ({int(mr['States Covered'])} states)" if has_mkt else "None",
            "Latest Market Date": mr["Latest Date"] if has_mkt else "",
            "Crop-Specific Irrigation Available": f"Yes ({int(irr_g.loc[cid])} districts)" if has_irr_c else "No",
            "Regional Irrigation Available": f"Yes ({len(irr_s_pairs)} districts)",
            "Groundwater Coverage": f"Yes ({len(gw_pairs)} districts, CGWB 2025)",
            "Crop Coefficient Available": "Yes" if has_kc else "No",
            "Growth-Stage Parameter Available": "Yes" if has_stage else "No",
            "Root-Depth Available": "Yes" if has_root else "No",
            "Physical Yield Training Readiness": phys_ready,
            "Financial Research Readiness": fin_ready,
            "Water Intelligence Readiness": water_ready,
            "Limitations": "; ".join(lims) if lims else "Standard regional granularity caveats",
        })

    ucm = pd.DataFrame(rows)
    ucm.to_csv(ROOT / "UNIFIED_CROP_EVIDENCE_COVERAGE_MATRIX.csv", index=False)

    # 2. State x Crop Evidence Coverage Parquet
    sc_prod = prod[["state_id", "crop_id"]].drop_duplicates().assign(has_production=True)
    sc_cost = cost[["state_key", "crop_id"]].rename(columns={"state_key": "state_id"}).drop_duplicates().assign(has_cost=True)
    sc_mkt = mkt_m[["state_key", "crop_id"]].rename(columns={"state_key": "state_id"}).drop_duplicates().assign(has_market_price=True)
    sc_irr = irr_c[["state_key", "crop_id"]].rename(columns={"state_key": "state_id"}).drop_duplicates().assign(has_crop_irrigation=True)

    sc = sc_prod.merge(sc_cost, on=["state_id", "crop_id"], how="outer") \
                .merge(sc_mkt, on=["state_id", "crop_id"], how="outer") \
                .merge(sc_irr, on=["state_id", "crop_id"], how="outer") \
                .fillna(False)
    sc["financial_triad_ready"] = sc["has_production"] & sc["has_cost"] & sc["has_market_price"]
    sc.to_parquet(ROOT / "STATE_CROP_EVIDENCE_COVERAGE.parquet", index=False)

    # 3. District x Crop Evidence Coverage Parquet
    dc_prod = prod[["state_id", "district_id", "crop_id"]].drop_duplicates().assign(has_production=True)
    dc_mkt = mkt_m[["state_key", "district_key", "crop_id"]].rename(columns={"state_key": "state_id", "district_key": "district_id"}).drop_duplicates().assign(has_market_price=True)
    dc_irr = irr_c[["state_key", "district_key", "crop_id"]].rename(columns={"state_key": "state_id", "district_key": "district_id"}).drop_duplicates().assign(has_crop_irrigation=True)

    dc = dc_prod.merge(dc_mkt, on=["state_id", "district_id", "crop_id"], how="outer") \
                .merge(dc_irr, on=["state_id", "district_id", "crop_id"], how="outer") \
                .fillna(False)
    dc["has_climate"] = [((r.state_id, r.district_id) in clim_pairs) for r in dc.itertuples()]
    dc["has_soil"] = [((r.state_id, r.district_id) in soil_pairs) for r in dc.itertuples()]
    dc["has_groundwater"] = [((r.state_id, r.district_id) in gw_pairs) for r in dc.itertuples()]
    dc.to_parquet(ROOT / "DISTRICT_CROP_EVIDENCE_COVERAGE.parquet", index=False)

    print(f"UNIFIED_CROP_EVIDENCE_COVERAGE_MATRIX.csv: {len(ucm)} crops")
    print(f"STATE_CROP_EVIDENCE_COVERAGE.parquet: {len(sc):,} state-crops | financial_triad_ready={int(sc['financial_triad_ready'].sum())}")
    print(f"DISTRICT_CROP_EVIDENCE_COVERAGE.parquet: {len(dc):,} district-crops")

    # 4. Future Model Feature Registry (Task 13)
    features = [
        ("kharif_rainfall_mm", "Suitability / Yield", "IMD Climate Unified", "float64", "mm", "Sum of daily spatial-mean rainfall Jun 1-Sep 30", "District", "Seasonal (Annual)", "Null if <75% day coverage", "t (Oct 1)", "Water supply for Kharif crops", "High if future year used; safe when restricted to <= t"),
        ("rabi_rainfall_mm", "Suitability / Yield", "IMD Climate Unified", "float64", "mm", "Sum of daily rainfall Oct 1 (t-1) to Mar 31 (t)", "District", "Seasonal (Cross-Year)", "Null if <75% day coverage", "t (Apr 1)", "Water supply for Rabi crops", "Leakage if Jan-Mar(t+1) used for year t"),
        ("hot_days_tmax_ge_35c", "Yield / Climate Risk", "IMD Climate Unified", "float64", "days", "Count of days with Tmax >= 35 deg C", "District", "Annual/Seasonal", "Null if temp missing", "t+1 Mar", "Heat stress yield penalty", "High if realized post-sowing heat used as decision feature"),
        ("soil_n_high_prop", "Suitability / Productivity", "SHC District Summary", "float64", "proportion", "Nitrogen High count / total samples", "District", "SHC Cycle", "Explicit null", "SHC availability_date", "Regional soil fertility context", "Temporal leakage if 2024 SHC used for 2005 replay"),
        ("crop_yield_lag1_t_ha", "Physical Yield", "Unified Production", "float64", "unit/ha", "Prior year district-crop-season yield_per_ha", "District x Crop x Season", "Annual", "Fallback to 3-yr state median", "t-1 (2 yr pub lag)", "Autoregressive productivity baseline", "Leakage if current year yield included"),
        ("cost_a2_fl_inr_ha", "Cultivation Cost", "DES Cultivation Costs", "float64", "INR/Hectare", "Paid-out + family labour cost (A2+FL)", "State x Crop", "Annual (2020-22)", "Unavailable flag for 50 crops", "publication_date", "Farmer out-of-pocket + FL cost baseline", "Temporal drift if 2021-22 treated as 2026 cost"),
        ("harvest_month_median_price_inr_qtl", "Market Price Forecast", "AGMARKNET Monthly Summary", "float64", "INR/Quintal", "3-yr trailing median modal price in harvest month", "District/State x Crop", "Monthly", "State fallback; null for Coconut", "sowing_date", "Expected harvest-window price", "High leakage if realized harvest price used at sowing"),
        ("market_price_mom_volatility_pct", "Market Price Forecast", "AGMARKNET Monthly Summary", "float64", "%", "Std dev of monthly log price returns", "Crop x State", "Trailing 36M", "Null if <12 months", "sowing_date", "Price risk / uncertainty width", "Safe if computed strictly <= sowing_date"),
        ("net_irrigated_share", "Irrigation / Water Risk", "DES LUS Irrigation", "float64", "ratio", "net_irrigated_area / net_sown_area (when compatible)", "District", "Annual (2016-25)", "Null if Net Sown Area missing", "t+2 Jun", "Regional irrigation prevalence", "Do not conflate with plot-level irrigation"),
        ("gw_stage_of_extraction_pct", "Irrigation / Water Risk", "CGWB GWRA 2025", "float64", "%", "total_annual_extraction / annual_extractable_resource * 100", "District", "2025 Snapshot", "Null for unassessed districts", "2025-10-01", "Regional groundwater depletion risk", "Temporal leakage if 2025 GW used in <2025 backtests"),
        ("fao56_kc_mid", "Crop Water Demand", "FAO-56 Reference", "float64", "dimensionless", "Mid-season crop coefficient Kc_mid", "Crop (Global)", "Static Reference", "Null for 25 unsupported crops", "1998-01-01", "Peak crop water demand multiplier (ETc = Kc*ET0)", "Low leakage; climatic adjustment needed for arid zones"),
    ]
    fdf = pd.DataFrame(features, columns=[
        "feature_name", "model_domain", "source", "dtype", "unit", "formula",
        "geo_resolution", "temporal_resolution", "missing_handling",
        "availability_cutoff", "target_relationship", "leakage_risk",
    ])
    fdf.to_csv(ROOT / "FUTURE_MODEL_FEATURE_REGISTRY.csv", index=False)
    print(f"FUTURE_MODEL_FEATURE_REGISTRY.csv: {len(fdf)} documented research features")


if __name__ == "__main__":
    main()
