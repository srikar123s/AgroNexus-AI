"""
Phase 2E Stages 5 & 6: Economic, Soil, Irrigation, Groundwater & FAO-56 Integration
Uses Polars lazy evaluation + column projection for memory-efficient 30.79M-row market aggregation.

Outputs under data/processed_v2/:
  - economics/cultivation_costs.parquet
  - economics/market_prices_monthly_summary.parquet
  - economics/market_prices_seasonal_summary.parquet
  - water/irrigation_source_district.parquet
  - water/irrigation_crop_district.parquet
  - water/groundwater_district_2025.parquet
  - water/groundwater_state_2025.parquet
  - water/crop_water_requirements.parquet
  - soil/district_soil_features.parquet
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
ECON_DIR = ROOT / "data" / "processed_v2" / "economics"
WATER_DIR = ROOT / "data" / "processed_v2" / "water"
SOIL_DIR = ROOT / "data" / "processed_v2" / "soil"
for d in (ECON_DIR, WATER_DIR, SOIL_DIR):
    d.mkdir(parents=True, exist_ok=True)


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).strip().lower()).strip("_")


def integrate_costs() -> None:
    df = pd.read_csv(ROOT / "data" / "staging_phase2" / "cultivation_cost_standardized.csv")
    df["availability_date"] = df["publication_date"].astype(str) + "-01"
    df.to_parquet(ECON_DIR / "cultivation_costs.parquet", index=False)
    print(f"cultivation_costs.parquet: {len(df):,} rows")


def integrate_market_views() -> None:
    mkt_glob = str(ROOT / "data" / "staging_phase2" / "market_prices" / "year=*" / "data.parquet")
    lf = pl.scan_parquet(mkt_glob)

    # Only verified non-ambiguous INR/Quintal prices enter financial research summaries
    lf_fin = (
        lf.filter(
            (pl.col("verification_status") == "Verified_AGMARKNET_GODL")
            & pl.col("modal_price_inr_per_quintal").is_not_null()
        )
        .with_columns([
            pl.col("observation_date").str.slice(0, 4).cast(pl.Int32).alias("year"),
            pl.col("observation_date").str.slice(5, 2).cast(pl.Int32).alias("month"),
        ])
        .with_columns([
            pl.when(pl.col("month").is_in([6, 7, 8, 9])).then(pl.lit("kharif"))
            .when(pl.col("month").is_in([10, 11, 12, 1, 2, 3])).then(pl.lit("rabi"))
            .otherwise(pl.lit("summer"))
            .alias("season_key")
        ])
    )

    monthly = (
        lf_fin.group_by(["state_key", "district_key", "crop_id", "year", "month"])
        .agg([
            pl.len().alias("obs_count"),
            pl.col("market_id").n_unique().alias("markets_reporting"),
            pl.col("modal_price_inr_per_quintal").median().alias("median_price_inr_qtl"),
            pl.col("modal_price_inr_per_quintal").mean().alias("simple_mean_price_inr_qtl"),
            pl.col("modal_price_inr_per_quintal").quantile(0.10).alias("p10_price_inr_qtl"),
            pl.col("modal_price_inr_per_quintal").quantile(0.90).alias("p90_price_inr_qtl"),
        ])
        .collect(engine="streaming")
    )
    monthly.write_parquet(ECON_DIR / "market_prices_monthly_summary.parquet")
    print(f"market_prices_monthly_summary.parquet: {len(monthly):,} rows")

    seasonal = (
        lf_fin.group_by(["state_key", "crop_id", "year", "season_key"])
        .agg([
            pl.len().alias("obs_count"),
            pl.col("district_key").n_unique().alias("districts_reporting"),
            pl.col("market_id").n_unique().alias("markets_reporting"),
            pl.col("modal_price_inr_per_quintal").median().alias("median_price_inr_qtl"),
            pl.col("modal_price_inr_per_quintal").quantile(0.25).alias("p25_price_inr_qtl"),
            pl.col("modal_price_inr_per_quintal").quantile(0.75).alias("p75_price_inr_qtl"),
        ])
        .collect(engine="streaming")
    )
    seasonal.write_parquet(ECON_DIR / "market_prices_seasonal_summary.parquet")
    print(f"market_prices_seasonal_summary.parquet: {len(seasonal):,} rows")


def integrate_water_and_soil() -> None:
    # Irrigation
    irr_s = pd.read_parquet(ROOT / "data" / "staging_phase2" / "irrigation" / "irrigation_source_district_2016_2025.parquet")
    irr_s["is_provisional"] = irr_s["agricultural_year"] == "2025-26"
    irr_s["availability_date"] = irr_s["agricultural_year"].str.slice(0, 4).astype(int).add(2).astype(str) + "-06-01"
    irr_s.to_parquet(WATER_DIR / "irrigation_source_district.parquet", index=False)

    irr_c = pd.read_parquet(ROOT / "data" / "staging_phase2" / "irrigation" / "irrigation_crop_district_2016_2025.parquet")
    irr_c["is_provisional"] = irr_c["agricultural_year"] == "2025-26"
    irr_c["availability_date"] = irr_c["agricultural_year"].str.slice(0, 4).astype(int).add(2).astype(str) + "-06-01"
    irr_c.to_parquet(WATER_DIR / "irrigation_crop_district.parquet", index=False)

    # Groundwater
    gw_d = pd.read_parquet(ROOT / "data" / "staging_phase2" / "groundwater" / "cgwb_district_groundwater_2025.parquet")
    gw_d["availability_date"] = "2025-10-01"
    gw_d.to_parquet(WATER_DIR / "groundwater_district_2025.parquet", index=False)

    gw_s = pd.read_csv(ROOT / "data" / "staging_phase2" / "groundwater" / "cgwb_state_groundwater_2025.csv")
    gw_s["availability_date"] = "2025-10-01"
    gw_s.to_parquet(WATER_DIR / "groundwater_state_2025.parquet", index=False)

    # FAO-56
    fao = pd.read_csv(ROOT / "data" / "staging_phase2" / "crop_water_requirements.csv")
    fao.to_parquet(WATER_DIR / "crop_water_requirements.parquet", index=False)

    # Soil Health Card
    shc = pd.read_csv(ROOT / "data" / "processed" / "district_soil_features.csv")
    shc["state_key"] = shc["state_name"].map(slugify)
    shc["district_key"] = shc["district_name"].map(slugify)
    shc["source"] = "Soil_Health_Card_District_Summary"
    shc["availability_date"] = shc["year"].astype(str).str.slice(0, 4).astype(int).add(1).astype(str) + "-06-01"
    shc.to_parquet(SOIL_DIR / "district_soil_features.parquet", index=False)
    print(f"Water & Soil integrated: irr_src={len(irr_s):,}, irr_crop={len(irr_c):,}, gw_dist={len(gw_d):,}, fao={len(fao):,}, shc={len(shc):,}")


if __name__ == "__main__":
    integrate_costs()
    integrate_market_views()
    integrate_water_and_soil()
