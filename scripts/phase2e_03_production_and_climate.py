"""
Phase 2E Stages 3 & 4: Unified Production (1997-2022) & Unified Climate (2000-2025)
Outputs:
  - data/processed_v2/production/crop_production_unified.parquet
  - data/processed_v2/production/rejected_production_records.parquet
  - data/processed_v2/production/production_reconciliation.json
  - data/processed_v2/climate/district_climate_unified_2000_2025.parquet
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from phase2e_02_dimensions import PROD_CROP_TO_ID, slugify

ROOT = Path(__file__).resolve().parents[1]
PROD_DIR = ROOT / "data" / "processed_v2" / "production"
CLIM_DIR = ROOT / "data" / "processed_v2" / "climate"
PROD_DIR.mkdir(parents=True, exist_ok=True)
CLIM_DIR.mkdir(parents=True, exist_ok=True)


def infer_old_unit(crop_id: str | None) -> tuple[str, str]:
    if crop_id == "coconut":
        return "Nuts", "Nuts/Hectare"
    if crop_id in ("cottonlint", "jute"):
        return "Bales", "Bales/Hectare"
    return "Tonnes", "Tonne/Hectare"


def integrate_production() -> None:
    old = pd.read_csv(ROOT / "data" / "crop_production_history.csv")
    new = pd.read_csv(ROOT / "data" / "raw" / "phase2" / "production" / "desagri_apy_district_2016_2022.csv")

    # Standardize old (1997-2015)
    old_c_norm = old["Crop"].astype(str).str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
    old_cid = old_c_norm.map(PROD_CROP_TO_ID)
    old_units = old_cid.map(infer_old_unit)
    old_area = pd.to_numeric(old["Area"], errors="coerce")
    old_prod = pd.to_numeric(old["Production"], errors="coerce")
    old_yield = np.where((old_area > 0) & old_prod.notna(), np.round(old_prod / old_area, 4), np.nan)

    df_old = pd.DataFrame({
        "state_id": old["State_Name"].map(slugify),
        "district_id": old["District_Name"].map(slugify),
        "state_name": old["State_Name"].astype(str).str.strip(),
        "district_name": old["District_Name"].astype(str).str.strip(),
        "crop_id": old_cid,
        "original_crop_name": old["Crop"].astype(str).str.strip(),
        "agricultural_year_start": old["Crop_Year"].astype(int),
        "agricultural_year_end": old["Crop_Year"].astype(int) + 1,
        "original_year_label": old["Crop_Year"].astype(str),
        "season_key": old["Season"].map(slugify),
        "area_ha": old_area,
        "production_original": old_prod,
        "production_unit": [u[0] for u in old_units],
        "yield_per_ha": old_yield,
        "yield_unit": [u[1] for u in old_units],
        "source": "DES_Archive_1997_2015",
        "availability_date": (old["Crop_Year"].astype(int) + 2).astype(str) + "-06-01",
        "verification_status": "Verified_Legacy_Archive",
    })

    # Standardize new (2016-2022)
    new_c_norm = new["Crop"].astype(str).str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
    new_cid = new_c_norm.map(PROD_CROP_TO_ID)
    df_new = pd.DataFrame({
        "state_id": new["State"].map(slugify),
        "district_id": new["District"].map(slugify),
        "state_name": new["State"].astype(str).str.strip(),
        "district_name": new["District"].astype(str).str.strip(),
        "crop_id": new_cid,
        "original_crop_name": new["Crop"].astype(str).str.strip(),
        "agricultural_year_start": new["Crop_Year"].astype(int),
        "agricultural_year_end": new["Crop_Year"].astype(int) + 1,
        "original_year_label": new["Agricultural_Year"].astype(str).str.strip(),
        "season_key": new["Season"].map(slugify),
        "area_ha": pd.to_numeric(new["Area"], errors="coerce"),
        "production_original": pd.to_numeric(new["Production"], errors="coerce"),
        "production_unit": new["Production_Unit"].astype(str).str.strip(),
        "yield_per_ha": pd.to_numeric(new["Yield"], errors="coerce"),
        "yield_unit": new["Yield_Unit"].astype(str).str.strip(),
        "source": "DESAGRI_APY_2016_2022",
        "availability_date": (new["Crop_Year"].astype(int) + 2).astype(str) + "-06-01",
        "verification_status": "Verified_Official_DESAGRI",
    })

    comb = pd.concat([df_old, df_new], ignore_index=True)

    # Separate rejected/excluded rows: unmapped/aggregate crops OR area_ha <= 0
    is_unmapped = comb["crop_id"].isna()
    is_bad_area = comb["area_ha"].isna() | (comb["area_ha"] <= 0)
    is_rejected = is_unmapped | is_bad_area

    rej = comb[is_rejected].copy()
    rej["reject_reason"] = np.where(is_unmapped[is_rejected], "aggregate_or_non_catalog_crop", "zero_or_invalid_area")

    clean = comb[~is_rejected].copy()
    # Deduplicate if any exact duplicates
    exact_dups = int(clean.duplicated().sum())
    if exact_dups > 0:
        clean = clean.drop_duplicates()

    clean.to_parquet(PROD_DIR / "crop_production_unified.parquet", index=False)
    rej.to_parquet(PROD_DIR / "rejected_production_records.parquet", index=False)

    rec_stats = {
        "old_archive_rows": len(df_old),
        "new_desagri_rows": len(df_new),
        "total_input_rows": len(comb),
        "clean_unified_rows": len(clean),
        "rejected_rows": len(rej),
        "rejected_by_reason": rej["reject_reason"].value_counts().to_dict(),
        "exact_dups_removed": exact_dups,
        "missing_production_in_clean": int(clean["production_original"].isna().sum()),
        "zero_production_in_clean": int((clean["production_original"] == 0).sum()),
        "canonical_crops_covered": int(clean["crop_id"].nunique()),
        "years_covered": sorted(clean["agricultural_year_start"].unique().tolist()),
    }
    (PROD_DIR / "production_reconciliation.json").write_text(json.dumps(rec_stats, indent=2), encoding="utf-8")
    print("Production unified:", json.dumps(rec_stats, indent=2))


def integrate_climate() -> None:
    c_old = pd.read_parquet(ROOT / "data" / "processed" / "district_climate_features_weighted_2000_2024.parquet")
    c_new = pd.read_parquet(ROOT / "data" / "staging_phase2" / "climate" / "district_climate_extension_2025.parquet")

    # Align 2025 extension columns to unified schema alongside 2000-2024
    c_old_u = pd.DataFrame({
        "state_key": c_old["state_key"],
        "district_key": c_old["district_key"],
        "year": c_old["year"].astype(int),
        "annual_rainfall_mm": c_old["annual_rainfall_recomputed_mm"],
        "kharif_rainfall_mm": c_old["kharif_rainfall_mm_spatial_mean"],
        "kharif_rain_coverage": c_old["kharif_rain_coverage"],
        "rabi_rainfall_mm": c_old["rabi_rainfall_mm_spatial_mean"],
        "rabi_rain_coverage": c_old["rabi_rain_coverage"],
        "summer_rainfall_mm": c_old["summer_rainfall_mm_spatial_mean"],
        "summer_rain_coverage": c_old["summer_rain_coverage"],
        "post_monsoon_rainfall_mm": c_old["post_monsoon_rainfall_mm_spatial_mean"],
        "post_monsoon_rain_coverage": c_old["post_monsoon_rain_coverage"],
        "annual_tmin_c": c_old["annual_tmin_mean_c"],
        "annual_tmax_c": c_old["annual_tmax_mean_c"],
        "annual_tmean_c": c_old["annual_tmean_est_c"],
        "dry_days_spatial_mean": c_old["dry_days_spatial_mean"],
        "heavy_rain_days_spatial_mean": c_old["heavy_rainfall_days_spatial_mean"],
        "hot_days_tmax_ge_35c": c_old["hot_days_tmax_ge_35c"],
        "cold_nights_tmin_lt_10c": c_old["cold_nights_tmin_lt_10c"],
        "valid_day_fraction": c_old["valid_day_fraction"],
        "source": "IMD_2000_2024_Phase1",
        "availability_date": (c_old["year"].astype(int) + 1).astype(str) + "-03-01",
    })

    c_new_u = pd.DataFrame({
        "state_key": c_new["state_key"],
        "district_key": c_new["district_key"],
        "year": c_new["year"].astype(int),
        "annual_rainfall_mm": c_new["annual_rainfall_mm"],
        "kharif_rainfall_mm": c_new["kharif_rainfall_mm"],
        "kharif_rain_coverage": c_new["kharif_rain_coverage"],
        "rabi_rainfall_mm": c_new["rabi_rainfall_mm"],
        "rabi_rain_coverage": c_new["rabi_rain_coverage"],
        "summer_rainfall_mm": c_new["summer_rainfall_mm"],
        "summer_rain_coverage": c_new["summer_rain_coverage"],
        "post_monsoon_rainfall_mm": c_new["post_monsoon_rainfall_mm"],
        "post_monsoon_rain_coverage": c_new["post_monsoon_rain_coverage"],
        "annual_tmin_c": c_new["annual_tmin_c"],
        "annual_tmax_c": c_new["annual_tmax_c"],
        "annual_tmean_c": c_new["annual_tmean_c"],
        "dry_days_spatial_mean": c_new["dry_days_lt_2_5mm"],
        "heavy_rain_days_spatial_mean": c_new["heavy_rain_days_ge_64_5mm"],
        "hot_days_tmax_ge_35c": np.nan,
        "cold_nights_tmin_lt_10c": c_new["cold_nights_le_10c"],
        "valid_day_fraction": c_new["annual_rain_coverage"],
        "source": "IMD_2025_Phase2D",
        "availability_date": "2026-03-01",
    })

    c_all = pd.concat([c_old_u, c_new_u], ignore_index=True).sort_values(["state_key", "district_key", "year"])
    c_all.to_parquet(CLIM_DIR / "district_climate_unified_2000_2025.parquet", index=False)
    print(f"Climate unified: {c_all.shape}, years={c_all['year'].min()}..{c_all['year'].max()}, districts={c_all.groupby(['state_key','district_key']).ngroups}")


if __name__ == "__main__":
    integrate_production()
    integrate_climate()
