
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"

CATALOG_FILE = DATA / "agronexus_ecocrop_final_82_crops_with_npk1.csv.xlsx"
HISTORY_FILE = PROCESSED / "crop_climate_integrated_2000_2015.parquet"

OUTPUT_FILE = PROCESSED / "crop_yield_modeling_candidates.parquet"
AUDIT_FILE = PROCESSED / "crop_yield_validation_audit.csv"
SUMMARY_FILE = PROCESSED / "crop_yield_validation_summary.json"


def normalize(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def main():
    for file in [CATALOG_FILE, HISTORY_FILE]:
        if not file.exists():
            raise FileNotFoundError(f"Required file not found: {file}")

    catalog = pd.read_excel(CATALOG_FILE)
    history = pd.read_parquet(HISTORY_FILE)

    required_catalog = {"target_crop"}
    required_history = {
        "Crop", "Area", "Production", "Crop_Year",
        "State_Name", "District_Name", "Season",
        "climate_match", "rainfall_available",
    }

    if not required_catalog.issubset(catalog.columns):
        raise ValueError("Catalog is missing target_crop.")

    if not required_history.issubset(history.columns):
        missing = sorted(required_history - set(history.columns))
        raise ValueError(f"Historical dataset is missing: {missing}")

    catalog_names = set(catalog["target_crop"].dropna().map(normalize))
    history = history.copy()
    history["_crop_key"] = history["Crop"].map(normalize)

    # Retain only historical records matching the 79-crop catalog.
    data = history[history["_crop_key"].isin(catalog_names)].copy()

    data["Area"] = pd.to_numeric(data["Area"], errors="coerce")
    data["Production"] = pd.to_numeric(
        data["Production"], errors="coerce"
    )

    data["yield_tonnes_per_ha"] = np.where(
        (data["Area"] > 0) & (data["Production"] > 0),
        data["Production"] / data["Area"],
        np.nan,
    )

    data["yield_status"] = np.select(
        [
            data["Area"].isna(),
            data["Area"] <= 0,
            data["Production"].isna(),
            data["Production"] < 0,
            data["Production"] == 0,
        ],
        [
            "MISSING_AREA",
            "INVALID_AREA",
            "MISSING_PRODUCTION",
            "NEGATIVE_PRODUCTION",
            "ZERO_PRODUCTION",
        ],
        default="VALID_POSITIVE_YIELD",
    )

    # Flag extreme values for review; do not automatically delete them.
    data["yield_outlier_flag"] = False

    valid_mask = (
        data["yield_status"].eq("VALID_POSITIVE_YIELD")
        & data["yield_tonnes_per_ha"].notna()
        & np.isfinite(data["yield_tonnes_per_ha"])
    )

    valid = data.loc[valid_mask]
    upper_limits = valid.groupby("_crop_key")[
        "yield_tonnes_per_ha"
    ].quantile(0.99)

    data.loc[valid_mask, "yield_outlier_flag"] = (
        data.loc[valid_mask, "yield_tonnes_per_ha"]
        > data.loc[valid_mask, "_crop_key"].map(upper_limits)
    )

    # Per-crop audit.
    audit = (
        data.groupby(["_crop_key", "Crop"], dropna=False)
        .agg(
            records=("Crop", "size"),
            valid_positive_yield=("yield_tonnes_per_ha", "count"),
            missing_production=(
                "Production", lambda s: int(s.isna().sum())
            ),
            zero_production=(
                "Production", lambda s: int((s == 0).sum())
            ),
            invalid_area=("Area", lambda s: int((s <= 0).sum())),
            districts=("District_Name", "nunique"),
            states=("State_Name", "nunique"),
            years=("Crop_Year", "nunique"),
            seasons=("Season", "nunique"),
            flagged_yield_outliers=("yield_outlier_flag", "sum"),
        )
        .reset_index(drop=True)
        .rename(columns={"Crop": "historical_crop"})
        .sort_values("valid_positive_yield")
    )

    # Save only usable positive-yield observations for later modelling.
    # Outliers remain present and explicitly flagged for review.
    candidates = data.loc[valid_mask].drop(columns=["_crop_key"])
    candidates.to_parquet(OUTPUT_FILE, index=False)
    audit.to_csv(AUDIT_FILE, index=False)

    summary = {
        "catalog_crops": int(catalog["target_crop"].nunique()),
        "historical_rows_matching_catalog": int(len(data)),
        "valid_positive_yield_rows": int(valid_mask.sum()),
        "missing_production_rows": int(data["Production"].isna().sum()),
        "zero_production_rows": int((data["Production"] == 0).sum()),
        "invalid_area_rows": int((data["Area"] <= 0).sum()),
        "flagged_yield_outliers": int(
            data["yield_outlier_flag"].sum()
        ),
        "yield_unit": "tonnes_per_hectare, subject to source-unit verification",
        "outliers_removed": False,
        "historical_period": "2000-2015",
    }

    SUMMARY_FILE.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n=== YIELD PREPARATION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("\n=== 15 CROPS WITH LEAST VALID OBSERVATIONS ===")
    print(audit.head(15).to_string(index=False))
    print("\nCreated:")
    print(OUTPUT_FILE)
    print(AUDIT_FILE)
    print(SUMMARY_FILE)


if __name__ == "__main__":
    main()
