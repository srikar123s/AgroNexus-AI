
from pathlib import Path
import argparse
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument("input_csv", help="Path to the original crop production CSV")
args = parser.parse_args()

INPUT = Path(args.input_csv)
if not INPUT.is_absolute():
    INPUT = ROOT / INPUT

OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUT_DIR / "crop_production_cleaned.csv"
AUDIT_JSON = OUT_DIR / "crop_production_audit.json"
YIELD_REVIEW = OUT_DIR / "crop_yield_review.csv"

# Load original data
df = pd.read_csv(INPUT)

required = [
    "State_Name", "District_Name", "Crop_Year",
    "Season", "Crop", "Area", "Production"
]
missing_cols = sorted(set(required) - set(df.columns))
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

original_rows = len(df)

# Standardize whitespace only; preserve original crop/season labels.
for col in ["State_Name", "District_Name", "Season", "Crop"]:
    df[col] = df[col].astype("string").str.strip()

# Validate numeric columns.
for col in ["Crop_Year", "Area", "Production"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Add quality flags instead of silently removing records.
df["production_missing"] = df["Production"].isna()
df["invalid_area"] = df["Area"].isna() | (df["Area"] <= 0)
df["negative_production"] = df["Production"] < 0

# Yield is calculated only when production and area are usable.
valid_yield = (
    df["Production"].notna()
    & (df["Production"] >= 0)
    & df["Area"].notna()
    & (df["Area"] > 0)
)

df["yield_tonnes_per_ha"] = np.nan
df.loc[valid_yield, "yield_tonnes_per_ha"] = (
    df.loc[valid_yield, "Production"]
    / df.loc[valid_yield, "Area"]
)

# Flag years with unusually low record counts for later investigation.
year_counts = df["Crop_Year"].value_counts()
median_year_count = year_counts.median()
df["low_coverage_year"] = (
    df["Crop_Year"].map(year_counts).fillna(0) < 0.5 * median_year_count
)

# Save a separate cleaned dataset; keep all original records.
df.to_csv(OUTPUT_CSV, index=False)

# Create a review file for extreme yields; do not delete them automatically.
valid_yields = df["yield_tonnes_per_ha"].dropna()
if len(valid_yields):
    lower = valid_yields.quantile(0.001)
    upper = valid_yields.quantile(0.999)
    review = df[
        df["yield_tonnes_per_ha"].notna()
        & (
            (df["yield_tonnes_per_ha"] < lower)
            | (df["yield_tonnes_per_ha"] > upper)
        )
    ].copy()
else:
    lower, upper, review = np.nan, np.nan, df.iloc[0:0].copy()

review.to_csv(YIELD_REVIEW, index=False)

audit = {
    "input_file": str(INPUT),
    "output_file": str(OUTPUT_CSV),
    "original_rows": int(original_rows),
    "output_rows": int(len(df)),
    "columns": list(df.columns),
    "missing_production": int(df["production_missing"].sum()),
    "invalid_area": int(df["invalid_area"].sum()),
    "negative_production": int(df["negative_production"].sum()),
    "zero_production": int((df["Production"] == 0).sum()),
    "duplicate_rows": int(df[required].duplicated().sum()),
    "years": sorted(
        int(y) for y in df["Crop_Year"].dropna().unique()
    ),
    "year_record_counts": {
        str(int(y)): int(n)
        for y, n in df["Crop_Year"].value_counts().sort_index().items()
    },
    "yield_valid_rows": int(valid_yield.sum()),
    "yield_review_rows": int(len(review)),
    "yield_review_lower_threshold": (
        float(lower) if pd.notna(lower) else None
    ),
    "yield_review_upper_threshold": (
        float(upper) if pd.notna(upper) else None
    ),
    "note": (
        "Yield assumes Production is in tonnes and Area is in hectares. "
        "Verify source units before treating yield values as authoritative. "
        "Extreme yields are flagged for review, not automatically removed."
    ),
}

AUDIT_JSON.write_text(json.dumps(audit, indent=2), encoding="utf-8")

print("CLEANING COMPLETE")
print("Original rows:", original_rows)
print("Output rows:", len(df))
print("Missing production:", int(df["production_missing"].sum()))
print("Invalid area:", int(df["invalid_area"].sum()))
print("Negative production:", int(df["negative_production"].sum()))
print("Yield review rows:", len(review))
print("\nSaved files:")
print(OUTPUT_CSV)
print(AUDIT_JSON)
print(YIELD_REVIEW)
