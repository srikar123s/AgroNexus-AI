
from pathlib import Path
import json
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"

SOURCE = DATA / "soil-nutrient-analysis.csv"
CHUNK_SIZE = 200_000

TARGET_NUTRIENTS = {
    "Nitrogen": ["Low", "Medium", "High"],
    "Phosphorus": ["Low", "Medium", "High"],
    "Potassium": ["Low", "Medium", "High"],
    "Soil Ph": ["Acidic", "Neutral", "Alkaline"],
}

LOCATION = [
    "year",
    "state_code",
    "district_code",
    "state_name",
    "district_name",
]

GROUP_COLS = LOCATION + ["nutrient_name", "nutrient_level"]

def norm(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())

def safe_name(value):
    return norm(value)

if not SOURCE.exists():
    raise FileNotFoundError(f"Source file not found: {SOURCE}")

PROCESSED.mkdir(parents=True, exist_ok=True)

# Store district-level grouped results, not the 10-million-row source.
grouped_parts = []
location_parts = []

rows_read = 0
negative_value_rows = 0
missing_value_rows = 0
unexpected_nutrients = set()
unexpected_levels = set()

usecols = [
    "year", "state_code", "district_code",
    "state_name", "district_name",
    "nutrient_name", "nutrient_level", "value",
]

print("Reading source in chunks...")

for chunk in pd.read_csv(
    SOURCE,
    usecols=usecols,
    chunksize=CHUNK_SIZE,
    low_memory=False,
):
    rows_read += len(chunk)

    # Preserve all district/year combinations found in the source.
    locations = chunk[LOCATION].drop_duplicates()
    location_parts.append(locations)

    chunk["value"] = pd.to_numeric(
        chunk["value"], errors="coerce"
    )

    missing_value_rows += int(chunk["value"].isna().sum())
    negative_value_rows += int((chunk["value"] < 0).sum())

    selected = chunk[
        chunk["nutrient_name"].isin(TARGET_NUTRIENTS)
    ].copy()

    if selected.empty:
        continue

    for nutrient, level in zip(
        selected["nutrient_name"].astype(str),
        selected["nutrient_level"].astype(str),
    ):
        if level not in TARGET_NUTRIENTS.get(nutrient, []):
            unexpected_levels.add((nutrient, level))

    grouped = (
        selected.groupby(GROUP_COLS, dropna=False)
        .agg(
            value_sum=("value", "sum"),
            source_rows=("value", "size"),
            missing_values=("value", lambda s: int(s.isna().sum())),
            negative_values=("value", lambda s: int((s < 0).sum())),
        )
        .reset_index()
    )

    grouped_parts.append(grouped)

    if rows_read % 1_000_000 < CHUNK_SIZE:
        print(f"Rows scanned: {rows_read:,}")

print(f"\nTotal source rows scanned: {rows_read:,}")

if not grouped_parts:
    raise RuntimeError("No target nutrient records found.")

# Combine chunk-level aggregates into district/year/category totals.
all_groups = pd.concat(grouped_parts, ignore_index=True)

district_counts = (
    all_groups.groupby(GROUP_COLS, dropna=False)
    .agg(
        value_sum=("value_sum", "sum"),
        source_rows=("source_rows", "sum"),
        missing_values=("missing_values", "sum"),
        negative_values=("negative_values", "sum"),
    )
    .reset_index()
)

# Preserve all district/year combinations, even if a target nutrient
# has no records for a particular district/year.
all_locations = (
    pd.concat(location_parts, ignore_index=True)
    .drop_duplicates()
    .reset_index(drop=True)
)

print("District/year combinations:", len(all_locations))
print("District/year/category groups:", len(district_counts))

# Validate category totals for each district/year/nutrient.
validation_rows = []

for (year, state_code, district_code, state_name, district_name,
     nutrient), group in district_counts.groupby(
        LOCATION + ["nutrient_name"], dropna=False
    ):
    expected = TARGET_NUTRIENTS[nutrient]
    observed = set(group["nutrient_level"].astype(str))
    total = float(group["value_sum"].sum())
    has_negative = int(group["negative_values"].sum()) > 0
    has_missing = int(group["missing_values"].sum()) > 0

    validation_rows.append({
        "year": year,
        "state_code": state_code,
        "district_code": district_code,
        "state_name": state_name,
        "district_name": district_name,
        "nutrient_name": nutrient,
        "expected_categories": len(expected),
        "observed_expected_categories": sum(
            level in observed for level in expected
        ),
        "unexpected_categories": sorted(observed - set(expected)),
        "total_category_count": total,
        "zero_total": total == 0,
        "positive_total": total > 0,
        "has_negative_source_values": has_negative,
        "has_missing_source_values": has_missing,
        "all_expected_categories_present": set(expected).issubset(observed),
    })

validation = pd.DataFrame(validation_rows)

# Save a detailed validation report.
validation_path = PROCESSED / "district_soil_category_validation.csv"
validation.to_csv(validation_path, index=False)

# Calculate proportions from reported category counts.
# Do not calculate proportions when the total is zero or negative.
feature_parts = []

for nutrient, levels in TARGET_NUTRIENTS.items():
    subset = district_counts[
        district_counts["nutrient_name"] == nutrient
    ].copy()

    if subset.empty:
        continue

    keys = LOCATION
    total = subset.groupby(keys, dropna=False)["value_sum"].transform("sum")

    subset["category_proportion"] = (
        subset["value_sum"] / total
    ).where(total > 0)

    subset["feature_name"] = safe_name(nutrient)
    subset["category_name"] = subset["nutrient_level"].map(safe_name)

    # Unexpected categories are retained in the validation report,
    # but only documented expected categories become features.
    subset = subset[
        subset["nutrient_level"].isin(levels)
    ].copy()

    wide = subset.pivot_table(
        index=keys,
        columns="category_name",
        values="category_proportion",
        aggfunc="first",
    )

    wide.columns = [
        f"{safe_name(nutrient)}_{category}_prop"
        for category in wide.columns
    ]

    wide = wide.reset_index()

    totals = (
        subset.groupby(keys, dropna=False)
        .agg(
            total_count=("value_sum", "sum"),
            source_rows=("source_rows", "sum"),
            missing_source_values=("missing_values", "sum"),
            negative_source_values=("negative_values", "sum"),
        )
        .reset_index()
    )

    totals[f"{safe_name(nutrient)}_total_count"] = totals.pop(
        "total_count"
    )
    totals[f"{safe_name(nutrient)}_source_rows"] = totals.pop(
        "source_rows"
    )
    totals[f"{safe_name(nutrient)}_missing_source_values"] = totals.pop(
        "missing_source_values"
    )
    totals[f"{safe_name(nutrient)}_negative_source_values"] = totals.pop(
        "negative_source_values"
    )

    # Record availability separately from category proportions.
    total_col = f"{safe_name(nutrient)}_total_count"
    totals[f"{safe_name(nutrient)}_available"] = totals[total_col] > 0

    expected_prop_cols = [
        f"{safe_name(nutrient)}_{safe_name(level)}_prop"
        for level in levels
    ]

    for col in expected_prop_cols:
        if col not in wide.columns:
            wide[col] = pd.NA

    feature_parts.append(
        totals.merge(wide, on=keys, how="left", validate="one_to_one")
    )

# Start with every location/year present in the original soil file.
features = all_locations.copy()

for part in feature_parts:
    features = features.merge(
        part,
        on=LOCATION,
        how="left",
        validate="one_to_one",
    )

# Missing target nutrient records stay missing, not zero.
availability_cols = [
    f"{safe_name(nutrient)}_available"
    for nutrient in TARGET_NUTRIENTS
]

for col in availability_cols:
    features[col] = features[col].fillna(False).astype(bool)

# Validate each available feature distribution.
distribution_checks = []

for nutrient, levels in TARGET_NUTRIENTS.items():
    prefix = safe_name(nutrient)
    prop_cols = [
        f"{prefix}_{safe_name(level)}_prop"
        for level in levels
    ]

    available_col = f"{prefix}_available"
    present = features[available_col]

    sums = features[prop_cols].sum(axis=1, min_count=1)
    valid_sums = sums[present]

    distribution_checks.append({
        "nutrient": nutrient,
        "available_district_years": int(present.sum()),
        "unavailable_district_years": int((~present).sum()),
        "available_proportion_sums_not_one": int(
            ((valid_sums - 1).abs() > 1e-6).sum()
        ),
        "proportion_min": (
            float(features[prop_cols].min().min())
            if features[prop_cols].notna().any().any()
            else None
        ),
        "proportion_max": (
            float(features[prop_cols].max().max())
            if features[prop_cols].notna().any().any()
            else None
        ),
    })

features["state_key"] = features["state_name"].map(norm)
features["district_key"] = features["district_name"].map(norm)

features_path = PROCESSED / "district_soil_features.csv"
features.to_csv(features_path, index=False)

validation_summary = {
    "source": str(SOURCE),
    "source_rows_scanned": rows_read,
    "district_year_locations": len(all_locations),
    "district_category_groups": len(district_counts),
    "target_nutrients": list(TARGET_NUTRIENTS),
    "negative_source_value_rows": negative_value_rows,
    "missing_source_value_rows": missing_value_rows,
    "unexpected_nutrient_levels": [
        {"nutrient": n, "level": l}
        for n, l in sorted(unexpected_levels)
    ],
    "district_nutrient_groups": len(validation),
    "zero_total_groups": int(validation["zero_total"].sum()),
    "groups_missing_expected_categories": int(
        (~validation["all_expected_categories_present"]).sum()
    ),
    "groups_with_negative_values": int(
        validation["has_negative_source_values"].sum()
    ),
    "groups_with_missing_values": int(
        validation["has_missing_source_values"].sum()
    ),
    "distribution_checks": distribution_checks,
    "interpretation": (
        "Proportions describe reported category counts, not numeric "
        "soil concentrations or measured pH. Zero totals and missing "
        "nutrient records are unavailable, not zero soil content."
    ),
}

summary_path = PROCESSED / "district_soil_feature_validation_summary.json"
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(validation_summary, f, indent=2, default=str)

print("\nFEATURE DATASET")
print("Rows:", len(features))
print("Columns:", len(features.columns))
print("Saved:", features_path)

print("\nVALIDATION REPORT")
print("Saved:", validation_path)
print("Saved:", summary_path)
print("Zero-total nutrient groups:", validation_summary["zero_total_groups"])
print(
    "Groups missing expected categories:",
    validation_summary["groups_missing_expected_categories"],
)
print("\nDISTRIBUTION CHECKS")
print(pd.DataFrame(distribution_checks).to_string(index=False))
print("\nSample features:")
print(features.head(5).to_string(index=False, max_cols=20))
