
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "soil-nutrient-analysis.csv"
OUT = ROOT / "data" / "processed"

location_cols = [
    "year",
    "state_code",
    "district_code",
    "block_code",
    "village_code",
]
category_cols = location_cols + [
    "nutrient_name",
    "nutrient_level",
]

counts = {}
duplicate_rows = 0
rows_read = 0
level_pairs = set()

for chunk in pd.read_csv(SOURCE, chunksize=200_000, low_memory=False):
    rows_read += len(chunk)

    # Sum counts for repeated category/location keys, while measuring
    # whether the same key appears more than once in the source.
    grouped = chunk.groupby(category_cols, dropna=False).agg(
        rows=("id", "size"),
        value_sum=("value", "sum"),
    )

    duplicate_rows += int((grouped["rows"] - 1).clip(lower=0).sum())

    for key, value in grouped["value_sum"].items():
        counts[key] = counts.get(key, 0) + value

    level_pairs.update(
        zip(
            chunk["nutrient_name"].astype(str),
            chunk["nutrient_level"].astype(str),
        )
    )

print("Source rows scanned:", rows_read)
print("Repeated rows within chunks:", duplicate_rows)
print("\nObserved nutrient-level combinations:")
for nutrient, level in sorted(level_pairs):
    print(f"  {nutrient}: {level}")

# Build a summary table from aggregated category counts.
records = [
    {
        **dict(zip(category_cols, key)),
        "value_sum": value,
    }
    for key, value in counts.items()
]

summary = pd.DataFrame(records)
summary_path = OUT / "soil_category_counts_by_location.csv"
summary.to_csv(summary_path, index=False)

# Check how category counts add up per location and nutrient.
totals = (
    summary.groupby(location_cols + ["nutrient_name"], dropna=False)
    .agg(
        categories=("nutrient_level", "nunique"),
        total_category_count=("value_sum", "sum"),
    )
    .reset_index()
)

totals_path = OUT / "soil_category_totals_by_location.csv"
totals.to_csv(totals_path, index=False)

print("\nAggregated category rows:", len(summary))
print("Location/nutrient groups:", len(totals))
print("Saved:", summary_path)
print("Saved:", totals_path)
print("\nSample category totals:")
print(totals.head(10).to_string(index=False))
