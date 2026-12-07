
import geopandas as gpd
import pandas as pd
import re
import unicodedata

BOUNDARY_FILE = "data/boundaries/district_nwic.GeoJSON"
CROP_FILE = "data/processed/crop_production_cleaned.csv"

def normalize(value):
    if pd.isna(value):
        return ""
    value = unicodedata.normalize("NFKD", str(value))
    value = value.encode("ascii", "ignore").decode("ascii")
    value = value.lower().strip()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())

print("Loading datasets...")
boundaries = gpd.read_file(BOUNDARY_FILE)
crops = pd.read_csv(CROP_FILE, low_memory=False)

print("Crop records:", len(crops))
print("Boundary features:", len(boundaries))

# Standardize names without changing the original data
boundaries["state_key"] = boundaries["state_name"].map(normalize)
boundaries["district_key"] = boundaries["district"].map(normalize)

crops["state_key"] = crops["State_Name"].map(normalize)
crops["district_key"] = crops["District_Name"].map(normalize)

# Handle known state/territory naming differences
state_aliases = {
    "orissa": "odisha",
    "uttaranchal": "uttarakhand",
    "arunachal pradesh": "arunachal pradesh",
    "arunanchal pradesh": "arunachal pradesh",
    "andaman nicobar islands": "andaman nicobar island",
    "andaman nicobar island": "andaman nicobar island",
    "pondicherry": "puducherry",
    "nct of delhi": "delhi",
    "andaman and nicobar islands": "andaman nicobar island",
"jammu and kashmir": "jammu kashmir",
}
district_aliases = {
    "gurgaon": "gurugram",
    "hoshangabad": "narmadapuram",
    "allahabad": "prayagraj",
    "belgaum": "belagavi",
    "bellary": "ballari",
    "gulbarga": "kalaburagi",
    "mysore": "mysuru",
    "shimoga": "shivamogga",
    "tumkur": "tumakuru",
    "chikmagalur": "chikkamagaluru",
    "dakshin kannad": "dakshina kannada",
    "uttar kannad": "uttara kannada",
    "faizabad": "ayodhya",
    "rangareddi": "rangareddy",
}
def normalize_state(key):
    return state_aliases.get(key, key)

boundaries["state_key"] = boundaries["state_key"].map(normalize_state)
crops["state_key"] = crops["state_key"].map(normalize_state)
crops["district_key"] = crops["district_key"].replace(district_aliases)
boundaries["district_key"] = boundaries["district_key"].replace(district_aliases)

boundary_pairs = boundaries[
    ["state_key", "district_key"]
].drop_duplicates()

crop_pairs = crops[
    ["state_key", "district_key"]
].drop_duplicates()

checked = crop_pairs.merge(
    boundary_pairs,
    on=["state_key", "district_key"],
    how="left",
    indicator=True
)

matched = checked["_merge"].eq("both")

# Audit the impact of unmatched districts on crop records
unmatched_pairs = checked.loc[
    checked["_merge"] != "both",
    ["state_key", "district_key"]
]

record_counts = (
    crops.groupby(["state_key", "district_key"])
    .agg(
        crop_records=("Crop", "size"),
        first_year=("Crop_Year", "min"),
        last_year=("Crop_Year", "max"),
        crop_types=("Crop", "nunique"),
    )
    .reset_index()
)

# Calculate record-level matching coverage
pair_status = checked[
    ["state_key", "district_key", "_merge"]
].copy()

crop_audit = crops.merge(
    pair_status,
    on=["state_key", "district_key"],
    how="left",
    validate="many_to_one"
)

matched_records = crop_audit["_merge"].eq("both")

print("\n--- Record-level matching coverage ---")
print("Total crop records:", len(crop_audit))
print("Records with matched district:", int(matched_records.sum()))
print("Records needing boundary review:", int((~matched_records).sum()))
print(
    "Record match percentage:",
    round(matched_records.mean() * 100, 2), "%"
)

# Save separate audit files; do not overwrite original data
output_dir = "data/processed"

crop_audit.loc[matched_records].drop(
    columns="_merge"
).to_csv(
    f"{output_dir}/crop_records_district_matched.csv",
    index=False
)

crop_audit.loc[~matched_records].drop(
    columns="_merge"
).to_csv(
    f"{output_dir}/crop_records_needing_boundary_review.csv",
    index=False
)

print("\nSaved:")
print(f"{output_dir}/crop_records_district_matched.csv")
print(f"{output_dir}/crop_records_needing_boundary_review.csv")

unmatched_report = unmatched_pairs.merge(
    record_counts,
    on=["state_key", "district_key"],
    how="left"
).sort_values("crop_records", ascending=False)

unmatched_report.to_csv(
    "data/processed/unmatched_district_audit.csv",
    index=False
)

print("\n--- Impact of unmatched districts ---")
print("Unmatched district pairs:", len(unmatched_report))
print(
    "Crop records affected:",
    int(unmatched_report["crop_records"].sum())
)
print("\nLargest unmatched districts by record count:")
print(unmatched_report.head(15).to_string(index=False))
print("\nSaved: data/processed/unmatched_district_audit.csv")

print("\n--- District matching summary ---")
print("Unique state-district pairs in crop data:", len(checked))
print("Matched pairs:", int(matched.sum()))
print("Unmatched pairs:", int((~matched).sum()))
print("Match percentage:", round(matched.mean() * 100, 2), "%")

print("\n--- Unmatched state-district pairs (first 60) ---")
print(
    checked.loc[~matched, ["state_key", "district_key"]]
    .sort_values(["state_key", "district_key"])
    .head(60)
    .to_string(index=False)
)

print("\n--- Duplicate district names across states ---")
duplicate_names = (
    boundaries.groupby("district_key")["state_key"]
    .nunique()
)
print("District names appearing in multiple states:",
      int((duplicate_names > 1).sum()))

print("\nCheck complete. No input files were modified.")
