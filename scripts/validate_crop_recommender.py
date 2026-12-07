
from pathlib import Path
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"

CATALOG_FILE = DATA / "agronexus_ecocrop_final_82_crops_with_npk1.csv.xlsx"
HISTORY_FILE = PROCESSED / "crop_climate_integrated_2000_2015.parquet"
OUTPUT_FILE = PROCESSED / "crop_recommender_validation_v1.csv"

TOP_K = 5


def norm(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def main():
    print("AgroNexus-AI: Crop Recommender Historical Validation")
    print("=" * 55)

    catalog = pd.read_excel(CATALOG_FILE)
    history = pd.read_parquet(
        HISTORY_FILE,
        columns=[
            "State_Name", "District_Name", "Crop_Year",
            "Season", "Crop", "Production", "Area"
        ],
    )

    catalog_keys = set(catalog["target_crop"].map(norm))

    history["crop_key"] = history["Crop"].map(norm)
    history["season_key"] = history["Season"].map(norm)
    history["Production"] = pd.to_numeric(
        history["Production"], errors="coerce"
    )
    history["Area"] = pd.to_numeric(history["Area"], errors="coerce")
    history["Crop_Year"] = pd.to_numeric(
        history["Crop_Year"], errors="coerce"
    )

    # Evaluate only positive-production records for catalog crops.
    valid = history[
        history["crop_key"].isin(catalog_keys)
        & (history["Production"] > 0)
        & (history["Area"] > 0)
        & history["Crop_Year"].notna()
    ].copy()

    if valid.empty:
        print("No valid historical records found.")
        return

    # Use earlier years to define historical crop patterns and
    # later years as a time-based holdout.
    years = sorted(valid["Crop_Year"].unique())

    if len(years) < 3:
        print("Not enough distinct years for time-based validation.")
        return

    split_index = int(len(years) * 0.8)
    split_index = min(max(split_index, 1), len(years) - 1)
    train_years = set(years[:split_index])
    test_years = set(years[split_index:])

    train = valid[valid["Crop_Year"].isin(train_years)]
    test = valid[valid["Crop_Year"].isin(test_years)]

    # District-season historical frequency baseline.
    patterns = (
        train.groupby(
            ["State_Name", "District_Name", "season_key", "crop_key"]
        )
        .size()
        .rename("historical_count")
        .reset_index()
    )

    results = []

    group_cols = ["State_Name", "District_Name", "season_key"]

    for keys, group in test.groupby(group_cols):
        state, district, season = keys

        observed = set(group["crop_key"].unique())
        ranked = patterns[
            (patterns["State_Name"] == state)
            & (patterns["District_Name"] == district)
            & (patterns["season_key"] == season)
        ].sort_values(
            ["historical_count", "crop_key"],
            ascending=[False, True],
        )

        # If no earlier records exist for this district-season,
        # the historical baseline cannot make a prediction.
        if ranked.empty:
            continue

        top_k = set(ranked.head(TOP_K)["crop_key"])

        hits = len(top_k & observed)
        precision = hits / TOP_K
        recall = hits / len(observed) if observed else np.nan

        results.append({
            "state": state,
            "district": district,
            "season": season,
            "test_year_start": min(group["Crop_Year"]),
            "test_year_end": max(group["Crop_Year"]),
            "observed_catalog_crops": len(observed),
            "baseline_top_k": TOP_K,
            "hits_in_top_k": hits,
            "precision_at_5": precision,
            "recall_at_5": recall,
        })

    output = pd.DataFrame(results)
    output.to_csv(OUTPUT_FILE, index=False)

    print(f"Catalog crops: {len(catalog_keys)}")
    print(f"Valid historical rows: {len(valid):,}")
    print(
        f"Training years: {min(train_years):.0f}"
        f"-{max(train_years):.0f}"
    )
    print(
        f"Test years: {min(test_years):.0f}"
        f"-{max(test_years):.0f}"
    )
    print(f"District-season groups evaluated: {len(output)}")

    if not output.empty:
        print(
            f"Mean baseline Precision@5: "
            f"{output['precision_at_5'].mean():.3f}"
        )
        print(
            f"Mean baseline Recall@5: "
            f"{output['recall_at_5'].mean():.3f}"
        )
        print("\nBest-covered district-season groups:")
        print(
            output.sort_values(
                "precision_at_5", ascending=False
            ).head(10).to_string(index=False)
        )
    else:
        print("No district-season groups could be evaluated.")

    print(f"\nSaved report: {OUTPUT_FILE}")
    print(
        "\nNote: This evaluates a historical-frequency baseline, "
        "not the V3 suitability scores themselves."
    )


if __name__ == "__main__":
    main()
