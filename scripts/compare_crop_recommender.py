
from pathlib import Path
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"

CATALOG_FILE = DATA / "agronexus_ecocrop_final_82_crops_with_npk1.csv.xlsx"
HISTORY_FILE = PROCESSED / "crop_climate_integrated_2000_2015.parquet"

OUTPUT_FILE = PROCESSED / "crop_recommender_comparison_v1.csv"
SUMMARY_FILE = PROCESSED / "crop_recommender_comparison_summary_v1.csv"

TOP_K = 5
TRAIN_END_YEAR = 2011
TEST_START_YEAR = 2012


def norm(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def range_fit(value, lower, upper):
    """Same range-fit function used by V3."""
    if pd.isna(value) or pd.isna(lower) or pd.isna(upper):
        return np.nan

    value, lower, upper = float(value), float(lower), float(upper)

    if lower > upper:
        return np.nan

    width = upper - lower

    if width <= 0:
        return 100.0 if value == lower else max(
            0.0, 80.0 - abs(value - lower) * 10.0
        )

    midpoint = (lower + upper) / 2
    half = width / 2

    if lower <= value <= upper:
        return 100.0 - 20.0 * abs(value - midpoint) / half

    distance = lower - value if value < lower else value - upper
    return max(0.0, 80.0 - 80.0 * distance / width)


def main():
    print("AgroNexus-AI: Baseline vs Environmental Ranking")
    print("=" * 52)

    catalog = pd.read_excel(CATALOG_FILE)
    history = pd.read_parquet(
        HISTORY_FILE,
        columns=[
            "State_Name", "District_Name", "Crop_Year",
            "Season", "Crop", "Production", "Area",
            "annual_tmean_est_c",
            "annual_rainfall_mm_spatial_mean",
            "climate_match", "rainfall_available",
        ],
    )

    catalog["crop_key"] = catalog["target_crop"].map(norm)
    catalog = catalog.drop_duplicates("crop_key").copy()
    catalog_keys = set(catalog["crop_key"])

    history["crop_key"] = history["Crop"].map(norm)
    history["season_key"] = history["Season"].map(norm)
    history["state_key"] = history["State_Name"].map(norm)
    history["district_key"] = history["District_Name"].map(norm)

    for col in [
        "Crop_Year", "Production", "Area",
        "annual_tmean_est_c",
        "annual_rainfall_mm_spatial_mean",
    ]:
        history[col] = pd.to_numeric(history[col], errors="coerce")

    # The holdout period must not affect crop ranking.
    train = history[
        (history["Crop_Year"] <= TRAIN_END_YEAR)
        & history["Crop_Year"].notna()
        & history["crop_key"].isin(catalog_keys)
    ].copy()

    test = history[
        (history["Crop_Year"] >= TEST_START_YEAR)
        & history["crop_key"].isin(catalog_keys)
        & (history["Production"] > 0)
        & (history["Area"] > 0)
    ].copy()

    if train.empty or test.empty:
        raise ValueError("Training or test data is empty.")

    # Historical-frequency baseline: training years only.
    valid_train = train[
        (train["Production"] > 0) & (train["Area"] > 0)
    ].copy()

    freq = (
        valid_train.groupby(
            ["state_key", "district_key", "season_key", "crop_key"]
        )
        .size()
        .rename("historical_count")
        .reset_index()
    )

    # Historical climate proxy: training years only.
    # Annual climate averages are used for every season; they are
    # proxies, not crop-specific growing-season observations.
    climate_train = train.copy()
    climate_train["climate_match"] = (
        climate_train["climate_match"]
        .astype(str).str.lower().isin(["true", "1"])
    )
    climate_train["rainfall_available"] = (
        climate_train["rainfall_available"]
        .astype(str).str.lower().isin(["true", "1"])
    )

    climate_train = climate_train[
        climate_train["climate_match"]
        & climate_train["rainfall_available"]
    ]

    climate = (
        climate_train.groupby(["state_key", "district_key"])
        .agg(
            temperature=("annual_tmean_est_c", "mean"),
            rainfall=("annual_rainfall_mm_spatial_mean", "mean"),
        )
        .reset_index()
    )

    # V3 environmental scoring uses 40% temperature, 40% rainfall,
    # and 20% pH. pH is omitted here because validated historical
    # district-year pH observations are not available in this input.
    # The available 40:40 weights are therefore normalized to 50:50.
    catalog["temperature_score"] = np.nan
    catalog["rainfall_score"] = np.nan

    results = []

    group_cols = ["state_key", "district_key", "season_key"]

    for keys, observed_group in test.groupby(group_cols):
        state, district, season = keys
        observed = set(observed_group["crop_key"].unique())

        if not observed:
            continue

        # Frequency baseline from training years.
        local_freq = freq[
            (freq["state_key"] == state)
            & (freq["district_key"] == district)
            & (freq["season_key"] == season)
        ].sort_values(
            ["historical_count", "crop_key"],
            ascending=[False, True],
        )

        # Climate inputs from training years only.
        local_climate = climate[
            (climate["state_key"] == state)
            & (climate["district_key"] == district)
        ]

        if local_freq.empty or local_climate.empty:
            continue

        temp = local_climate.iloc[0]["temperature"]
        rain = local_climate.iloc[0]["rainfall"]

        if pd.isna(temp) or pd.isna(rain):
            continue

        ranked = catalog.copy()
        ranked["temperature_score"] = ranked.apply(
            lambda r: range_fit(
                temp, r["temperature_min"], r["temperature_max"]
            ),
            axis=1,
        )
        ranked["rainfall_score"] = ranked.apply(
            lambda r: range_fit(
                rain, r["rainfall_min"], r["rainfall_max"]
            ),
            axis=1,
        )

        ranked["environment_score"] = (
            ranked["temperature_score"] * 0.5
            + ranked["rainfall_score"] * 0.5
        )

        env_ranked = ranked.sort_values(
            ["environment_score", "crop_key"],
            ascending=[False, True],
        )

        baseline_top = list(local_freq["crop_key"].head(TOP_K))
        environment_top = list(env_ranked["crop_key"].head(TOP_K))

        # Use a fixed denominator of five, even if fewer than five
        # crops have historical training records.
        baseline_hits = len(set(baseline_top) & observed)
        env_hits = len(set(environment_top) & observed)

        results.append({
            "state": state,
            "district": district,
            "season": season,
            "test_start_year": int(observed_group["Crop_Year"].min()),
            "test_end_year": int(observed_group["Crop_Year"].max()),
            "observed_catalog_crops": len(observed),
            "training_baseline_crops": len(baseline_top),
            "baseline_hits_at_5": baseline_hits,
            "baseline_precision_at_5": baseline_hits / TOP_K,
            "baseline_recall_at_5": baseline_hits / len(observed),
            "environment_hits_at_5": env_hits,
            "environment_precision_at_5": env_hits / TOP_K,
            "environment_recall_at_5": env_hits / len(observed),
            "training_mean_temperature_c": temp,
            "training_mean_annual_rainfall_mm": rain,
        })

    result = pd.DataFrame(results)

    if result.empty:
        print("No comparable district-season groups had usable climate data.")
        print("Check climate coverage and climate_match flags.")
        return

    result.to_csv(OUTPUT_FILE, index=False)

    summary = pd.DataFrame([
        {
            "method": "Historical frequency baseline",
            "groups_evaluated": len(result),
            "mean_precision_at_5": result[
                "baseline_precision_at_5"
            ].mean(),
            "mean_recall_at_5": result[
                "baseline_recall_at_5"
            ].mean(),
        },
        {
            "method": "Environmental suitability",
            "groups_evaluated": len(result),
            "mean_precision_at_5": result[
                "environment_precision_at_5"
            ].mean(),
            "mean_recall_at_5": result[
                "environment_recall_at_5"
            ].mean(),
        },
    ])

    summary.to_csv(SUMMARY_FILE, index=False)

    print(f"Catalog crops: {len(catalog_keys)}")
    print(f"Training years: through {TRAIN_END_YEAR}")
    print(f"Test years: {TEST_START_YEAR}-2015")
    print(f"Comparable district-season groups: {len(result)}")
    print("\nComparison summary:")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print(f"\nDetailed results: {OUTPUT_FILE}")
    print(f"Summary: {SUMMARY_FILE}")
    print(
        "\nInterpretation: this evaluates agreement with recorded "
        "cultivation, not yield, profit, or agronomic suitability."
    )
    print(
        "Environmental scores use annual temperature and rainfall "
        "proxies; pH and the historical evidence bonuses are omitted."
    )


if __name__ == "__main__":
    main()
