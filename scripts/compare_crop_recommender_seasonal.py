
from pathlib import Path
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"

CATALOG_FILE = DATA / "agronexus_ecocrop_final_82_crops_with_npk1.csv.xlsx"
HISTORY_FILE = PROCESSED / "crop_climate_integrated_2000_2015.parquet"

OUTPUT_FILE = PROCESSED / "crop_recommender_seasonal_comparison_v1.csv"
SUMMARY_FILE = PROCESSED / "crop_recommender_seasonal_summary_v1.csv"

TRAIN_END = 2011
TEST_START = 2012
TOP_K = 5


def norm(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def range_fit(value, lower, upper):
    """Use the range-fit function from V3."""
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


def climate_columns(season):
    """Select available seasonal proxies; rainfall fallbacks are labelled."""
    mapping = {
        "kharif": ("monsoon_tmin_mean_c", "monsoon_tmax_mean_c",
                   "monsoon_rainfall_mm_spatial_mean", "monsoon"),
        "rabi": ("winter_tmin_mean_c", "winter_tmax_mean_c",
                 "annual_rainfall_mm_spatial_mean", "annual_fallback"),
        "winter": ("winter_tmin_mean_c", "winter_tmax_mean_c",
                   "annual_rainfall_mm_spatial_mean", "annual_fallback"),
        "summer": ("pre_monsoon_tmin_mean_c", "pre_monsoon_tmax_mean_c",
                   "annual_rainfall_mm_spatial_mean", "annual_fallback"),
        "autumn": ("post_monsoon_tmin_mean_c", "post_monsoon_tmax_mean_c",
                   "annual_rainfall_mm_spatial_mean", "annual_fallback"),
        "wholeyear": ("annual_tmin_mean_c", "annual_tmax_mean_c",
                      "annual_rainfall_mm_spatial_mean", "annual"),
    }
    return mapping.get(season)


def main():
    print("AgroNexus-AI: Seasonal Climate Comparison")
    print("=" * 48)

    catalog = pd.read_excel(CATALOG_FILE)
    history = pd.read_parquet(HISTORY_FILE)

    required_catalog = {
        "target_crop", "temperature_min", "temperature_max",
        "rainfall_min", "rainfall_max",
    }
    missing = required_catalog - set(catalog.columns)
    if missing:
        raise ValueError(f"Missing catalog columns: {sorted(missing)}")

    required_history = {
        "State_Name", "District_Name", "Crop_Year", "Season", "Crop",
        "Production", "Area", "annual_rainfall_mm_spatial_mean",
        "annual_tmin_mean_c", "annual_tmax_mean_c",
        "monsoon_rainfall_mm_spatial_mean",
        "monsoon_tmin_mean_c", "monsoon_tmax_mean_c",
        "winter_tmin_mean_c", "winter_tmax_mean_c",
        "pre_monsoon_tmin_mean_c", "pre_monsoon_tmax_mean_c",
        "post_monsoon_tmin_mean_c", "post_monsoon_tmax_mean_c",
    }
    missing = required_history - set(history.columns)
    if missing:
        raise ValueError(f"Missing historical columns: {sorted(missing)}")

    catalog["crop_key"] = catalog["target_crop"].map(norm)
    catalog = catalog.drop_duplicates("crop_key").copy()
    catalog_keys = set(catalog["crop_key"])

    history["crop_key"] = history["Crop"].map(norm)
    history["season_key"] = history["Season"].map(norm)
    history["state_key"] = history["State_Name"].map(norm)
    history["district_key"] = history["District_Name"].map(norm)

    for col in ["Crop_Year", "Production", "Area"]:
        history[col] = pd.to_numeric(history[col], errors="coerce")

    # Split by year before estimating any climate or crop-frequency inputs.
    train = history[
        (history["Crop_Year"] <= TRAIN_END)
        & history["Crop_Year"].notna()
        & history["crop_key"].isin(catalog_keys)
    ].copy()

    test = history[
        (history["Crop_Year"] >= TEST_START)
        & (history["Production"] > 0)
        & (history["Area"] > 0)
        & history["crop_key"].isin(catalog_keys)
    ].copy()

    valid_train = train[
        (train["Production"] > 0) & (train["Area"] > 0)
    ].copy()

    frequency = (
        valid_train.groupby(
            ["state_key", "district_key", "season_key", "crop_key"]
        )
        .size()
        .rename("historical_count")
        .reset_index()
    )

    results = []

    group_cols = ["state_key", "district_key", "season_key"]

    for keys, observed_group in test.groupby(group_cols):
        state, district, season = keys
        observed = set(observed_group["crop_key"].unique())

        local_freq = frequency[
            (frequency["state_key"] == state)
            & (frequency["district_key"] == district)
            & (frequency["season_key"] == season)
        ].sort_values(
            ["historical_count", "crop_key"],
            ascending=[False, True],
        )

        columns = climate_columns(season)
        if columns is None or local_freq.empty:
            continue

        tmin_col, tmax_col, rain_col, rain_mode = columns

        local_train = train[
            (train["state_key"] == state)
            & (train["district_key"] == district)
        ].copy()

        if local_train.empty:
            continue

        # Historical climate inputs use training years only.
        climate_values = {}
        for col in [tmin_col, tmax_col, rain_col]:
            climate_values[col] = pd.to_numeric(
                local_train[col], errors="coerce"
            ).mean()

        tmin = climate_values[tmin_col]
        tmax = climate_values[tmax_col]
        rain = climate_values[rain_col]

        if pd.isna(tmin) or pd.isna(tmax) or pd.isna(rain):
            continue

        # Use mean seasonal minimum/maximum as an approximate temperature
        # input. This is not a crop-specific growth-stage measurement.
        temp = (tmin + tmax) / 2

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

        env_top = set(
            ranked.sort_values(
                ["environment_score", "crop_key"],
                ascending=[False, True],
            )["crop_key"].head(TOP_K)
        )
        freq_top = set(local_freq["crop_key"].head(TOP_K))

        baseline_hits = len(freq_top & observed)
        env_hits = len(env_top & observed)

        results.append({
            "state": state,
            "district": district,
            "season": season,
            "test_start_year": int(observed_group["Crop_Year"].min()),
            "test_end_year": int(observed_group["Crop_Year"].max()),
            "observed_catalog_crops": len(observed),
            "temperature_proxy_c": temp,
            "rainfall_proxy_mm": rain,
            "rainfall_proxy_type": rain_mode,
            "baseline_hits_at_5": baseline_hits,
            "baseline_precision_at_5": baseline_hits / TOP_K,
            "baseline_recall_at_5": baseline_hits / len(observed),
            "environment_hits_at_5": env_hits,
            "environment_precision_at_5": env_hits / TOP_K,
            "environment_recall_at_5": env_hits / len(observed),
        })

    result = pd.DataFrame(results)

    if result.empty:
        print("No comparable district-season groups found.")
        print("Check historical climate coverage and season labels.")
        return

    result.to_csv(OUTPUT_FILE, index=False)

    summary = result.groupby("season").agg(
        groups=("season", "size"),
        baseline_precision=("baseline_precision_at_5", "mean"),
        environmental_precision=("environment_precision_at_5", "mean"),
        baseline_recall=("baseline_recall_at_5", "mean"),
        environmental_recall=("environment_recall_at_5", "mean"),
    ).reset_index()

    summary.to_csv(SUMMARY_FILE, index=False)

    print(f"Training years: through {TRAIN_END}")
    print(f"Test years: {TEST_START}-2015")
    print(f"Comparable district-season groups: {len(result)}")
    print("\nResults by season:")
    print(summary.round(3).to_string(index=False))

    print("\nRainfall proxy usage:")
    print(result["rainfall_proxy_type"].value_counts().to_string())

    print(f"\nDetailed results: {OUTPUT_FILE}")
    print(f"Season summary: {SUMMARY_FILE}")
    print(
        "\nCaution: these are annual/seasonal climate proxies, not "
        "crop-specific growing-season weather measurements."
    )
    print(
        "The comparison measures historical cultivation agreement, "
        "not yield, profit, or proven agronomic suitability."
    )


if __name__ == "__main__":
    main()
