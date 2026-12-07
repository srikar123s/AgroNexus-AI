"""
AgroNexus-AI Crop Recommender V4
Feature-aware transparent ranking from existing project datasets.

Install: pip install pandas numpy openpyxl pyarrow

Expected paths (edit if needed):
  data/agronexus_ecocrop_final_82_crops_with_npk1.csv.xlsx
  data/processed/district_climate_features_weighted_2000_2024.parquet
  data/processed/crop_climate_integrated_2000_2015.parquet
  data/processed/district_soil_features.csv (optional)

Scores are heuristics, not probabilities or yield guarantees.
NPK scoring is deliberately disabled until soil and catalog units/scales are verified.
Unknown costs remain unknown; no budget-based ranking is applied.
"""
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
CATALOG_FILE = DATA / "agronexus_ecocrop_final_82_crops_with_npk1.csv.xlsx"
CLIMATE_FILE = PROCESSED / "district_climate_features_weighted_2000_2024.parquet"
HISTORY_FILE = PROCESSED / "crop_climate_integrated_2000_2015.parquet"
SOIL_FILE = PROCESSED / "district_soil_features.csv"
OUTPUT_FILE = PROCESSED / "crop_recommendations_v4.csv"
AUDIT_FILE = PROCESSED / "crop_recommender_v4_feature_audit.csv"


def norm(x):
    return re.sub(r"[^a-z0-9]", "", str(x).lower()) if pd.notna(x) else ""


def ask_float(prompt, minimum=None, maximum=None, optional=True):
    while True:
        raw = input(prompt).strip()
        if not raw and optional:
            return None
        try:
            x = float(raw)
        except ValueError:
            print("Enter a number" + (", or press Enter to skip." if optional else "."))
            continue
        if not np.isfinite(x) or (minimum is not None and x < minimum) or (maximum is not None and x > maximum):
            print("Value is outside the permitted range.")
            continue
        return x


def ask_choice(prompt, options):
    raw = input(prompt).strip()
    if not raw:
        return None
    choices = {norm(x): x for x in options}
    while norm(raw) not in choices:
        print("Choose one of:", ", ".join(options), "(or Enter to skip)")
        raw = input(prompt).strip()
        if not raw:
            return None
    return choices[norm(raw)]


def first_col(df, aliases):
    by_norm = {norm(c): c for c in df.columns}
    return next((by_norm[norm(a)] for a in aliases if norm(a) in by_norm), None)


def range_fit(value, low, high):
    """Simple transparent range heuristic, not a calibrated biological response curve."""
    if any(pd.isna(v) for v in (value, low, high)):
        return np.nan
    value, low, high = float(value), float(low), float(high)
    if low > high:
        return np.nan
    width = high - low
    if width == 0:
        return 100.0 if value == low else max(0.0, 80.0 - 10.0 * abs(value - low))
    if low <= value <= high:
        mid, half = (low + high) / 2, width / 2
        return float(100 - 20 * abs(value - mid) / half)
    distance = low - value if value < low else value - high
    return float(max(0, 80 - 80 * distance / width))


def weighted_score(df, weights):
    numerator = pd.Series(0.0, index=df.index)
    denominator = pd.Series(0.0, index=df.index)
    for col, weight in weights.items():
        valid = df[col].notna()
        numerator.loc[valid] += df.loc[valid, col] * weight
        denominator.loc[valid] += weight
    return numerator.div(denominator.where(denominator > 0))


def main():
    for p in (CATALOG_FILE, CLIMATE_FILE, HISTORY_FILE):
        if not p.exists():
            sys.exit(f"Required file not found: {p}\nEdit the paths at the top of this script.")

    print("=" * 72)
    print("AGRONEXUS-AI CROP RECOMMENDER V4")
    print("Season-based feature-aware ranking; scores are not probabilities.")
    print("=" * 72)
    state = input("State: ").strip()
    district = input("District: ").strip()
    if not state or not district:
        sys.exit("State and district are required.")
    sk, dk = norm(state), norm(district)

    land_ha = ask_float("Farm land area (hectares): ", 0.000001, optional=False)
    season = ask_choice("Growing season (Enter if unknown): ",
                        ["Kharif", "Rabi", "Summer", "Whole Year", "Winter", "Autumn"])
    irrigation = ask_choice("Irrigation method (Enter if unknown): ",
                            ["Rainfed", "Canal", "Borewell", "Open well", "Drip", "Sprinkler", "Mixed", "Other"])
    water = ask_choice("Water availability (Enter if unknown): ",
                        ["Low", "Moderate", "High", "Reliable year-round", "Rain-dependent"])

    soil_n = ask_float("Measured soil nitrogen (Enter if unknown): ")
    soil_p = ask_float("Measured soil phosphorus (Enter if unknown): ")
    soil_k = ask_float("Measured soil potassium (Enter if unknown): ")
    soil_ph = ask_float("Measured soil pH, 0-14 (Enter if unknown): ", 0, 14)
    tmean_in = ask_float("Expected growing-season mean temperature °C (Enter for district baseline): ")
    tmin_in = ask_float("Expected growing-season minimum temperature °C (Enter for district baseline): ")
    tmax_in = ask_float("Expected growing-season maximum temperature °C (Enter for district baseline): ")
    rain_in = ask_float("Expected growing-season rainfall mm (Enter for district baseline): ", 0)


    catalog = pd.read_excel(CATALOG_FILE)
    required = ["target_crop", "temperature_min", "temperature_max", "rainfall_min",
                "rainfall_max", "soil_ph_min", "soil_ph_max", "growth_cycle_min",
                "growth_cycle_max", "N_mean", "P_mean", "K_mean"]
    absent = [c for c in required if c not in catalog.columns]
    if absent:
        sys.exit(f"Crop catalog missing columns: {absent}")
    catalog["_crop_key"] = catalog["target_crop"].map(norm)

    climate = pd.read_parquet(CLIMATE_FILE)
    climate["state_key"] = climate["state_key"].map(norm)
    climate["district_key"] = climate["district_key"].map(norm)
    rows = climate[(climate["state_key"] == sk) & (climate["district_key"] == dk)].copy()
    if rows.empty:
        sys.exit("No exact climate match for this state/district. No substitute district was used.")

    aliases = {
        "tmean": ["annual_tmean_est_c"], "tmin": ["annual_tmin_mean_c"],
        "tmax": ["annual_tmax_mean_c"], "rain": ["annual_rainfall_mm_spatial_mean"],
    }
    colmap = {k: first_col(rows, v) for k, v in aliases.items()}
    def baseline(k):
        c = colmap[k]
        if not c:
            return np.nan
        vals = pd.to_numeric(rows[c], errors="coerce").dropna()
        return float(vals.mean()) if len(vals) else np.nan

    tmean = tmean_in if tmean_in is not None else baseline("tmean")
    tmin = tmin_in if tmin_in is not None else baseline("tmin")
    tmax = tmax_in if tmax_in is not None else baseline("tmax")
    rain = rain_in if rain_in is not None else baseline("rain")
    print("\nClimate values used (district historical annual averages unless entered):")
    for name, value, unit in [("Mean temperature", tmean, "°C"), ("Minimum temperature", tmin, "°C"),
                              ("Maximum temperature", tmax, "°C"), ("Rainfall", rain, "mm")]:
        print(f"  {name}: {value:.2f} {unit}" if pd.notna(value) else f"  {name}: unavailable")

    hist = pd.read_parquet(HISTORY_FILE)
    state_c = first_col(hist, ["State_Name", "state"])
    district_c = first_col(hist, ["District_Name", "district"])
    crop_c = first_col(hist, ["Crop", "crop"])
    year_c = first_col(hist, ["Crop_Year", "year", "crop_year"])
    season_c = first_col(hist, ["Season", "season"])
    area_c = first_col(hist, ["Area", "area"])
    prod_c = first_col(hist, ["Production", "production"])
    if not all([state_c, district_c, crop_c, year_c, season_c, area_c, prod_c]):
        sys.exit("Historical dataset is missing required location/crop/year/season/area/production columns.")
    for key, col in [("_state", state_c), ("_district", district_c), ("_crop_key", crop_c), ("_season_key", season_c)]:
        hist[key] = hist[col].map(norm)
    local = hist[(hist["_state"] == sk) & (hist["_district"] == dk)].copy()
    for c in (year_c, area_c, prod_c):
        local[c] = pd.to_numeric(local[c], errors="coerce")
    local["yield_calc"] = local[prod_c] / local[area_c].where(local[area_c] > 0)
    local.loc[(local[prod_c] <= 0) | (local[area_c] <= 0), "yield_calc"] = np.nan
    valid = local[local["yield_calc"].notna() & local[year_c].notna()]

    metric_rows = []
    for crop_key, group in valid.groupby("_crop_key"):
        annual = group.groupby(year_c).agg(
            annual_yield=("yield_calc", "median"),
            annual_area=(area_c, "sum"),
            records=(prod_c, "count")
        ).reset_index().sort_values(year_c)
        years = annual[year_c].to_numpy(float)
        yield_vals = annual["annual_yield"].to_numpy(float)
        area_vals = annual["annual_area"].to_numpy(float)
        metric_rows.append({
            "_crop_key": crop_key,
            "historical_yield_median": float(np.nanmedian(yield_vals)),
            "yield_trend_per_year": float(np.polyfit(years, yield_vals, 1)[0]) if len(annual) >= 3 and len(np.unique(years)) >= 3 else np.nan,
            "historical_area_latest": float(area_vals[-1]),
            "area_trend_per_year": float(np.polyfit(years, area_vals, 1)[0]) if len(annual) >= 3 and len(np.unique(years)) >= 3 else np.nan,
            "historical_year_count": int(len(annual)),
            "local_record_count": int(len(group)),
        })
    metrics = pd.DataFrame(metric_rows, columns=["_crop_key", "historical_yield_median", "yield_trend_per_year",
                                                  "historical_area_latest", "area_trend_per_year",
                                                  "historical_year_count", "local_record_count"])
    catalog = catalog.merge(metrics, on="_crop_key", how="left")
    catalog["local_record_count"] = catalog["local_record_count"].fillna(0).astype(int)

    # Crop suitability against catalog reference ranges.
    catalog["temperature_mean_score"] = catalog.apply(lambda r: range_fit(tmean, r["temperature_min"], r["temperature_max"]), axis=1)
    catalog["temperature_min_score"] = catalog.apply(lambda r: range_fit(tmin, r["temperature_min"], r["temperature_max"]), axis=1)
    catalog["temperature_max_score"] = catalog.apply(lambda r: range_fit(tmax, r["temperature_min"], r["temperature_max"]), axis=1)
    catalog["rainfall_score"] = catalog.apply(lambda r: range_fit(rain, r["rainfall_min"], r["rainfall_max"]), axis=1)
    catalog["soil_ph_score"] = catalog.apply(lambda r: range_fit(soil_ph, r["soil_ph_min"], r["soil_ph_max"]), axis=1) if soil_ph is not None else np.nan

    # These inputs are recorded, but not scored until compatible units/requirements are verified.
    catalog["soil_n_score"] = np.nan
    catalog["soil_p_score"] = np.nan
    catalog["soil_k_score"] = np.nan
    catalog["growth_cycle_fit_score"] = np.nan
    catalog["irrigation_method_input"] = irrigation
    catalog["water_availability_input"] = water
    catalog["season_input"] = season
    catalog["soil_n_input"] = soil_n
    catalog["soil_p_input"] = soil_p
    catalog["soil_k_input"] = soil_k
    catalog["soil_ph_input"] = soil_ph

    catalog["climate_score"] = weighted_score(catalog, {
        "temperature_mean_score": .40, "temperature_min_score": .20,
        "temperature_max_score": .20, "rainfall_score": .20
    })
    catalog["suitability_score"] = weighted_score(catalog, {"climate_score": .80, "soil_ph_score": .20})
    evidence = np.log1p(catalog["local_record_count"])
    catalog["historical_evidence_score"] = evidence / evidence.max() * 100 if evidence.max() > 0 else 0.0
    catalog["season_positive_record_count"] = np.nan
    if season:
        local_season = local[(local["_season_key"] == norm(season)) & (local[prod_c] > 0) & (local[area_c] > 0)]
        counts = local_season.groupby("_crop_key").size().to_dict()
        catalog["season_positive_record_count"] = catalog["_crop_key"].map(counts).fillna(0).astype(int)
        se = np.log1p(catalog["season_positive_record_count"])
        catalog["season_evidence_score"] = se / se.max() * 100 if se.max() > 0 else 0.0
        catalog["final_score"] = .80 * catalog["suitability_score"].fillna(0) + .10 * catalog["historical_evidence_score"] + .10 * catalog["season_evidence_score"]
    else:
        catalog["season_evidence_score"] = np.nan
        catalog["final_score"] = .90 * catalog["suitability_score"].fillna(0) + .10 * catalog["historical_evidence_score"]


    # Use weather anomaly indicators as risk context, not as crop-specific risk scores.
    for col in ["hot_days_tmax_ge_35c", "cold_nights_tmin_lt_10c",
                "dry_days_spatial_mean", "heavy_rainfall_days_spatial_mean"]:
        if col in rows.columns:
            catalog[col] = pd.to_numeric(rows[col], errors="coerce").mean()
        else:
            catalog[col] = np.nan

    catalog["recommendation_explanation"] = catalog.apply(
        lambda r: "; ".join([
            f"mean-temp fit {r['temperature_mean_score']:.0f}/100" if pd.notna(r["temperature_mean_score"]) else "mean-temp unavailable",
            f"min-temp fit {r['temperature_min_score']:.0f}/100" if pd.notna(r["temperature_min_score"]) else "min-temp unavailable",
            f"max-temp fit {r['temperature_max_score']:.0f}/100" if pd.notna(r["temperature_max_score"]) else "max-temp unavailable",
            f"rainfall fit {r['rainfall_score']:.0f}/100" if pd.notna(r["rainfall_score"]) else "rainfall unavailable",
            f"soil-pH fit {r['soil_ph_score']:.0f}/100" if pd.notna(r["soil_ph_score"]) else "soil pH unavailable",
            f"{int(r['local_record_count'])} local historical records",
            "heuristic score, not a probability"
        ]), axis=1
    )
    catalog["score_type"] = "V4 heuristic; not probability"
    catalog["feature_limitations"] = (
        "NPK scores disabled pending unit/scale validation; duration fit requires growing-window data; "
        "irrigation/water are captured but not scored without verified crop-specific requirements; "
        "annual climate values may proxy seasonal conditions; cost estimates are not provided because validated crop/location cost data is unavailable."
    )

    output_cols = [
        "target_crop", "final_score", "suitability_score", "climate_score",
        "temperature_mean_score", "temperature_min_score", "temperature_max_score", "rainfall_score",
        "soil_ph_score", "soil_n_score", "soil_p_score", "soil_k_score",
        "growth_cycle_min", "growth_cycle_max", "growth_cycle_fit_score",
        "historical_yield_median", "yield_trend_per_year", "historical_area_latest",
        "area_trend_per_year", "historical_year_count", "local_record_count",
        "season_positive_record_count", "hot_days_tmax_ge_35c", "cold_nights_tmin_lt_10c",
        "dry_days_spatial_mean", "heavy_rainfall_days_spatial_mean",
        "season_input", "irrigation_method_input", "water_availability_input",
        "soil_n_input", "soil_p_input", "soil_k_input", "soil_ph_input",
        "recommendation_explanation", "feature_limitations", "score_type"
    ]
    output_cols = [c for c in output_cols if c in catalog.columns]
    result = catalog.sort_values("final_score", ascending=False, na_position="last")[output_cols].copy()
    result.insert(0, "rank", range(1, len(result) + 1))
    PROCESSED.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_FILE, index=False)

    audit = pd.DataFrame([
        ["State/district", "Used for joins", "Exact normalized keys"],
        ["Soil NPK", "Captured; not scored", "Confirm compatible units/scales and reshape soil data first"],
        ["Soil pH", "Scored if entered", "Compared to catalog range"],
        ["Mean/min/max temperature", "Scored when available", "District annual baseline unless user enters seasonal values"],
        ["Rainfall", "Scored when available", "District annual baseline unless user enters seasonal value"],
        ["Season", "Historical evidence", "Adds season-specific historical evidence; does not hard-filter crops because missing records do not prove unsuitability"],
        ["Irrigation/water", "Captured; not scored", "Need crop-specific water requirements"],
        ["Growth duration", "Reference only", "Need reliable growing-window duration to calculate fit"],
        ["Yield/area trends", "Derived", "From local historical records; at least 3 years for trend"],
        ["Weather anomalies", "Included as context", "Not yet weighted in final score"],
        ["Economics", "Not calculated", "Manual cost prompts removed; add sourced crop- and region-specific cost data before estimating costs"],
    ], columns=["feature_group", "status", "notes"])
    audit.to_csv(AUDIT_FILE, index=False)

    print("\nTOP 5 CROP RECOMMENDATIONS")
    summary_cols = [
        "rank", "target_crop", "final_score", "suitability_score",
        "historical_yield_median", "yield_trend_per_year"
    ]
    summary_cols = [c for c in summary_cols if c in result.columns]
    print(result[summary_cols].head(5).round(2).to_string(index=False))
    print("\nSaved:", OUTPUT_FILE)
    print("Feature audit:", AUDIT_FILE)
    print("Remember: rankings are heuristic, not probabilities or guaranteed yields.")
    print("Data note: NPK, irrigation, water availability and growth duration are not scored unless compatible crop-reference data is available.")
    print("Climate note: user-entered values are treated as growing-season inputs; district fallbacks are annual historical averages.")


if __name__ == "__main__":
    main()
