"""Scoped administrative, Soil Health Card, history, and climate evidence."""

from datetime import date
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import pandas as pd

from .catalog import CATALOG_PATH, DATA, NUTRIENTS, alias_index, finite, key

SOURCE_DIR = Path(__file__).with_name("data")
PROCESSED = DATA / "processed"
HISTORY_PATH = PROCESSED / "crop_climate_integrated_2000_2015.parquet"
CLIMATE_PATH = PROCESSED / "district_climate_features_weighted_2000_2024.parquet"
SOIL_MASTER = {
    "district": "agronexus_district_soil_master_v3.csv",
    "village": "agronexus_village_soil_master_v4.csv",
}
SEASON_PERIOD = {"kharif": "monsoon", "rabi": "winter", "summer": "pre_monsoon", "autumn": "post_monsoon"}


@lru_cache(maxsize=12)
def file_sha256(path):
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def season_key(value):
    normalized = key(value)
    return "summer" if normalized == "zaid" else normalized


@lru_cache(maxsize=1)
def crosswalk():
    return json.loads((SOURCE_DIR / "district_crosswalk.json").read_text(encoding="utf-8"))


def district_identity(state, district, as_of=None):
    """Return allowed archive names and the first fully comparable calendar year."""
    as_of = as_of or date.today()
    matches = [
        entry for entry in crosswalk()["entries"]
        if key(entry["state"]) == key(state) and date.fromisoformat(entry["effective_date"]) <= as_of
        and (key(entry["current"]) == key(district)
             or (entry["change"] == "rename" and key(district) in map(key, entry["historical"])))
    ]
    changes = [entry for entry in matches if entry["change"] != "rename"]
    names = [entry["current"] for entry in matches if entry["change"] == "rename"] or [district]
    names += [name for entry in matches if entry["change"] == "rename" for name in entry["historical"]]
    return {
        "district_names": list(dict.fromkeys(names)),
        "changes": matches,
        "first_comparable_year": max((int(entry["effective_date"][:4]) + 1 for entry in changes), default=None),
        "match_type": "boundary_review" if changes else "rename" if matches else "name",
        "archive_mapping_confidence": "ambiguous" if changes else "documented_rename" if matches else "name_only",
    }


@lru_cache(maxsize=2)
def soil_master(level):
    path = SOURCE_DIR / SOIL_MASTER[level]
    if not path.is_file():
        return pd.DataFrame(columns=["state_name", "district_name", "block_name", "village_name"])
    frame = pd.read_csv(path, low_memory=False, dtype=str)
    for name in ("state", "district", "block", "village"):
        field = f"{name}_name"
        if field in frame:
            frame[f"_{name}"] = frame[field].fillna("").map(key)
    return frame


def named_scope(frame, state, districts=None):
    if frame.empty:
        return frame
    scoped = frame[frame["_state"] == key(state)]
    if districts:
        scoped = scoped[scoped["_district"].isin([key(name) for name in districts])]
    return scoped


def _names(rows, field):
    return sorted(set(rows[field].dropna().str.strip()) - {""}, key=str.casefold)


def locations(state=None, district=None, block=None):
    village_rows = soil_master("village")
    district_rows = soil_master("district")
    history = history_data()
    states = set(_names(village_rows, "state_name")) | set(_names(district_rows, "state_name"))
    states |= set(history["State_Name"].str.strip().dropna())
    scoped = named_scope(village_rows, state)
    by_state = named_scope(district_rows, state)
    districts = _names(scoped, "district_name") + _names(by_state, "district_name")
    identity = district_identity(state, district)
    current = {}
    for name in districts:
        display = district_identity(state, name)["district_names"][0]
        current.setdefault(key(display), display)
    for entry in crosswalk()["entries"]:
        if key(entry["state"]) == key(state) and date.fromisoformat(entry["effective_date"]) <= date.today():
            current.setdefault(key(entry["current"]), entry["current"])
    for source_name in history.loc[history["_state"] == key(state), "District_Name"].dropna().unique():
        source_identity = district_identity(state, source_name)
        display = source_identity["district_names"][0]
        current.setdefault(key(display), display.title() if display.isupper() else display)
    district_villages = named_scope(scoped, state, identity["district_names"]) if district else scoped.iloc[:0]
    block_villages = (
        district_villages[district_villages["_block"] == key(block)]
        if block and not district_villages.empty else district_villages
    )
    return {
        "states": sorted(states, key=str.casefold),
        "districts": sorted(current.values(), key=str.casefold),
        "blocks": _names(district_villages, "block_name"),
        "villages": _names(block_villages, "village_name"),
        "hierarchy_source": "Soil Health Card masters with archive-only state/district options",
    }


def _category_profile(rows, level):
    if len(rows) != 1:
        return {}
    row = rows.iloc[0]
    profile = {}
    for nutrient in (*NUTRIENTS, "pH"):
        status = row.get(f"{nutrient}_level")
        quality = row.get(f"{nutrient}_data_quality")
        if not isinstance(status, str) or quality != "Usable" or status in {"Tie", "Unavailable", "Unknown"}:
            continue
        if nutrient != "pH" and status not in {"Low", "Medium", "High"}:
            continue
        profile[nutrient] = {
            "status": status, "quality": quality, "scope": level, "source": SOIL_MASTER[level],
            "value_is_concentration": False,
            "dominant_category_percent": finite(row.get(f"{nutrient}_dominance_pct")),
            "sample_count": finite(row.get(f"{nutrient}_row_count")),
        }
    return profile


def soil_categories(state, district, village=None, block=None):
    identity = district_identity(state, district)
    district_names = identity["district_names"]
    district_rows = named_scope(soil_master("district"), state, district_names)
    villages = named_scope(soil_master("village"), state, district_names)
    if not villages.empty and block:
        villages = villages[villages["_block"] == key(block)]
    if not villages.empty:
        villages = villages[villages["_village"] == key(village)]
    local = _category_profile(villages, "village")
    regional = _category_profile(district_rows, "district")
    measurements = {**regional, **local}
    note = "Soil Health Card categories describe local samples. A plot test is needed for crop-specific nutrient advice."
    return {
        "status": "available" if measurements else "unavailable",
        "village_match": "ambiguous" if len(villages) > 1 else "exact" if len(villages) == 1 else "unavailable",
        "village_blocks": _names(villages, "block_name"),
        "district_match": len(district_rows) == 1,
        "measurements": measurements,
        "soil_measurements": measurements,
        "n_status": measurements.get("N", {}).get("status", "Unavailable"),
        "p_status": measurements.get("P", {}).get("status", "Unavailable"),
        "k_status": measurements.get("K", {}).get("status", "Unavailable"),
        "ph_status": measurements.get("pH", {}).get("status", "Unavailable"),
        "source_hashes": {
            SOIL_MASTER[level]: file_sha256(SOURCE_DIR / SOIL_MASTER[level])
            for level, profile in (("district", regional), ("village", local)) if profile
        },
        "note": note,
        "soil_value_note": note,
    }


@lru_cache(maxsize=1)
def history_data():
    columns = ["State_Name", "District_Name", "Crop_Year", "Season", "Crop", "Area", "Production"]
    raw = DATA / "crop_production_history.csv"
    if raw.is_file():
        frame = pd.read_csv(raw, usecols=columns)
    elif HISTORY_PATH.is_file():
        frame = pd.read_parquet(HISTORY_PATH, columns=columns)
    else:
        frame = pd.DataFrame(columns=columns)
    total = len(frame)
    exact_duplicates = int(frame.duplicated().sum())
    frame = frame.drop_duplicates().dropna(subset=["State_Name", "District_Name", "Crop_Year", "Season", "Crop"]).copy()
    frame["_state"] = frame["State_Name"].map(key)
    frame["_district"] = frame["District_Name"].map(key)
    frame["_crop"] = (
        frame["Crop"].map(key).map(alias_index())
        if not frame.empty and CATALOG_PATH.is_file()
        else None
    )
    frame["_season"] = frame["Season"].map(season_key)
    frame["Crop_Year"] = pd.to_numeric(frame["Crop_Year"], errors="coerce")
    frame["Area"] = pd.to_numeric(frame["Area"], errors="coerce")
    frame["Production"] = pd.to_numeric(frame["Production"], errors="coerce")
    quality = {
        "total_rows": total, "exact_duplicate_rows": exact_duplicates,
        "missing_location_crop_season_or_year": total - exact_duplicates - len(frame),
        "invalid_area_rows": int((~frame["Area"].map(lambda value: (finite(value) or 0) > 0)).sum()),
        "negative_production_rows": int((frame["Production"] < 0).sum()),
        "missing_production_rows": int(frame["Production"].isna().sum()),
        "unmapped_crop_rows": int(frame["_crop"].isna().sum()),
    }
    frame = frame[frame["Crop_Year"].between(1900, 2100) & frame["Area"].map(lambda value: (finite(value) or 0) > 0)]
    source = raw if raw.is_file() else HISTORY_PATH
    frame.attrs["source"] = source.name if source.is_file() else None
    frame.attrs["sha256"] = file_sha256(source)
    frame.attrs["quality"] = {**quality, "usable_occurrence_rows": len(frame),
                              "year_range": [int(frame["Crop_Year"].min()), int(frame["Crop_Year"].max())] if len(frame) else None,
                              "district_count": len(frame[["_state", "_district"]].drop_duplicates()),
                              "state_count": frame["_state"].nunique()}
    return frame


def historical_context(state, identity, season, year):
    frame = history_data()
    local = named_scope(frame, state, identity["district_names"])
    local = local[local["Crop_Year"] < year]
    original_names = sorted(set(local["District_Name"]))
    first_year = identity["first_comparable_year"]
    if first_year is not None:
        local = local[local["Crop_Year"] >= first_year]
    if season:
        local = local[local["_season"] == season_key(season)]
    years = sorted(int(value) for value in local["Crop_Year"].unique())
    recent = years[-10:]
    observations = local[local["Crop_Year"].isin(recent)].dropna(subset=["_crop"])
    crop_years = {
        crop: sorted(int(value) for value in rows["Crop_Year"].unique())
        for crop, rows in observations.groupby("_crop")
    }
    return {
        "source": frame.attrs["source"], "rows": len(local), "original_district_names": original_names,
        "source_sha256": frame.attrs["sha256"], "data_quality": frame.attrs["quality"],
        "years_covered": years, "ranking_years": recent, "crop_years": crop_years,
        "latest_year": max(years, default=None), "crops_recorded": int(local["_crop"].nunique()),
        "physical_yield_status": "withheld_unverified_crop_production_units",
        "production_status": "withheld_unverified_crop_production_units",
        "area_status": "withheld_pending_area_unit_verification",
        "interpretation": "Positive-area reporting is evidence of cultivation. Seasonal archive frequency does not measure success or yield stability.",
    }


@lru_cache(maxsize=1)
def _climate_data():
    if not CLIMATE_PATH.is_file():
        return pd.DataFrame()
    frame = pd.read_parquet(CLIMATE_PATH)
    frame["_state"] = frame["state_key"].map(key)
    frame["_district"] = frame["district_key"].map(key)
    return frame


def historical_climate(state, identity, season, year):
    rows = named_scope(_climate_data(), state, identity["district_names"])
    if not rows.empty:
        rows = rows[rows["year"] < year]
    if identity["first_comparable_year"] is not None:
        # Calendar filtering alone cannot reconstruct the district boundary used by this grid product.
        rows = rows.iloc[:0]
    signal = {"status": "unavailable", "source": None, "seasonal_temperature_c": None,
              "seasonal_temperature_years": 0, "year_range": None, "annual_exposure": {}}
    if rows.empty:
        return signal
    rows = rows.sort_values("year").drop_duplicates("year", keep=False)
    period = SEASON_PERIOD.get(season_key(season))
    if period:
        thermal = rows[(rows["year"] >= year - 15) & (rows[f"{period}_coverage"] >= 0.8)]
        thermal = thermal[[f"{period}_tmin_mean_c", f"{period}_tmax_mean_c"]].dropna()
        signal["seasonal_temperature_years"] = len(thermal)
        if len(thermal) >= 5:
            signal["seasonal_temperature_c"] = finite(thermal.mean(axis=1).median())
    annual = rows[rows["valid_day_fraction"] >= 0.8]
    exposure = {
        "annual_mean_temperature_c": "annual_tmean_est_c",
        "annual_mean_min_temperature_c": "annual_tmin_mean_c",
        "annual_mean_max_temperature_c": "annual_tmax_mean_c",
        "hot_days_ge_35c": "hot_days_tmax_ge_35c",
        "cold_nights_lt_10c": "cold_nights_tmin_lt_10c",
        "dry_days": "dry_days_spatial_mean",
        "heavy_rain_days": "heavy_rainfall_days_spatial_mean",
        "annual_rainfall_mm": "annual_rainfall_mm_spatial_mean",
        "monsoon_rainfall_mm": "monsoon_rainfall_mm_spatial_mean",
    }
    signal["annual_exposure"] = {}
    for label, column in exposure.items():
        series = annual.set_index("year")[column].dropna()
        values = series.astype(float)
        if len(values) >= 5:
            x = values.index.to_series().astype(float)
            deviation = x - x.mean()
            slope = finite((deviation * (values - values.mean())).sum() / (deviation ** 2).sum()) if len(values) >= 10 else None
            baseline = values[values.index <= 2014]
            signal["annual_exposure"][label] = {
                "median": finite(values.median()), "years": len(values), "sample_sd": finite(values.std()),
                "trend_per_decade": None if slope is None else slope * 10,
                "latest_year": int(values.index[-1]),
                "latest_anomaly_vs_2000_2014": finite(values.iloc[-1] - baseline.mean()) if len(baseline) >= 5 and values.index[-1] > 2014 else None,
            }
    signal["year_range"] = [int(rows["year"].min()), int(rows["year"].max())] if not rows.empty else None
    signal["status"] = "available" if signal["seasonal_temperature_c"] is not None or signal["annual_exposure"] else "unavailable"
    signal["source"] = CLIMATE_PATH.name if signal["status"] == "available" else None
    signal["sha256"] = file_sha256(CLIMATE_PATH) if signal["source"] else None
    signal["mean_temperature_record_completeness"] = finite(rows["valid_day_fraction"].mean())
    signal["season_proxy"] = period
    return signal
