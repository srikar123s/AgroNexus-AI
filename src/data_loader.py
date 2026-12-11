"""Cached dataset loaders preserving raw data integrity and unit boundaries."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from backend.crop_recommendation.catalog import alias_index, catalog, key
from .preprocessing import clean_production_frame, norm_key, norm_state

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models" / "crop_recommender"
REPORTS_DIR = ROOT / "reports"

CATALOG_PATH = DATA_DIR / "agronexus_ecocrop_final_82_crops_with_npk1.csv.xlsx"
RAW_HISTORY_PATH = DATA_DIR / "crop_production_history.csv"
INTEGRATED_HISTORY_PATH = PROCESSED_DIR / "crop_climate_integrated_2000_2015.parquet"
CLIMATE_WEIGHTED_PATH = PROCESSED_DIR / "district_climate_features_weighted_2000_2024.parquet"
CLIMATE_1DEG_PATH = PROCESSED_DIR / "climate_features_1deg_2000_2024.parquet"
SHC_SUMMARY_PATH = PROCESSED_DIR / "soil_category_summary.csv"
LEGACY_SHC_DISTRICT_PATH = ROOT / "backend" / "crop_recommendation" / "data" / "agronexus_district_soil_master_v3.csv"
LEGACY_SHC_VILLAGE_PATH = ROOT / "backend" / "crop_recommendation" / "data" / "agronexus_village_soil_master_v4.csv"
LEGACY_CROP_DATASET_PATH = ROOT / "backend" / "crop_recommendation" / "data" / "Crop recommendation dataset.csv"
RAW_SOIL_PATH = DATA_DIR / "soil-nutrient-analysis.csv"


@lru_cache(maxsize=1)
def load_crop_catalog() -> tuple[dict, ...]:
    """Return canonical rankable catalog entries from the 79-crop EcoCrop workbook."""
    return tuple(c for c in catalog() if c["rankable"])


@lru_cache(maxsize=1)
def load_catalog_frame() -> pd.DataFrame:
    """Tabular DataFrame representation of the canonical 74 rankable crops."""
    rows = []
    for c in load_crop_catalog():
        r = c["ranges"]
        rows.append({
            "crop_id": c["crop_id"],
            "crop_name": c["display_name"],
            "source_name": c["source_name"],
            "temp_min": float(r["temperature"]["min"]),
            "temp_max": float(r["temperature"]["max"]),
            "rain_min": float(r["rainfall"]["min"]),
            "rain_max": float(r["rainfall"]["max"]),
            "ph_min": float(r["soil_ph"]["min"]),
            "ph_max": float(r["soil_ph"]["max"]),
            "duration_min": float(r["duration"]["min"]),
            "duration_max": float(r["duration"]["max"]),
            "water_need_json": c["indicative_crop_water_need"],
        })
    return pd.DataFrame(rows)


@lru_cache(maxsize=1)
def load_production_history() -> pd.DataFrame:
    """Load cleaned crop cultivation & production history mapped to canonical crop_ids."""
    cols = ["State_Name", "District_Name", "Crop_Year", "Season", "Crop", "Area", "Production"]
    if RAW_HISTORY_PATH.is_file():
        raw = pd.read_csv(RAW_HISTORY_PATH, usecols=cols)
    elif INTEGRATED_HISTORY_PATH.is_file():
        raw = pd.read_parquet(INTEGRATED_HISTORY_PATH, columns=cols)
    else:
        return pd.DataFrame(columns=[*cols, "state_key", "district_key", "season_key", "crop_id", "yield_ratio"])

    cleaned = clean_production_frame(raw)
    aliases = alias_index()
    cleaned["crop_id"] = cleaned["Crop"].map(key).map(aliases)
    return cleaned


@lru_cache(maxsize=1)
def load_district_climate() -> pd.DataFrame:
    """Load weighted India district climate archive (2000-2024)."""
    if not CLIMATE_WEIGHTED_PATH.is_file():
        return pd.DataFrame()
    df = pd.read_parquet(CLIMATE_WEIGHTED_PATH).copy()
    df["state_norm"] = df["state_key"].map(norm_state)
    df["district_norm"] = df["district_key"].map(norm_key)
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    return df


@lru_cache(maxsize=1)
def load_soil_health_summary() -> pd.DataFrame:
    """Load chunk-aggregated 12-nutrient SHC summary (32 states, 738 districts, 2023-24 & 2024-25)."""
    if not SHC_SUMMARY_PATH.is_file():
        return pd.DataFrame()
    df = pd.read_csv(SHC_SUMMARY_PATH).copy()
    df["state_norm"] = df["state_key"].map(norm_state)
    df["district_norm"] = df["district_key"].map(norm_key)
    return df
