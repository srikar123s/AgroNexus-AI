"""Canonical identifiers and evidence semantics for the source crop workbook."""

from functools import lru_cache
import math
from pathlib import Path
import re

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CATALOG_PATH = DATA / "agronexus_ecocrop_final_82_crops_with_npk1.csv.xlsx"
CATALOG_VERSION = "ecocrop-project-79-v1"
NUTRIENTS = ("N", "P", "K")
ALIASES = {
    "Arhar/Tur": ("Pigeon pea", "Toor"),
    "Bajra": ("Pearl millet",),
    "Bhindi": ("Okra",),
    "Brinjal": ("Eggplant", "Aubergine"),
    "Colocosia": ("Colocasia",),
    "Drum Stick": ("Drumstick", "Moringa"),
    "Gram": ("Chickpea",),
    "Guar seed": ("Cluster bean",),
    "Jowar": ("Sorghum",),
    "Moong(Green Gram)": ("Moong", "Mung bean", "Green gram"),
    "Rice": ("Rice (Paddy)",),
    "Pome Granet": ("Pomegranate",),
    "Pump Kin": ("Pumpkin",),
    "Ragi": ("Finger millet",),
    "Redish": ("Radish",),
    "Ribed Guard": ("Ridge gourd",),
    "Sapota": ("Sapodilla",),
    "Sesamum": ("Sesame",),
    "Snak Guard": ("Snake gourd",),
    "Soyabean": ("Soybean",),
}
# Keep all source records and collapse reviewed crop identities for ranking.
CANONICAL_NAMES = {"Paddy": "Rice", "Urad": "Blackgram", "Masoor": "Lentil", "Kapas": "Cotton(lint)"}
OVERLAPS = (("Paddy", "Rice"), ("Blackgram", "Urad"), ("Lentil", "Masoor"),
            ("Cotton(lint)", "Kapas"), ("Jute", "Jute & mesta"))
DISPLAY = {
    "Colocosia": "Colocasia", "Cotton(lint)": "Cotton", "Pome Granet": "Pomegranate", "Pump Kin": "Pumpkin",
    "Redish": "Radish", "Ribed Guard": "Ridge gourd", "Snak Guard": "Snake gourd",
    "Soyabean": "Soybean", "Water Melon": "Watermelon",
}
RANGES = {
    "temperature": ("temperature", "°C", "temperature statistic unspecified"),
    "rainfall": ("rainfall", "mm", "accumulation period unspecified"),
    "soil_ph": ("soil_ph", "pH", "soil pH"),
    "duration": ("growth_cycle", "days", "growing duration"),
}


def key(value):
    return re.sub(r"[^a-z0-9]", "", str(value).casefold()) if value is not None else ""


def finite(value):
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return numeric if math.isfinite(numeric) else None


@lru_cache(maxsize=1)
def catalog():
    frame = pd.read_excel(CATALOG_PATH)
    records = []
    for row in frame.to_dict("records"):
        name = str(row["target_crop"]).strip()
        ranges = {}
        for field, (prefix, unit, basis) in RANGES.items():
            lo, hi = (finite(row[f"{prefix}_{bound}"]) for bound in ("min", "max"))
            if lo is None or hi is None or lo > hi or (field == "soil_ph" and not 0 <= lo <= hi <= 14):
                raise ValueError(f"Invalid {field} range for {name}")
            ranges[field] = {"min": lo, "max": hi, "unit": unit, "basis": basis}
        reference = {nutrient: finite(row[f"{nutrient}_mean"]) for nutrient in NUTRIENTS}
        if any(value is None or value < 0 for value in reference.values()):
            raise ValueError(f"Invalid archived NPK entries for {name}")
        tomato = name == "Tomato"
        records.append({
            "catalog_entry_id": key(name),
            "crop_id": key(CANONICAL_NAMES.get(name, name)),
            "source_name": name,
            "display_name": DISPLAY.get(name, name),
            "aliases": list(ALIASES.get(name, ())),
            "overlapping_source_entries": [other for group in OVERLAPS if name in group for other in group if other != name],
            "scientific_name": "Solanum lycopersicum" if tomato else None,
            "family": "Solanaceae" if tomato else None,
            "crop_type": "vegetable" if tomato else None,
            "taxonomy_source": "https://powo.science.kew.org/taxon/urn:lsid:ipni.org:names:316947-2" if tomato else None,
            "regional_seasons": None,
            "ranges": ranges,
            "nutrient_reference": {
                "status": "unverified_units_and_basis",
                "archived_values": reference,
                "unit": None, "basis": None, "method": None, "source": CATALOG_PATH.name,
            },
            "verified_soil_nutrient_ranges": {},
            "indicative_crop_water_need": {
                "min": 400, "max": 800, "unit": "mm", "basis": "total growing period",
                "source": "https://www.fao.org/4/s2022e/s2022e07.htm",
            } if tomato else None,
            "irrigation_compatibility": None,
            "rankable": name not in CANONICAL_NAMES and name != "Jute & mesta",
            "source_reliability": "project_workbook_with_partial_field_provenance",
            "source": CATALOG_PATH.name,
        })
    if len(records) != 79 or len({row["catalog_entry_id"] for row in records}) != 79:
        raise ValueError("Expected 79 distinct source crop records")
    return tuple(records)


@lru_cache(maxsize=1)
def alias_index():
    index = {}
    for crop in catalog():
        if crop["source_name"] == "Jute & mesta":
            continue
        for name in [crop["source_name"], crop["display_name"], *crop["aliases"]]:
            if index.setdefault(key(name), crop["crop_id"]) != crop["crop_id"]:
                raise ValueError(f"Ambiguous crop alias {name}")
    return index


def catalog_summary():
    crops = catalog()
    return {
        "version": CATALOG_VERSION,
        "source": CATALOG_PATH.name,
        "records": len(crops),
        "rankable_crops": sum(row["rankable"] for row in crops),
        "checks": {"unique_catalog_entry_ids": True, "alias_keys": len(alias_index()), "valid_ranges": True,
                   "numeric_npk_fields_present": len(crops), "verified_npk_requirements": 0},
        "entries_with_taxonomy": sum(crop["scientific_name"] is not None for crop in crops),
    }
