"""Farmer soil-test interpretation and 12-nutrient Soil Health Card regional context."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from .data_loader import load_soil_health_summary
from .preprocessing import resolve_district_scope


@lru_cache(maxsize=1)
def _shc_by_district() -> dict[tuple[str, str], pd.DataFrame]:
    summary = load_soil_health_summary()
    if summary.empty:
        return {}
    return {k: grp for k, grp in summary.groupby(["state_norm", "district_norm"], sort=False)}

# Standard Indian Soil Health Card threshold ranges (kg/ha for available N, P, K).
SHC_THRESHOLDS = {
    "nitrogen": (280.0, 560.0, "kg/ha"),
    "phosphorus": (10.0, 25.0, "kg/ha"),
    "potassium": (108.0, 280.0, "kg/ha"),
}

ALL_12_NUTRIENTS = (
    "Nitrogen", "Phosphorus", "Potassium", "Soil Ph",
    "Organic Carbon", "Electrical Conductivity",
    "Zinc", "Iron", "Copper", "Manganese", "Boron", "Sulphur",
)


def classify_ph(ph: float | None) -> str:
    if ph is None:
        return "Unavailable"
    if ph < 5.5:
        return "Acidic"
    if ph < 6.5:
        return "Slightly Acidic"
    if ph <= 7.5:
        return "Neutral"
    if ph <= 8.5:
        return "Moderately Alkaline"
    return "Alkaline"


def classify_npk(nutrient: str, value: float | None) -> str:
    if value is None or nutrient not in SHC_THRESHOLDS:
        return "Unavailable"
    lo, hi, _ = SHC_THRESHOLDS[nutrient]
    if value < lo:
        return "Low"
    if value <= hi:
        return "Medium"
    return "High"


def analyze_farmer_soil_test(
    ph: float | None = None,
    nitrogen: float | None = None,
    phosphorus: float | None = None,
    potassium: float | None = None,
    source: str = "Farmer soil test",
) -> dict:
    """Summarize farmer-entered soil measurements without substituting regional averages."""
    has_any = any(v is not None for v in (ph, nitrogen, phosphorus, potassium))
    if not has_any:
        return {
            "status": "unavailable",
            "source": None,
            "is_farmer_measurement": False,
            "ph": None,
            "ph_category": "Unavailable",
            "nitrogen": None,
            "nitrogen_category": "Unavailable",
            "phosphorus": None,
            "phosphorus_category": "Unavailable",
            "potassium": None,
            "potassium_category": "Unavailable",
            "completeness": 0.0,
        }
    provided = sum(v is not None for v in (ph, nitrogen, phosphorus, potassium))
    return {
        "status": "available",
        "source": source,
        "is_farmer_measurement": True,
        "ph": float(ph) if ph is not None else None,
        "ph_category": classify_ph(float(ph)) if ph is not None else "Unavailable",
        "nitrogen": float(nitrogen) if nitrogen is not None else None,
        "nitrogen_category": classify_npk("nitrogen", float(nitrogen)) if nitrogen is not None else "Unavailable",
        "phosphorus": float(phosphorus) if phosphorus is not None else None,
        "phosphorus_category": classify_npk("phosphorus", float(phosphorus)) if phosphorus is not None else "Unavailable",
        "potassium": float(potassium) if potassium is not None else None,
        "potassium_category": classify_npk("potassium", float(potassium)) if potassium is not None else "Unavailable",
        "completeness": round(provided / 4.0, 2),
    }


def analyze_district_shc(state_name: str, district_name: str, *, as_of_year: int | None = None) -> dict:
    """
    Build 12-nutrient district Soil Health Card summary from category sample counts.
    SHC survey years are 2023-24 and 2024-25; excluded when historical backtesting as_of_year <= 2022.
    """
    if as_of_year is not None and as_of_year <= 2022:
        return {
            "status": "excluded_temporal_cutoff",
            "value_is_concentration": False,
            "nutrients": {},
            "micronutrient_deficiencies": [],
            "note": "2023-25 Soil Health Card statistics are excluded from historical backtests <= 2022 to prevent leakage.",
        }

    scope = resolve_district_scope(state_name, district_name)
    if scope["match_status"] == "boundary_review":
        return {
            "status": "boundary_review_withheld",
            "value_is_concentration": False,
            "nutrients": {},
            "micronutrient_deficiencies": [],
            "note": f"{district_name} underwent administrative boundary changes; parent SHC stats are not borrowed.",
        }

    by_dist = _shc_by_district()
    if not by_dist:
        return {"status": "unavailable", "value_is_concentration": False, "nutrients": {}, "micronutrient_deficiencies": []}

    parts = [
        by_dist[(s_k, d_k)]
        for s_k in scope["state_candidates"]
        for d_k in scope["district_candidates"]
        if (s_k, d_k) in by_dist
    ]
    if not parts:
        return {
            "status": "unavailable",
            "value_is_concentration": False,
            "nutrients": {},
            "micronutrient_deficiencies": [],
            "note": "No Soil Health Card category summary matched this district.",
        }
    sub = pd.concat(parts, ignore_index=True)

    latest_year = sorted(sub["year"].dropna().unique())[-1]
    year_sub = sub[sub["year"] == latest_year]

    nutrients: dict[str, dict] = {}
    deficiencies: list[str] = []
    saline_pct = None
    ph_dist: dict[str, float] = {}

    for nutrient, group in year_sub.groupby("nutrient_name"):
        valid_rows = group[group["total_category_counts"] > 0]
        if valid_rows.empty:
            continue
        total_samples = int(valid_rows["total_category_counts"].max())
        shares = {
            str(r["nutrient_level"]): round(float(r["category_percent"]), 1)
            for _, r in valid_rows.iterrows()
        }
        dominant_row = valid_rows.sort_values("category_percent", ascending=False).iloc[0]
        dominant = str(dominant_row["nutrient_level"])
        dom_pct = round(float(dominant_row["category_percent"]), 1)
        nutrients[str(nutrient)] = {
            "dominant_category": dominant,
            "dominant_percent": dom_pct,
            "sample_count": total_samples,
            "category_shares_pct": shares,
            "year": str(latest_year),
            "value_is_concentration": False,
        }
        if nutrient in ("Zinc", "Iron", "Copper", "Manganese", "Boron", "Sulphur"):
            if dominant == "Deficient" or shares.get("Deficient", 0.0) >= 40.0:
                deficiencies.append(f"{nutrient} ({shares.get('Deficient', dom_pct):.0f}% deficient samples)")
        if nutrient == "Electrical Conductivity":
            saline_pct = shares.get("Saline", 0.0)
        if nutrient == "Soil Ph":
            ph_dist = shares

    coverage_ratio = round(len(nutrients) / len(ALL_12_NUTRIENTS), 2)
    return {
        "status": "available" if nutrients else "unavailable",
        "survey_year": str(latest_year),
        "value_is_concentration": False,
        "nutrient_count": len(nutrients),
        "coverage_ratio": coverage_ratio,
        "nutrients": nutrients,
        "micronutrient_deficiencies": deficiencies,
        "saline_share_pct": saline_pct,
        "ph_distribution_pct": ph_dist,
        "note": (
            f"District Soil Health Card sample distribution ({latest_year}, {len(nutrients)}/12 nutrients). "
            "Represents share of tested soil samples per category, not an individual plot lab measurement."
        ),
    }


def score_soil_suitability(
    crop: dict,
    farmer_soil: dict,
    district_shc: dict,
) -> dict:
    """
    Score soil suitability (0-100) using farmer measurements first when available,
    returning explicit provenance and SHC risk advisories without fabricating NPK concentrations.
    """
    ph_min, ph_max = float(crop["ph_min"]), float(crop["ph_max"])
    farmer_ph = farmer_soil.get("ph")
    shc_notes: list[str] = []

    if farmer_ph is not None:
        if ph_min <= farmer_ph <= ph_max:
            mid = (ph_min + ph_max) / 2.0
            half = max((ph_max - ph_min) / 2.0, 0.25)
            ph_score = 100.0 - 15.0 * abs(farmer_ph - mid) / half
            ph_status = "optimal"
        else:
            gap = (ph_min - farmer_ph) if farmer_ph < ph_min else (farmer_ph - ph_max)
            width = max(ph_max - ph_min, 0.5)
            ph_score = max(0.0, 80.0 - 80.0 * (gap / width))
            ph_status = "acidic_mismatch" if farmer_ph < ph_min else "alkaline_mismatch"
        soil_score = round(float(np.clip(ph_score, 0.0, 100.0)), 2)
        provenance = "farmer_soil_test"
    elif district_shc.get("status") == "available" and district_shc.get("ph_distribution_pct"):
        # Infer soft regional pH alignment probability from Acidic / Neutral / Alkaline sample shares
        ph_dist = district_shc["ph_distribution_pct"]
        acid_share = ph_dist.get("Acidic", 0.0) / 100.0
        neut_share = ph_dist.get("Neutral", 0.0) / 100.0
        alk_share = ph_dist.get("Alkaline", 0.0) / 100.0
        supports_acid = 1.0 if ph_min < 6.0 else 0.35
        supports_neut = 1.0 if (ph_min <= 7.5 and ph_max >= 6.0) else 0.45
        supports_alk = 1.0 if ph_max > 7.5 else 0.35
        regional_ph_fit = 100.0 * (acid_share * supports_acid + neut_share * supports_neut + alk_share * supports_alk)
        soil_score = round(float(np.clip(regional_ph_fit, 20.0, 92.0)), 2)
        ph_status = "regional_shc_distribution"
        provenance = "district_shc_context"
    else:
        soil_score = None
        ph_status = "unavailable"
        provenance = "unavailable"

    if district_shc.get("saline_share_pct") and district_shc["saline_share_pct"] >= 15.0:
        shc_notes.append(f"Salinity watch: {district_shc['saline_share_pct']:.0f}% SHC district samples marked Saline.")
    if district_shc.get("micronutrient_deficiencies"):
        shc_notes.append(
            "Regional micronutrient gaps reported: " + ", ".join(district_shc["micronutrient_deficiencies"][:3])
        )

    return {
        "soil_score": soil_score,
        "ph_status": ph_status,
        "provenance": provenance,
        "shc_notes": shc_notes,
        "eligible": False if (farmer_ph is not None and (farmer_ph < ph_min - 1.0 or farmer_ph > ph_max + 1.0)) else True,
    }
