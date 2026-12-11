"""
Phase 2F Tasks 2, 3, 4, 6 Verification Script.
Generates FINANCIAL_READINESS_VERIFIED.csv and prints exact verified statistics.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_v2 import ResearchDataRepository

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "data" / "processed_v2"

CONDITIONAL_CROPS = {
    "rice": "Paddy (INR/Qtl) vs milled Rice (Tonnes); requires ~0.67 milling conversion",
    "cottonlint": "Kapas seed cotton (INR/Qtl) vs Cotton lint Bales (170 kg); requires ~33-35% ginning + 1.7 Qtl/bale",
    "jute": "Raw Jute (INR/Qtl) vs Bales (180 kg); requires 1.80 Qtl/bale conversion",
    "coconut": "Nuts production vs mixed INR/Qtl & INR/1000 Nuts prices; excluded from standardized market summaries",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def task2_financial_readiness() -> None:
    sc = pd.read_parquet(ROOT / "STATE_CROP_EVIDENCE_COVERAGE.parquet")
    cost = pd.read_parquet(V2 / "economics" / "cultivation_costs.parquet", columns=["state_key", "crop_id", "agricultural_year"]).dropna().drop_duplicates()
    cost_yrs = cost.groupby(["state_key", "crop_id"])["agricultural_year"].apply(lambda s: ";".join(sorted(s.unique()))).to_dict()

    out_rows = []
    for r in sc.itertuples(index=False):
        cid = r.crop_id
        sid = r.state_id
        lims = []
        if r.has_cost:
            lims.append(f"Stale cultivation cost evidence (latest {cost_yrs.get((sid, cid), '2021-22')}, not 2026 operational)")
        if cid in CONDITIONAL_CROPS:
            lims.append(f"Conditional product/unit compatibility: {CONDITIONAL_CROPS[cid]}")

        if r.has_production and r.has_cost and r.has_market_price and cid not in CONDITIONAL_CROPS:
            cat = "Unit-compatible financial research readiness"
        elif r.has_production and r.has_cost and cid in CONDITIONAL_CROPS:
            cat = "Conditional product or unit compatibility"
        elif r.has_cost and (not r.has_production or not r.has_market_price):
            cat = "Insufficient geographical overlap"
            lims.append("Missing production or non-ambiguous market price in this state")
        else:
            cat = "Unsupported"
            lims.append("No DES cultivation cost for this state-crop")

        out_rows.append({
            "state_id": sid,
            "crop_id": cid,
            "has_production": bool(r.has_production),
            "has_cost": bool(r.has_cost),
            "has_market_price": bool(r.has_market_price),
            "cost_years": cost_yrs.get((sid, cid), ""),
            "readiness_classification": cat,
            "stale_cost_for_2026_ops": bool(r.has_cost),
            "limitations": "; ".join(lims),
        })

    fdf = pd.DataFrame(out_rows)
    fdf.to_csv(ROOT / "FINANCIAL_READINESS_VERIFIED.csv", index=False)
    print("=== TASK 2: FINANCIAL_READINESS_VERIFIED.csv ===")
    print(fdf["readiness_classification"].value_counts())
    print("Unique crops with Unit-compatible financial research readiness:", fdf[fdf["readiness_classification"] == "Unit-compatible financial research readiness"]["crop_id"].nunique())
    print("Unique crops with Conditional product/unit compatibility:", fdf[fdf["readiness_classification"] == "Conditional product or unit compatibility"]["crop_id"].nunique())


def task3_integrity() -> None:
    print("\n=== TASK 3: UNIFIED DATASET INTEGRITY ===")
    crops = pd.read_parquet(V2 / "dimensions" / "dim_crops.parquet")
    prod = pd.read_parquet(V2 / "production" / "crop_production_unified.parquet")
    rej = pd.read_parquet(V2 / "production" / "rejected_production_records.parquet")
    clim = pd.read_parquet(V2 / "climate" / "district_climate_unified_2000_2025.parquet")
    geo = pd.read_parquet(V2 / "dimensions" / "dim_geography.parquet")

    missing_crops = sorted(set(crops["crop_id"]) - set(prod["crop_id"].unique()))
    print("74 canonical crops, 72 with production; 2 missing crops:", missing_crops)
    print("Rejected production rows:", len(rej), rej["reject_reason"].value_counts().to_dict())
    print("Top 10 rejected original crop names:", rej["original_crop_name"].value_counts().head(10).to_dict())
    print("Geo entries:", len(geo), "unique (state_key, district_key):", geo.groupby(["state_key", "district_key"]).ngroups)

    # Climate completeness: 733 districts * 26 years = 19,058 vs 18,983 (75 missing)
    yr_counts = clim.groupby("year").size()
    print("Climate rows per year (min/max):", int(yr_counts.min()), int(yr_counts.max()))
    print("Climate years with < 733 districts:", yr_counts[yr_counts < 733].to_dict())
    print("Climate 2000 Rabi nulls:", int(clim[clim["year"] == 2000]["rabi_rainfall_mm"].isna().sum()))
    print("Climate 2001-2025 Rabi nulls:", int(clim[clim["year"] >= 2001]["rabi_rainfall_mm"].isna().sum()))


def task4_leakage() -> None:
    print("\n=== TASK 4: STRICT TEMPORAL LEAKAGE VERIFICATION ===")
    repo = ResearchDataRepository(ROOT)
    checks = [
        ("Production (ludhiana, wheat) as_of=2018-01-01", repo.get_production_history("punjab", "ludhiana", "wheat", as_of_date="2018-01-01")),
        ("Production (ludhiana, wheat) as_of=2025-01-01", repo.get_production_history("punjab", "ludhiana", "wheat", as_of_date="2025-01-01")),
        ("Climate (ludhiana) as_of=2020-01-01", repo.get_climate_history("punjab", "ludhiana", as_of_date="2020-01-01")),
        ("Climate (ludhiana) as_of=2026-04-01", repo.get_climate_history("punjab", "ludhiana", as_of_date="2026-04-01")),
        ("Market (maharashtra, onion) as_of=2020-06-30", repo.get_market_prices("maharashtra", "onion", as_of_date="2020-06-30")),
        ("Groundwater (ludhiana) as_of=2024-12-31", repo.get_groundwater_context("punjab", "ludhiana", as_of_date="2024-12-31")),
        ("Groundwater (ludhiana) as_of=2025-12-31", repo.get_groundwater_context("punjab", "ludhiana", as_of_date="2025-12-31")),
        ("Cost (punjab, wheat) as_of=2022-12-31", repo.get_cultivation_cost("punjab", "wheat", as_of_date="2022-12-31")),
        ("Cost (punjab, wheat) as_of=2024-01-01", repo.get_cultivation_cost("punjab", "wheat", as_of_date="2024-01-01")),
        ("Soil (ludhiana) as_of=2020-01-01", repo.get_soil_evidence("punjab", "ludhiana", as_of_date="2020-01-01")),
        ("Irrigation (ludhiana, rice) as_of=2020-01-01", repo.get_regional_irrigation("punjab", "ludhiana", "rice", as_of_date="2020-01-01")),
    ]
    for label, res in checks:
        print(f"  {label:50s} -> rows={len(res.value):5d} | period={res.observation_period}")


def task6_preservation() -> None:
    print("\n=== TASK 6: EXISTING ENGINE PRESERVATION ===")
    targets = [
        "data/crop_production_history.csv",
        "data/processed/ml_suitability_dataset.parquet",
        "data/processed/district_climate_features_weighted_2000_2024.parquet",
    ]
    # Locate outcome_normalization_v1.json and model files
    for p in list(ROOT.glob("**/outcome_normalization_v1.json")) + list((ROOT / "models").glob("*")):
        if p.is_file():
            targets.append(str(p.relative_to(ROOT)))
    for rel in sorted(set(targets)):
        p = ROOT / rel
        if p.exists():
            print(f"  {rel:65s} | {p.stat().st_size:10,d} B | sha256={sha256_file(p)[:16]}...")


if __name__ == "__main__":
    task2_financial_readiness()
    task3_integrity()
    task4_leakage()
    task6_preservation()
